import blenderproc as bproc  # noqa: F401  (must be first for blenderproc run)
"""Articulation-first dataset worker (see REWARD_V3_ARTICULATION_DATASET_HANDOFF).

One three-link planar arm (fixed root, two animated hinge joints, fronto-
parallel), fixed camera, scene-v2 room conventions. Matched control/corrupt
pairs share camera, room, textures, lighting, and joint trajectories; the
corruption (on the DISTAL link or its joint, so nothing cascades) ramps from
zero after a clean interval. Severity is calibrated analytically (fixed
camera => exact projection without rendering) to the family statistic:
  link_length_drift / link_bend: p90 vertex residual after best rigid fit
  joint_anchor_drift: projected anchor-gap distance in px.
"""
import argparse
import json
import os
import time
from pathlib import Path

import bpy
import imageio.v3 as iio
from mathutils import Matrix, Vector
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_variant as RV  # noqa: E402  scene-v2 room, materials, helpers

CORRUPTION_FAMILIES = ("link_length_drift", "joint_anchor_drift", "link_bend")
PROFILES = {
    "small": {"amp": (0.18, 0.24), "cycles": (0.5, 0.75)},
    "medium": {"amp": (0.38, 0.50), "cycles": (1.0, 1.25)},
    "large": {"amp": (0.62, 0.80), "cycles": (1.5, 2.0)},
}
LINK_LENGTHS = (0.62, 0.52, 0.44)
LINK_THICK = 0.055
CLEAN_FRACTION = 0.25          # corruption is zero for the first quarter
ARM_Y = 1.0
ROOT_TOP = (0.0, ARM_Y, 1.15)  # world position of joint 0 (link1 proximal)
CAM_LOC = np.array((0.0, -3.6, 1.35))
CAM_TARGET = np.array((0.35, ARM_Y, 1.45))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--scene-seed", required=True, type=int)
    p.add_argument("--profile", required=True, choices=tuple(PROFILES))
    p.add_argument("--family", default="control",
                   choices=("control",) + CORRUPTION_FAMILIES)
    p.add_argument("--severity-px", type=float, default=0.0)
    p.add_argument("--frames", type=int, default=80)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--noise-threshold", type=float, default=0.01)
    p.add_argument("--denoiser", choices=("none", "intel"), default="intel")
    p.add_argument("--fps", type=float, default=16.0)
    p.add_argument("--device-type", choices=("CUDA", "OPTIX"), default=None)
    return p.parse_args()


# ------------------------------------------------------------------ trajectory
def joint_trajectories(profile: str, frames: int):
    """Deterministic smooth angles (rad) for the two hinges; start at 0."""
    cfg = PROFILES[profile]
    t = np.arange(frames) / max(frames - 1, 1)
    a1 = cfg["amp"][0] * np.sin(2 * np.pi * cfg["cycles"][0] * t)
    a2 = cfg["amp"][1] * np.sin(2 * np.pi * cfg["cycles"][1] * t + 0.6) \
        - cfg["amp"][1] * np.sin(0.6)
    return np.stack([a1, a2])            # (2, frames)


def ramp(frames: int) -> np.ndarray:
    """Corruption progress: 0 during the clean interval, then linear to 1."""
    start = int(round(frames * CLEAN_FRACTION))
    out = np.zeros(frames, dtype=np.float64)
    out[start:] = np.linspace(0.0, 1.0, frames - start)
    return out


# ---------------------------------------------------------------- arm geometry
def link_mesh(name, length, segments, material):
    """Box link along +X, origin at the proximal end, subdivided along X."""
    xs = np.linspace(0.0, length, segments + 1)
    ys = (-LINK_THICK, LINK_THICK)
    zs = (-LINK_THICK, LINK_THICK)
    verts = [(x, y, z) for x in xs for y in ys for z in zs]
    faces = []
    ring = 4
    for i in range(segments):
        a, b = i * ring, (i + 1) * ring
        faces += [
            (a + 0, a + 1, b + 1, b + 0),
            (a + 2, b + 2, b + 3, a + 3),
            (a + 0, b + 0, b + 2, a + 2),
            (a + 1, a + 3, b + 3, b + 1),
        ]
    faces += [(0, 2, 3, 1), (len(verts) - 4, len(verts) - 3,
               len(verts) - 1, len(verts) - 2)]
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(material.blender_obj)
    return obj


def build_arm(rng):
    colors = [
        tuple(np.append(rng.uniform((0.7, 0.1, 0.05), (0.95, 0.3, 0.15)), 1.0)),
        tuple(np.append(rng.uniform((0.05, 0.4, 0.7), (0.2, 0.6, 0.95)), 1.0)),
        tuple(np.append(rng.uniform((0.75, 0.6, 0.05), (0.95, 0.8, 0.2)), 1.0)),
    ]
    mats = [RV.make_textured_material(
        f"link{i+1}_mat", c, RV.shade(c, 0.45),
        style=("voronoi", "brick", "noise")[i], scale=24.0, roughness=0.5)
        for i, c in enumerate(colors)]
    root_mat = RV.make_textured_material(
        "root_mat", (0.35, 0.35, 0.38, 1.0), (0.2, 0.2, 0.22, 1.0),
        style="noise", scale=10.0, roughness=0.6)
    RV.make_box("arm_root", (ROOT_TOP[0], ROOT_TOP[1], ROOT_TOP[2] / 2.0),
                (0.09, 0.09, ROOT_TOP[2] / 2.0), root_mat, 3)

    links = []
    for i, (length, mat) in enumerate(zip(LINK_LENGTHS, mats)):
        segments = 12 if i == 2 else 4       # distal link is bend-capable
        obj = link_mesh(f"link{i+1}", length, segments, mat)
        obj["category_id"] = 4 + i
        links.append(obj)
    # chain: link1 fixed to root top; joints J1 (link1->link2), J2 (link2->link3)
    links[0].location = ROOT_TOP
    links[0].rotation_euler = (0.0, -np.pi / 3, 0.0)   # points up-and-right
    links[1].parent = links[0]
    links[1].location = (LINK_LENGTHS[0], 0.0, 0.0)
    links[2].parent = links[1]
    links[2].location = (LINK_LENGTHS[1], 0.0, 0.0)
    return links


def animate_joints(links, angles, frames):
    for f in range(frames):
        links[1].rotation_euler = (0.0, float(angles[0, f]), 0.0)
        links[1].keyframe_insert(data_path="rotation_euler", frame=f)
        links[2].rotation_euler = (0.0, float(angles[1, f]), 0.0)
        links[2].keyframe_insert(data_path="rotation_euler", frame=f)


def add_shape_key_corruption(link, family, strength):
    """Deformed shape key on the distal link (local frame, exact)."""
    length = LINK_LENGTHS[2]
    link.shape_key_add(name="Basis")
    key = link.shape_key_add(name="Corrupt")
    for point in key.data:
        x, y, z = point.co
        u = x / length
        if family == "link_length_drift":
            point.co = (x * (1.0 + strength), y, z)
        else:                                  # link_bend, in-plane (x-z)
            point.co = (x, y, z + strength * length * u * u)
    key.value = 0.0
    return key


# --------------------------------------------------- analytic forward kinematics
def fk_link3_matrix(angles_f):
    """World matrix of link3 at given joint angles (no corruption offset)."""
    m1 = Matrix.Translation(Vector(ROOT_TOP)) @ Matrix.Rotation(-np.pi / 3, 4, "Y")
    m2 = m1 @ Matrix.Translation((LINK_LENGTHS[0], 0, 0)) @ \
        Matrix.Rotation(float(angles_f[0]), 4, "Y")
    m3 = m2 @ Matrix.Translation((LINK_LENGTHS[1], 0, 0)) @ \
        Matrix.Rotation(float(angles_f[1]), 4, "Y")
    return m2, m3


def camera_matrix(width, height):
    focal = (width / 2.0) / np.tan(np.deg2rad(62.0) / 2.0)
    K = np.array([[focal, 0, width / 2.0], [0, focal, height / 2.0], [0, 0, 1.0]])
    rotation = bproc.camera.rotation_from_forward_vec(CAM_TARGET - CAM_LOC)
    pose = bproc.math.build_transformation_mat(CAM_LOC, rotation)
    return K, pose


def project(K, cam2world, pts):
    w2c = np.linalg.inv(cam2world)
    pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
    pc = pc @ np.diag([1.0, -1.0, -1.0])      # OpenGL cam -> OpenCV
    uv = pc @ K.T
    return uv[:, :2] / np.maximum(uv[:, 2:], 1e-9)


def rigid_residual_px(local_pts, deformed_local, matrix, K, pose):
    """p90 px residual of deformed vs best-rigid-fit of the canonical link."""
    world_c = np.asarray([matrix @ Vector(p) for p in local_pts])
    world_d = np.asarray([matrix @ Vector(p) for p in deformed_local])
    ca, cb = world_c.mean(0), world_d.mean(0)
    Hm = (world_c - ca).T @ (world_d - cb)
    U, _, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    fitted = (world_c - ca) @ R.T + cb
    return float(np.percentile(np.linalg.norm(
        project(K, pose, world_d) - project(K, pose, fitted), axis=1), 90))


def calibrate(family, target_px, angles, local_pts, K, pose):
    """Binary search the corruption parameter to hit target_px at final frame."""
    _, m3 = fk_link3_matrix(angles[:, -1])
    length = LINK_LENGTHS[2]

    def achieved(s):
        if family == "joint_anchor_drift":
            m2, _ = fk_link3_matrix(angles[:, -1])
            anchor = np.asarray(m2 @ Vector((LINK_LENGTHS[1], 0, 0)))
            shifted = np.asarray(m2 @ Vector((LINK_LENGTHS[1] + s, 0, 0)))
            return float(np.linalg.norm(
                project(K, pose, anchor[None]) - project(K, pose, shifted[None])))
        if family == "link_length_drift":
            deformed = [(x * (1 + s), y, z) for x, y, z in local_pts]
        else:
            deformed = [(x, y, z + s * length * (x / length) ** 2)
                        for x, y, z in local_pts]
        return rigid_residual_px(local_pts, deformed, m3, K, pose)

    lo, hi = 0.0, 0.02
    for _ in range(24):
        if achieved(hi) >= target_px:
            break
        hi *= 2.0
    else:
        raise RuntimeError(f"cannot reach {target_px}px for {family}")
    for _ in range(48):
        mid = (lo + hi) / 2.0
        if achieved(mid) < target_px:
            lo = mid
        else:
            hi = mid
    return hi, achieved(hi)


# ------------------------------------------------------------------ GT capture
def capture_gt(links, frames, K, pose):
    scene = bpy.context.scene
    deps = bpy.context.evaluated_depsgraph_get()
    names = [l.name for l in links]
    canonical = []
    for link in links:
        canonical.append(np.asarray([v.co[:] for v in link.data.vertices]))
    world, transforms, jparent, jchild, resid_w, resid_px = \
        [[] for _ in range(6)]
    for f in range(frames):
        scene.frame_set(f)
        deps.update()
        wf, tf, rw, rp = [], [], [], []
        for li, link in enumerate(links):
            ev = link.evaluated_get(deps)
            mesh = ev.to_mesh()
            local = np.asarray([v.co[:] for v in mesh.vertices])
            ev.to_mesh_clear()
            mw = np.asarray(ev.matrix_world)
            pts = local @ mw[:3, :3].T + mw[:3, 3]
            wf.append(pts.astype(np.float32))
            tf.append(mw.astype(np.float64))
            # residual after best rigid fit of canonical -> current world
            can = canonical[li] @ mw[:3, :3].T + mw[:3, 3]
            ca, cb = can.mean(0), pts.mean(0)
            Hm = (can - ca).T @ (pts - cb)
            U, _, Vt = np.linalg.svd(Hm)
            d = np.sign(np.linalg.det(Vt.T @ U.T))
            R = Vt.T @ np.diag([1, 1, d]) @ U.T
            fit = (can - ca) @ R.T + cb
            rw.append(np.linalg.norm(pts - fit, axis=1))
            rp.append(np.linalg.norm(
                project(K, pose, pts) - project(K, pose, fit), axis=1))
        world.append(wf)
        transforms.append(tf)
        resid_w.append([r.max() for r in rw])
        resid_px.append([float(np.percentile(r, 90)) for r in rp])
        # joints: parent distal endpoint vs child origin, both chain joints
        jp, jc = [], []
        for parent_i, child_i, plen in ((0, 1, LINK_LENGTHS[0]),
                                        (1, 2, LINK_LENGTHS[1])):
            pm = np.asarray(links[parent_i].evaluated_get(deps).matrix_world)
            cm = np.asarray(links[child_i].evaluated_get(deps).matrix_world)
            jp.append(pm[:3, :3] @ np.array([plen, 0, 0]) + pm[:3, 3])
            jc.append(cm[:3, 3])
        jparent.append(jp)
        jchild.append(jc)
    jparent = np.asarray(jparent)
    jchild = np.asarray(jchild)
    gap_w = np.linalg.norm(jparent - jchild, axis=-1)
    gap_px = np.stack([
        np.linalg.norm(project(K, pose, jparent[:, j]) -
                       project(K, pose, jchild[:, j]), axis=1)
        for j in range(2)], axis=1)
    return {
        "part_names": np.array(names),
        "canonical_vertices_link3": canonical[2].astype(np.float32),
        "world_vertices_link1": np.asarray([w[0] for w in world]),
        "world_vertices_link2": np.asarray([w[1] for w in world]),
        "world_vertices_link3": np.asarray([w[2] for w in world]),
        "part_world_transforms": np.asarray(transforms),
        "joint_parent_positions_world": jparent.astype(np.float32),
        "joint_child_positions_world": jchild.astype(np.float32),
        "joint_gap_world": gap_w.astype(np.float32),
        "joint_gap_px": gap_px.astype(np.float32),
        "part_rigid_residual_world_max": np.asarray(resid_w, dtype=np.float32),
        "part_rigid_residual_px_p90": np.asarray(resid_px, dtype=np.float32),
    }


def main():
    args = parse_args()
    corrupt = args.family != "control"
    if corrupt and args.severity_px <= 0:
        raise ValueError("corruption families need positive --severity-px")
    if not corrupt and args.severity_px:
        raise ValueError("control takes no severity")
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bproc.init()
    device = args.device_type or os.getenv("BPROC_DEVICE_TYPE", "CUDA").upper()
    bproc.renderer.set_render_devices(desired_gpu_device_type=device)
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for d in prefs.devices:
        d.use = d.type == device
    bproc.renderer.set_max_amount_of_samples(args.samples)
    bproc.renderer.set_noise_threshold(args.noise_threshold)
    bproc.renderer.set_denoiser("INTEL" if args.denoiser == "intel" else None)
    bproc.renderer.set_world_background([0.035, 0.04, 0.05], strength=0.35)
    bproc.camera.set_resolution(args.width, args.height)
    K, cam_pose = camera_matrix(args.width, args.height)
    bproc.camera.set_intrinsics_from_K_matrix(K, args.width, args.height)
    for f in range(args.frames):
        bproc.camera.add_camera_pose(cam_pose, frame=f)

    rng = np.random.default_rng(args.scene_seed)
    RV.build_scene_v2(args.scene_seed, "clean")     # room + clutter (same seed)
    # remove the monkey/pedestal stage (the arm replaces the target object)
    for name in ("object_subject", "target_object", "pedestal", "rigid_context",
                 "target_table", "wall_panel"):
        obj = bpy.data.objects.get(name)
        if obj:
            bpy.data.objects.remove(obj, do_unlink=True)
    RV.add_lights_v2()
    links = build_arm(rng)
    angles = joint_trajectories(args.profile, args.frames)
    animate_joints(links, angles, args.frames)
    progress = ramp(args.frames)

    strength, achieved_px = 0.0, 0.0
    local_pts = [tuple(v.co) for v in links[2].data.vertices]
    if corrupt:
        strength, achieved_px = calibrate(
            args.family, args.severity_px, angles, local_pts, K, cam_pose)
        if args.family == "joint_anchor_drift":
            for f in range(args.frames):
                links[2].location = (LINK_LENGTHS[1] + strength * progress[f], 0, 0)
                links[2].keyframe_insert(data_path="location", frame=f)
        else:
            key = add_shape_key_corruption(links[2], args.family, strength)
            for f in range(args.frames):
                key.value = float(progress[f])
                key.keyframe_insert(data_path="value", frame=f)
    for obj in bpy.data.objects:
        anim = obj.animation_data
        if anim and anim.action:
            for cu in anim.action.fcurves:
                for kp in cu.keyframe_points:
                    kp.interpolation = "LINEAR"
    shape_keys = links[2].data.shape_keys
    if shape_keys and shape_keys.animation_data and shape_keys.animation_data.action:
        for cu in shape_keys.animation_data.action.fcurves:
            for kp in cu.keyframe_points:
                kp.interpolation = "LINEAR"

    bproc.utility.set_keyframe_render_interval(frame_start=0, frame_end=args.frames)
    gt = capture_gt(links, args.frames, K, cam_pose)

    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    bproc.renderer.enable_normals_output()
    t0 = time.perf_counter()
    data = bproc.renderer.render()
    data.update(bproc.renderer.render_segmap(map_by=["instance", "class", "name"]))
    data.update(bproc.renderer.render_optical_flow(
        get_forward_flow=True, get_backward_flow=True,
        blender_image_coordinate_style=False))
    render_seconds = time.perf_counter() - t0
    RV.validate_outputs(data, args.frames, args.height, args.width)

    ids = {m["name"]: int(m["idx"]) for m in data["instance_attribute_maps"][0]
           if "name" in m}
    part_ids = [ids[n] for n in ("link1", "link2", "link3")]
    inst = np.asarray(data["instance_segmaps"], dtype=np.uint16)
    affected = {"link_length_drift": [2], "link_bend": [2],
                "joint_anchor_drift": [2]}.get(args.family, [])
    support = np.isin(inst, np.asarray([part_ids[i] for i in affected],
                                       dtype=np.int32)) if corrupt else \
        np.zeros_like(inst, dtype=bool)
    data["camera_intrinsics"] = [K] * args.frames
    data["camera_poses"] = [np.asarray(cam_pose).tolist()] * args.frames
    data["affected_support_masks"] = support.astype(np.uint8)
    bproc.writer.write_hdf5(str(args.output_dir / "hdf5"), data)
    rgb = args.output_dir / "rgb"
    rgb.mkdir(exist_ok=True)
    for f, color in enumerate(data["colors"]):
        iio.imwrite(rgb / f"{f:06d}.png", color)
    np.savez_compressed(
        args.output_dir / "articulation_gt.npz",
        **gt,
        part_ids=np.asarray(part_ids, dtype=np.int32),
        parent_part_ids=np.asarray([-1, 0, 1], dtype=np.int32),
        joint_angles=angles.astype(np.float32),
        affected_part_ids=np.asarray(affected, dtype=np.int32),
        affected_joint_ids=np.asarray([1] if args.family == "joint_anchor_drift"
                                      else [], dtype=np.int32),
        affected_support_masks=support.astype(np.uint8),
        event_progress=progress.astype(np.float32),
    )
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output_dir / "scene.blend"))
    metadata = {
        "schema_version": 1, "dataset": "articulation_v0",
        "scene_seed": args.scene_seed, "profile": args.profile,
        "family": args.family, "is_inconsistent": corrupt,
        "target_severity_px": args.severity_px,
        "achieved_severity_px": achieved_px,
        "corruption_strength": strength,
        "frames": args.frames, "fps": args.fps,
        "resolution": [args.width, args.height],
        "samples_per_pixel": args.samples, "denoiser": args.denoiser,
        "clean_fraction": CLEAN_FRACTION,
        "part_instance_ids": dict(zip(("link1", "link2", "link3"), part_ids)),
        "joint_amplitudes": PROFILES[args.profile]["amp"],
        "render_seconds": render_seconds,
        "wall_seconds": time.perf_counter() - started,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
