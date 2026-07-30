import blenderproc as bproc

import argparse
import json
import os
from pathlib import Path
import time

import bpy
import imageio.v3 as iio
from mathutils import Vector
import numpy as np


DEFORMATION_FAMILIES = (
    "bend",
    "twist",
    "bulge",
    "uniform_scale",
    "moving_bend",
    "wall_bend",
)
VARIANT_FAMILIES = ("clean", "rigid_translate", "wall_clean", *DEFORMATION_FAMILIES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--scene-seed", required=True, type=int)
    parser.add_argument("--family", required=True, choices=VARIANT_FAMILIES)
    parser.add_argument("--severity-px", type=float, default=0.0)
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--fps", type=float, default=16.0)
    parser.add_argument("--device-type", choices=("CUDA", "OPTIX"), default=None)
    parser.add_argument(
        "--scene-version",
        type=int,
        choices=(1, 2),
        default=1,
        help="1 = frozen v0 open scene; 2 = closed textured room",
    )
    parser.add_argument("--denoiser", choices=("none", "intel"), default="none")
    parser.add_argument("--noise-threshold", type=float, default=0.05)
    return parser.parse_args()


def make_material(name: str, color: tuple[float, float, float, float], roughness: float):
    material = bproc.material.create(name)
    material.set_principled_shader_value("Base Color", color)
    material.set_principled_shader_value("Roughness", roughness)
    return material


def make_checker_material(
    name: str,
    color_a: tuple[float, float, float, float],
    color_b: tuple[float, float, float, float],
):
    material = make_material(name, color_a, 0.78)
    nodes = material.blender_obj.node_tree.nodes
    links = material.blender_obj.node_tree.links
    principled = nodes.get("Principled BSDF")
    texture_coordinates = nodes.new("ShaderNodeTexCoord")
    checker = nodes.new("ShaderNodeTexChecker")
    checker.inputs["Color1"].default_value = color_a
    checker.inputs["Color2"].default_value = color_b
    checker.inputs["Scale"].default_value = 12.0
    links.new(texture_coordinates.outputs["UV"], checker.inputs["Vector"])
    links.new(checker.outputs["Color"], principled.inputs["Base Color"])
    return material


def make_textured_material(
    name: str,
    color_a: tuple[float, float, float, float],
    color_b: tuple[float, float, float, float],
    style: str,
    scale: float,
    roughness: float,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    """Procedural texture driven by object coordinates (no UVs required).

    Textured surfaces anchor optical flow / depth estimators and make
    deformation visible through texture motion instead of silhouette only.
    """
    material = bproc.material.create(name)
    nodes = material.blender_obj.node_tree.nodes
    links = material.blender_obj.node_tree.links
    principled = nodes.get("Principled BSDF")
    principled.inputs["Roughness"].default_value = roughness
    coordinates = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value = rotation
    links.new(coordinates.outputs["Object"], mapping.inputs["Vector"])
    if style == "brick":
        texture = nodes.new("ShaderNodeTexBrick")
        texture.inputs["Color1"].default_value = color_a
        texture.inputs["Color2"].default_value = color_b
        texture.inputs["Mortar"].default_value = tuple(
            channel * 0.4 for channel in color_a[:3]
        ) + (1.0,)
        texture.inputs["Scale"].default_value = scale
        links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
        color_output = texture.outputs["Color"]
    elif style == "voronoi":
        texture = nodes.new("ShaderNodeTexVoronoi")
        texture.inputs["Scale"].default_value = scale
        links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
        mix = nodes.new("ShaderNodeMixRGB")
        mix.inputs["Color1"].default_value = color_a
        mix.inputs["Color2"].default_value = color_b
        links.new(texture.outputs["Distance"], mix.inputs["Fac"])
        color_output = mix.outputs["Color"]
    else:  # noise
        texture = nodes.new("ShaderNodeTexNoise")
        texture.inputs["Scale"].default_value = scale
        texture.inputs["Detail"].default_value = 8.0
        texture.inputs["Roughness"].default_value = 0.6
        links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
        mix = nodes.new("ShaderNodeMixRGB")
        mix.inputs["Color1"].default_value = color_a
        mix.inputs["Color2"].default_value = color_b
        links.new(texture.outputs["Fac"], mix.inputs["Fac"])
        color_output = mix.outputs["Color"]
    links.new(color_output, principled.inputs["Base Color"])
    return material


def shade(color: tuple, factor: float) -> tuple:
    return tuple(min(max(channel * factor, 0.0), 1.0) for channel in color[:3]) + (1.0,)


def make_box(name, location, scale, material, category_id):
    obj = bproc.object.create_primitive("CUBE", location=location, scale=scale)
    obj.set_name(name)
    obj.replace_materials(material)
    obj.set_cp("category_id", category_id)
    return obj


def make_wall_panel(material):
    x_values = np.linspace(-1.55, 1.55, 25)
    z_values = np.linspace(-0.95, 0.95, 17)
    vertices = [(x, 0.0, z) for z in z_values for x in x_values]
    faces = []
    width = len(x_values)
    for z_index in range(len(z_values) - 1):
        for x_index in range(width - 1):
            lower_left = z_index * width + x_index
            faces.append((
                lower_left,
                lower_left + 1,
                lower_left + width + 1,
                lower_left + width,
            ))
    mesh = bpy.data.meshes.new("wall_panel_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="wall_panel_uv")
    x_min, x_max = float(x_values.min()), float(x_values.max())
    z_min, z_max = float(z_values.min()), float(z_values.max())
    for polygon in mesh.polygons:
        for loop_index in polygon.loop_indices:
            vertex = mesh.vertices[mesh.loops[loop_index].vertex_index].co
            uv_layer.data[loop_index].uv = (
                (vertex.x - x_min) / (x_max - x_min),
                (vertex.z - z_min) / (z_max - z_min),
            )
    blender_obj = bpy.data.objects.new("wall_panel", mesh)
    bpy.context.collection.objects.link(blender_obj)
    target = bproc.types.MeshObject(blender_obj)
    target.set_location((0.15, 3.54, 1.85))
    target.replace_materials(material)
    target.set_cp("category_id", 5)
    return target


def build_scene(seed: int, family: str):
    rng = np.random.default_rng(seed)
    floor_color = tuple(np.append(rng.uniform((0.12, 0.16, 0.18), (0.26, 0.30, 0.32)), 1.0))
    wall_color = tuple(np.append(rng.uniform((0.55, 0.56, 0.52), (0.78, 0.80, 0.76)), 1.0))
    accent_color = tuple(np.append(rng.uniform((0.05, 0.25, 0.45), (0.18, 0.55, 0.75)), 1.0))
    target_color = tuple(np.append(rng.uniform((0.72, 0.08, 0.03), (0.95, 0.28, 0.12)), 1.0))

    floor_mat = make_material("floor_mat", floor_color, 0.72)
    wall_mat = make_material("wall_mat", wall_color, 0.82)
    accent_mat = make_material("accent_mat", accent_color, 0.30)
    target_mat = make_material("target_mat", target_color, 0.34)
    panel_dark = tuple(
        min(max(channel * 0.55, 0.0), 1.0)
        for channel in wall_color[:3]
    ) + (1.0,)
    panel_mat = make_checker_material("wall_panel_mat", wall_color, panel_dark)

    make_box("floor", (0.0, 0.0, -0.1), (3.8, 3.8, 0.1), floor_mat, 1)
    make_box("back_wall", (0.0, 3.7, 1.8), (3.8, 0.1, 1.8), wall_mat, 2)
    make_box("side_wall", (-3.7, 0.0, 1.8), (0.1, 3.8, 1.8), wall_mat, 2)
    make_box("pedestal", (1.45, 1.35, 0.42), (0.52, 0.52, 0.42), accent_mat, 3)
    make_box("rigid_context", (1.45, 1.35, 1.08), (0.32, 0.32, 0.24), wall_mat, 3)

    object_subject = bproc.object.create_primitive(
        "MONKEY",
        location=(-0.25, 1.05, 1.05),
        scale=(0.76, 0.62, 0.78),
    )
    object_subject.set_name("object_subject")
    object_subject.replace_materials(target_mat)
    object_subject.set_cp("category_id", 4)
    blender_obj = object_subject.blender_obj
    bpy.context.view_layer.objects.active = blender_obj
    blender_obj.select_set(True)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for polygon in blender_obj.data.polygons:
        polygon.use_smooth = True
    wall_panel_material = panel_mat if family in ("wall_clean", "wall_bend") else wall_mat
    wall_panel = make_wall_panel(wall_panel_material)
    target = wall_panel if family in ("wall_clean", "wall_bend") else object_subject
    target.set_name("target_object")
    return target


def build_scene_v2(seed: int, family: str):
    """Closed, fully textured room enclosing the frozen camera trajectory.

    Fixes identified on the v0 renders: open scene (visible void makes
    ego-motion ambiguous), untextured single-color surfaces (no flow/depth
    anchors, deformation only visible via silhouette), and dim corners.
    Geometry families, calibration, GT capture and the camera trajectory
    are unchanged, so v2 sequences remain comparable to v0.
    """
    rng = np.random.default_rng(seed)
    floor_color = tuple(np.append(rng.uniform((0.20, 0.18, 0.16), (0.38, 0.34, 0.30)), 1.0))
    wall_color = tuple(np.append(rng.uniform((0.52, 0.54, 0.50), (0.76, 0.78, 0.74)), 1.0))
    accent_color = tuple(np.append(rng.uniform((0.05, 0.25, 0.45), (0.18, 0.55, 0.75)), 1.0))
    target_color = tuple(np.append(rng.uniform((0.72, 0.08, 0.03), (0.95, 0.28, 0.12)), 1.0))

    floor_mat = make_textured_material(
        "floor_mat", floor_color, shade(floor_color, 0.55),
        style="brick", scale=float(rng.uniform(2.2, 3.4)), roughness=0.7,
    )
    wall_styles = ("noise", "voronoi", "brick", "noise")
    wall_mats = [
        make_textured_material(
            f"wall_mat_{index}",
            shade(wall_color, float(rng.uniform(0.85, 1.1))),
            shade(wall_color, float(rng.uniform(0.5, 0.7))),
            style=wall_styles[index],
            scale=float(rng.uniform(1.6, 4.2)),
            roughness=0.85,
            rotation=(0.0, 0.0, float(rng.uniform(0, 1.4))),
        )
        for index in range(4)
    ]
    ceiling_mat = make_textured_material(
        "ceiling_mat", shade(wall_color, 1.05), shade(wall_color, 0.8),
        style="noise", scale=2.0, roughness=0.9,
    )
    accent_mat = make_textured_material(
        "accent_mat", accent_color, shade(accent_color, 0.55),
        style="noise", scale=9.0, roughness=0.4,
    )
    target_mat = make_textured_material(
        "target_mat", target_color, shade(target_color, 0.42),
        style="voronoi", scale=14.0, roughness=0.55,
    )

    make_box("floor", (0.0, -1.5, -0.1), (5.0, 6.2, 0.1), floor_mat, 1)
    make_box("ceiling", (0.0, -1.5, 3.7), (5.0, 6.2, 0.1), ceiling_mat, 2)
    make_box("back_wall", (0.0, 4.6, 1.8), (5.0, 0.1, 1.9), wall_mats[0], 2)
    make_box("front_wall", (0.0, -7.6, 1.8), (5.0, 0.1, 1.9), wall_mats[1], 2)
    make_box("left_wall", (-5.0, -1.5, 1.8), (0.1, 6.2, 1.9), wall_mats[2], 2)
    make_box("right_wall", (5.0, -1.5, 1.8), (0.1, 6.2, 1.9), wall_mats[3], 2)
    make_box("pedestal", (1.45, 1.35, 0.42), (0.52, 0.52, 0.42), accent_mat, 3)
    make_box("rigid_context", (1.45, 1.35, 1.08), (0.32, 0.32, 0.24), wall_mats[0], 3)

    # static clutter along the walls: parallax and scale anchors
    clutter_specs = []
    for index in range(7):
        side = rng.integers(0, 3)
        if side == 0:      # along back wall
            location = (float(rng.uniform(-4.2, 4.2)), float(rng.uniform(3.4, 4.1)), 0.0)
        elif side == 1:    # along left wall
            location = (float(rng.uniform(-4.6, -3.6)), float(rng.uniform(-5.5, 3.0)), 0.0)
        else:              # along right wall
            location = (float(rng.uniform(3.9, 4.6)), float(rng.uniform(-5.5, 3.0)), 0.0)
        scale = (
            float(rng.uniform(0.18, 0.55)),
            float(rng.uniform(0.18, 0.55)),
            float(rng.uniform(0.25, 0.95)),
        )
        clutter_specs.append((location, scale))
    for index, (location, scale) in enumerate(clutter_specs):
        color = tuple(np.append(rng.uniform((0.1, 0.1, 0.1), (0.85, 0.85, 0.85)), 1.0))
        material = make_textured_material(
            f"clutter_mat_{index}", color, shade(color, 0.55),
            style=("noise", "voronoi", "brick")[index % 3],
            scale=float(rng.uniform(4.0, 14.0)), roughness=0.6,
        )
        make_box(
            f"clutter_{index}",
            (location[0], location[1], scale[2]),
            scale,
            material,
            3,
        )

    object_subject = bproc.object.create_primitive(
        "MONKEY",
        location=(-0.25, 1.05, 1.05),
        scale=(0.76, 0.62, 0.78),
    )
    object_subject.set_name("object_subject")
    object_subject.replace_materials(target_mat)
    object_subject.set_cp("category_id", 4)
    blender_obj = object_subject.blender_obj
    bpy.context.view_layer.objects.active = blender_obj
    blender_obj.select_set(True)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for polygon in blender_obj.data.polygons:
        polygon.use_smooth = True

    # support table under the target so it does not float (spans the
    # rigid_translate/moving_bend motion range); v0's void hid this
    object_bottom = 1.05 + min(corner[2] for corner in blender_obj.bound_box)
    table_mat = make_textured_material(
        "table_mat", shade(wall_color, 0.45), shade(wall_color, 0.28),
        style="noise", scale=11.0, roughness=0.5,
    )
    make_box(
        "target_table",
        (-0.25, 1.05, object_bottom / 2.0),
        (1.15, 0.55, object_bottom / 2.0),
        table_mat,
        3,
    )
    panel_dark = shade(wall_color, 0.55)
    panel_mat = make_checker_material("wall_panel_mat", wall_color, panel_dark)
    wall_panel_material = panel_mat if family in ("wall_clean", "wall_bend") else wall_mats[0]
    wall_panel = make_wall_panel(wall_panel_material)
    wall_panel.set_location((0.15, 4.44, 1.85))   # flush with the v2 back wall
    target = wall_panel if family in ("wall_clean", "wall_bend") else object_subject
    target.set_name("target_object")
    return target


def add_lights_v2() -> None:
    for location, energy in (
        ((0.2, -0.8, 3.4), 500.0),
        ((-2.6, 1.8, 3.35), 380.0),
        ((2.6, -3.4, 3.35), 380.0),
    ):
        light = bproc.types.Light()
        light.set_type("AREA")
        light.set_location(location)
        light.set_energy(energy)
        light.set_radius(1.8)


def add_camera_trajectory(
    frames: int, seed: int, scene_version: int = 1
) -> list[list[list[float]]]:
    rng = np.random.default_rng(seed + 10_000)
    lateral = float(rng.uniform(-0.2, 0.2))
    target = np.array((0.0, 1.0, 0.95))
    # v0 stored 180-degree-rotated images (negative fx/fy in the recorded K,
    # self-consistent GT). v2 uses explicit positive-K intrinsics, whose
    # write path is unflipped — the upright camera then yields an upright
    # image (verified empirically; a pi in-plane roll under positive K
    # produced inverted frames).
    inplane = None
    poses = []
    for frame in range(frames):
        alpha = frame / max(frames - 1, 1)
        location = np.array((
            3.15 - 0.55 * alpha + lateral,
            -5.5 + 0.65 * alpha,
            2.2 + 0.16 * np.sin(alpha * np.pi),
        ))
        rotation = bproc.camera.rotation_from_forward_vec(
            target - location, inplane_rot=inplane
        )
        pose = bproc.math.build_transformation_mat(location, rotation)
        bproc.camera.add_camera_pose(pose, frame=frame)
        poses.append(np.asarray(pose).tolist())
    return poses


def local_deformation(vertices: np.ndarray, family: str, strength: float) -> np.ndarray:
    if family == "moving_bend":
        family = "bend"
    result = vertices.copy()
    center = vertices.mean(axis=0)
    z_min = float(vertices[:, 2].min())
    z_range = max(float(np.ptp(vertices[:, 2])), 1e-6)
    z_unit = (vertices[:, 2] - z_min) / z_range

    if family == "bend":
        result[:, 0] += strength * np.square(z_unit)
    elif family == "twist":
        angle = strength * z_unit
        x = vertices[:, 0] - center[0]
        y = vertices[:, 1] - center[1]
        result[:, 0] = center[0] + np.cos(angle) * x - np.sin(angle) * y
        result[:, 1] = center[1] + np.sin(angle) * x + np.cos(angle) * y
    elif family == "bulge":
        centered_z = (vertices[:, 2] - center[2]) / z_range
        radial_scale = 1.0 + strength * np.exp(-np.square(centered_z) / 0.10)
        result[:, 0] = center[0] + (vertices[:, 0] - center[0]) * radial_scale
        result[:, 1] = center[1] + (vertices[:, 1] - center[1]) * radial_scale
    elif family == "uniform_scale":
        result = center + (vertices - center) * (1.0 + strength)
    elif family == "wall_bend":
        x_range = max(float(np.ptp(vertices[:, 0])), 1e-6)
        x_unit = 2.0 * (vertices[:, 0] - center[0]) / x_range
        fixed_boundary_envelope = np.clip(1.0 - np.square(x_unit), 0.0, 1.0)
        bend_profile = fixed_boundary_envelope * np.sin(np.pi * z_unit)
        result[:, 0] += strength * bend_profile
        result[:, 1] -= 0.15 * strength * bend_profile
    else:
        raise ValueError(f"Unsupported deformation family: {family}")
    return result


def transform_vertices(vertices: np.ndarray, matrix_world) -> np.ndarray:
    return np.asarray([matrix_world @ Vector(vertex) for vertex in vertices], dtype=np.float64)


def projected_severity(
    base_vertices: np.ndarray,
    deformed_vertices: np.ndarray,
    matrix_world,
    frame: int,
    width: int,
    height: int,
) -> float:
    base_pixels = bproc.camera.project_points(transform_vertices(base_vertices, matrix_world), frame=frame)
    deformed_pixels = bproc.camera.project_points(transform_vertices(deformed_vertices, matrix_world), frame=frame)
    valid = (
        np.all(np.isfinite(base_pixels), axis=1)
        & np.all(np.isfinite(deformed_pixels), axis=1)
        & (base_pixels[:, 0] >= 0)
        & (base_pixels[:, 0] < width)
        & (base_pixels[:, 1] >= 0)
        & (base_pixels[:, 1] < height)
        & (deformed_pixels[:, 0] >= 0)
        & (deformed_pixels[:, 0] < width)
        & (deformed_pixels[:, 1] >= 0)
        & (deformed_pixels[:, 1] < height)
    )
    if np.count_nonzero(valid) < 16:
        raise RuntimeError("Too few projected target vertices are inside the frame")
    displacement = np.linalg.norm(deformed_pixels[valid] - base_pixels[valid], axis=1)
    return float(np.percentile(displacement, 90))


def calibrate_deformation(
    target,
    base_vertices: np.ndarray,
    family: str,
    target_px: float,
    final_frame: int,
    width: int,
    height: int,
) -> tuple[float, float, np.ndarray]:
    if target_px <= 0:
        return 0.0, 0.0, base_vertices.copy()

    scene = bpy.context.scene
    scene.frame_set(final_frame)
    matrix_world = target.blender_obj.matrix_world.copy()

    low = 0.0
    high = 0.02
    for _ in range(16):
        candidate = local_deformation(base_vertices, family, high)
        achieved = projected_severity(
            base_vertices, candidate, matrix_world, final_frame, width, height
        )
        if achieved >= target_px:
            break
        high *= 2.0
    else:
        raise RuntimeError(f"Could not reach {target_px}px for {family}")

    for _ in range(28):
        mid = (low + high) / 2.0
        candidate = local_deformation(base_vertices, family, mid)
        achieved = projected_severity(
            base_vertices, candidate, matrix_world, final_frame, width, height
        )
        if achieved < target_px:
            low = mid
        else:
            high = mid

    final_vertices = local_deformation(base_vertices, family, high)
    achieved = projected_severity(
        base_vertices, final_vertices, matrix_world, final_frame, width, height
    )
    return high, achieved, final_vertices


def set_linear_interpolation(blender_obj) -> None:
    shape_keys = blender_obj.data.shape_keys
    animation = shape_keys.animation_data if shape_keys is not None else None
    if animation and animation.action:
        for curve in animation.action.fcurves:
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"
    animation = blender_obj.animation_data
    if animation and animation.action:
        for curve in animation.action.fcurves:
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"


def animate_target(target, base_vertices: np.ndarray, final_vertices: np.ndarray, family: str, frames: int) -> None:
    blender_obj = target.blender_obj
    if family in DEFORMATION_FAMILIES:
        blender_obj.shape_key_add(name="Basis")
        deformed_key = blender_obj.shape_key_add(name="Deformed")
        for point, coordinate in zip(deformed_key.data, final_vertices):
            point.co = coordinate
        deformed_key.value = 0.0
        deformed_key.keyframe_insert(data_path="value", frame=0)
        deformed_key.value = 1.0
        deformed_key.keyframe_insert(data_path="value", frame=frames - 1)

    if family in ("rigid_translate", "moving_bend"):
        start = np.asarray(blender_obj.location, dtype=np.float64)
        blender_obj.location = start + np.array((-0.55, 0.0, 0.0))
        blender_obj.keyframe_insert(data_path="location", frame=0)
        blender_obj.location = start + np.array((0.55, 0.0, 0.0))
        blender_obj.keyframe_insert(data_path="location", frame=frames - 1)

    set_linear_interpolation(blender_obj)


def polygon_normals(vertices: np.ndarray, polygons: list[tuple[int, ...]]) -> np.ndarray:
    normals = []
    for polygon in polygons:
        p0, p1, p2 = vertices[polygon[0]], vertices[polygon[1]], vertices[polygon[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        normals.append(normal / max(norm, 1e-12))
    return np.asarray(normals)


def capture_geometry(target, base_vertices: np.ndarray, frames: int, width: int, height: int):
    blender_obj = target.blender_obj
    edges = np.asarray([(edge.vertices[0], edge.vertices[1]) for edge in blender_obj.data.edges], dtype=np.int32)
    polygons = [tuple(polygon.vertices) for polygon in blender_obj.data.polygons]
    world_vertices = []
    rigid_vertices = []
    projected_displacements = []
    edge_log_strain = []
    normal_change_deg = []
    object_motion_px = np.zeros(frames, dtype=np.float32)
    previous_rigid_pixels = None
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()

    for frame in range(frames):
        scene.frame_set(frame)
        depsgraph.update()
        evaluated = blender_obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        current_local = np.asarray([vertex.co[:] for vertex in mesh.vertices], dtype=np.float64)
        current_world = transform_vertices(current_local, evaluated.matrix_world)
        rigid_world = transform_vertices(base_vertices, evaluated.matrix_world)
        evaluated.to_mesh_clear()

        current_pixels = bproc.camera.project_points(current_world, frame=frame)
        rigid_pixels = bproc.camera.project_points(rigid_world, frame=frame)
        projected_displacements.append(np.linalg.norm(current_pixels - rigid_pixels, axis=1))

        current_lengths = np.linalg.norm(current_world[edges[:, 0]] - current_world[edges[:, 1]], axis=1)
        rigid_lengths = np.linalg.norm(rigid_world[edges[:, 0]] - rigid_world[edges[:, 1]], axis=1)
        edge_log_strain.append(np.abs(np.log((current_lengths + 1e-9) / (rigid_lengths + 1e-9))))

        current_normals = polygon_normals(current_world, polygons)
        rigid_normals = polygon_normals(rigid_world, polygons)
        cosine = np.clip(np.sum(current_normals * rigid_normals, axis=1), -1.0, 1.0)
        normal_change_deg.append(np.degrees(np.arccos(cosine)))

        if previous_rigid_pixels is not None:
            object_motion_px[frame] = np.percentile(
                np.linalg.norm(rigid_pixels - previous_rigid_pixels, axis=1), 90
            )
        previous_rigid_pixels = rigid_pixels
        world_vertices.append(current_world)
        rigid_vertices.append(rigid_world)

    return {
        "world_vertices": np.asarray(world_vertices, dtype=np.float32),
        "rigid_reference_vertices": np.asarray(rigid_vertices, dtype=np.float32),
        "projected_displacement_px": np.asarray(projected_displacements, dtype=np.float32),
        "edge_log_strain": np.asarray(edge_log_strain, dtype=np.float32),
        "face_normal_change_deg": np.asarray(normal_change_deg, dtype=np.float32),
        "object_motion_px": object_motion_px,
        "edges": edges,
    }


def find_instance_id(attribute_maps, object_name: str) -> int:
    for mapping in attribute_maps[0]:
        if mapping.get("name") == object_name:
            return int(mapping["idx"])
    raise RuntimeError(f"No instance ID found for {object_name}: {attribute_maps[0]}")


def validate_outputs(data: dict, frames: int, height: int, width: int) -> None:
    expected_channels = {
        "colors": 3,
        "depth": None,
        "normals": 3,
        "instance_segmaps": None,
        "forward_flow": 2,
        "backward_flow": 2,
    }
    for key, channels in expected_channels.items():
        values = np.asarray(data[key])
        if values.shape[:3] != (frames, height, width):
            raise RuntimeError(f"Unexpected {key} shape: {values.shape}")
        if channels is not None and values.shape[-1] != channels:
            raise RuntimeError(f"Unexpected {key} channels: {values.shape}")
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"Non-finite values in {key}")


def main() -> None:
    args = parse_args()
    if args.frames < 2:
        raise ValueError("--frames must be at least 2")
    if args.family not in DEFORMATION_FAMILIES and args.severity_px != 0:
        raise ValueError("Only deformation families accept nonzero --severity-px")
    if args.family in DEFORMATION_FAMILIES and args.severity_px <= 0:
        raise ValueError("Deformation families require positive --severity-px")

    started_wall = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bproc.init()
    device_type = args.device_type or os.getenv("BPROC_DEVICE_TYPE", "CUDA").upper()
    bproc.renderer.set_render_devices(desired_gpu_device_type=device_type)
    preferences = bpy.context.preferences.addons["cycles"].preferences
    for cycles_device in preferences.devices:
        cycles_device.use = cycles_device.type == device_type
    bproc.renderer.set_max_amount_of_samples(args.samples)
    bproc.renderer.set_noise_threshold(args.noise_threshold)
    bproc.renderer.set_denoiser("INTEL" if args.denoiser == "intel" else None)
    bproc.renderer.set_world_background([0.035, 0.04, 0.05], strength=0.35)
    bproc.camera.set_resolution(args.width, args.height)
    if args.scene_version == 2:
        # ~62 degree horizontal FOV (v0's effective FOV was ~113 degrees,
        # far wider than typical generated video)
        focal = (args.width / 2.0) / np.tan(np.deg2rad(62.0) / 2.0)
        bproc.camera.set_intrinsics_from_K_matrix(
            np.array([
                [focal, 0.0, args.width / 2.0],
                [0.0, focal, args.height / 2.0],
                [0.0, 0.0, 1.0],
            ]),
            args.width,
            args.height,
        )
    else:
        bproc.camera.set_intrinsics_from_blender_params(lens=42.0)

    if args.scene_version == 2:
        target = build_scene_v2(args.scene_seed, args.family)
    else:
        target = build_scene(args.scene_seed, args.family)
    camera_poses = add_camera_trajectory(
        args.frames, args.scene_seed, args.scene_version
    )
    bproc.utility.set_keyframe_render_interval(frame_start=0, frame_end=args.frames)

    if args.scene_version == 2:
        add_lights_v2()
    else:
        light = bproc.types.Light()
        light.set_type("AREA")
        light.set_location((0.2, -0.8, 3.4))
        light.set_energy(700.0)
        light.set_radius(2.5)

    base_vertices = np.asarray(
        [vertex.co[:] for vertex in target.blender_obj.data.vertices],
        dtype=np.float64,
    )
    if args.family in ("rigid_translate", "moving_bend"):
        target.blender_obj.location.x += 0.55
    bpy.context.scene.frame_set(args.frames - 1)
    if args.family in DEFORMATION_FAMILIES:
        strength, achieved_px, final_vertices = calibrate_deformation(
            target,
            base_vertices,
            args.family,
            args.severity_px,
            args.frames - 1,
            args.width,
            args.height,
        )
    else:
        strength, achieved_px, final_vertices = 0.0, 0.0, base_vertices.copy()
    if args.family in ("rigid_translate", "moving_bend"):
        target.blender_obj.location.x -= 0.55
    animate_target(target, base_vertices, final_vertices, args.family, args.frames)

    geometry = capture_geometry(target, base_vertices, args.frames, args.width, args.height)

    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    bproc.renderer.enable_normals_output()
    started_render = time.perf_counter()
    data = bproc.renderer.render()
    data.update(bproc.renderer.render_segmap(map_by=["instance", "class", "name"]))
    data.update(bproc.renderer.render_optical_flow(
        get_forward_flow=True,
        get_backward_flow=True,
        blender_image_coordinate_style=False,
    ))
    render_seconds = time.perf_counter() - started_render
    validate_outputs(data, args.frames, args.height, args.width)

    target_instance_id = find_instance_id(data["instance_attribute_maps"], "target_object")
    object_masks = np.asarray(data["instance_segmaps"]) == target_instance_id
    deformation_progress = np.linspace(0.0, 1.0, args.frames, dtype=np.float32)
    if args.family in DEFORMATION_FAMILIES:
        deformation_masks = object_masks & (deformation_progress[:, None, None] > 0)
    else:
        deformation_masks = np.zeros_like(object_masks)

    data["camera_intrinsics"] = [bproc.camera.get_intrinsics_as_K_matrix()] * args.frames
    data["camera_poses"] = camera_poses
    data["deformation_masks"] = deformation_masks.astype(np.uint8)
    bproc.writer.write_hdf5(str(args.output_dir / "hdf5"), data)

    rgb_dir = args.output_dir / "rgb"
    rgb_dir.mkdir(exist_ok=True)
    for frame, color in enumerate(data["colors"]):
        iio.imwrite(rgb_dir / f"{frame:06d}.png", color)

    np.savez_compressed(
        args.output_dir / "geometry_gt.npz",
        **geometry,
        deformation_masks=deformation_masks.astype(np.uint8),
    )
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output_dir / "scene.blend"))

    final_displacement = geometry["projected_displacement_px"][-1]
    final_strain = geometry["edge_log_strain"][-1]
    final_normal_change = geometry["face_normal_change_deg"][-1]
    metadata = {
        "schema_version": 1,
        "scene_version": args.scene_version,
        "denoiser": args.denoiser,
        "noise_threshold": args.noise_threshold,
        "scene_seed": args.scene_seed,
        "family": args.family,
        "is_deformation": args.family in DEFORMATION_FAMILIES,
        "target_severity_px": args.severity_px,
        "achieved_projected_p90_px": float(np.percentile(final_displacement, 90)),
        "deformation_strength": strength,
        "frames": args.frames,
        "fps": args.fps,
        "resolution": [args.width, args.height],
        "samples_per_pixel": args.samples,
        "backend": device_type,
        "device_names": [
            device.name for device in preferences.devices
            if device.use and device.type == device_type
        ],
        "target_instance_id": target_instance_id,
        "geometry": {
            "vertices": int(base_vertices.shape[0]),
            "edges": int(geometry["edges"].shape[0]),
            "final_displacement_p50_px": float(np.percentile(final_displacement, 50)),
            "final_displacement_p90_px": float(np.percentile(final_displacement, 90)),
            "final_edge_strain_mean": float(np.mean(final_strain)),
            "final_edge_strain_p95": float(np.percentile(final_strain, 95)),
            "final_normal_change_mean_deg": float(np.mean(final_normal_change)),
            "final_normal_change_p95_deg": float(np.percentile(final_normal_change, 95)),
            "object_motion_p90_px": float(np.percentile(geometry["object_motion_px"], 90)),
        },
        "render_seconds": render_seconds,
        "wall_seconds": time.perf_counter() - started_wall,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
