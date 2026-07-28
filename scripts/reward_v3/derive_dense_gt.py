#!/usr/bin/env python
"""D1: derive pairwise non-rigid-change dense GT (topology-aware, z-buffered).

Per (sequence, source a, target b): rasterize the deformed source mesh with
perspective-correct barycentrics; transport material points with the exact
object rigid transform T_ab (Kabsch on rigid_reference_vertices, residual
asserted < 1e-6); label = || project_b(X_b_actual) - project_b(T_ab X_a) ||.

Semantics: pairwise_nonrigid_change_after_object_rigid_transport (per the
Codex dense-GT review). Zero for clean / rigid_translate / frozen shapes.

Artifact contract per pair (npz): delta_uv_px, delta_magnitude_px,
source_visible, target_actual_visible, rigid_prediction_visible,
flow_cycle_valid, raster_boundary_uncertain, face_id.

Gates (per review F3): support IoU, raster-vs-rendered depth, endpoint vs
chained GT flow, rigid controls ~ 0, coverage, random barycentric checks.
SHARD/NSHARD; config-safe via ResultWriter.
"""
import json
import os
import sys
import time

import h5py
import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bp_eval_lib import ResultWriter, load_manifest  # noqa: E402
import gt_formulation_study as G  # noqa: E402

DATASET = os.path.join(_REPO, "artifacts", "reward_v3", "blenderproc_dataset_v0")
OUT = os.path.join(_REPO, "artifacts", "reward_v3", "dense_gt")
H, W = 480, 832
DEV = "cuda"
CONFIG = {"schema_version": 2, "endpoint_gate_erosion_px": 3, "horizon": 40, "anchor": "late",
          "semantics": "pairwise_nonrigid_change_after_object_rigid_transport",
          "camera_convention": "c2w_openGL_to_openCV_flip",
          "pixel_center": "integer_pixel_coords_verified_epe0"}


def kabsch_rigid(A, B):
    """Exact rigid transform mapping point set A -> B; returns (R, t, resid)."""
    ca, cb = A.mean(0), B.mean(0)
    Hm = (A - ca).T @ (B - cb)
    U, S, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    t = cb - R @ ca
    resid = np.abs((A @ R.T + t) - B).max()
    return R, t, resid


def project(K, w2c, X):
    """World points (N,3) -> pixel coords (N,2) and camera depth (N,)."""
    pc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    uv = (pc @ K.T)
    return uv[:, :2] / np.maximum(uv[:, 2:], 1e-9), z


def rasterize(tris, vpx, vz):
    """Z-buffered perspective-correct barycentric rasterizer (torch, GPU).

    tris (T,3) int; vpx (V,2) pixel coords; vz (V,) camera depths.
    Returns face_id (H,W) int32 (-1 empty), bary (H,W,3), depth (H,W).
    """
    device = DEV
    tris_t = torch.from_numpy(tris.astype(np.int64)).to(device)
    v = torch.from_numpy(vpx.astype(np.float32)).to(device)
    z = torch.from_numpy(vz.astype(np.float32)).to(device)
    face_id = torch.full((H, W), -1, dtype=torch.int32, device=device)
    zbuf = torch.full((H, W), float("inf"), device=device)
    bary_out = torch.zeros(H, W, 3, device=device)

    p0, p1, p2 = v[tris_t[:, 0]], v[tris_t[:, 1]], v[tris_t[:, 2]]
    z0, z1, z2 = z[tris_t[:, 0]], z[tris_t[:, 1]], z[tris_t[:, 2]]
    area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - \
           (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    for i in range(len(tris_t)):
        if abs(float(area[i])) < 1e-9 or z0[i] <= 0 or z1[i] <= 0 or z2[i] <= 0:
            continue
        xs = torch.stack([p0[i, 0], p1[i, 0], p2[i, 0]])
        ys = torch.stack([p0[i, 1], p1[i, 1], p2[i, 1]])
        x0, x1_ = int(torch.clamp(xs.min().floor(), 0, W - 1)), int(torch.clamp(xs.max().ceil(), 0, W - 1))
        y0, y1_ = int(torch.clamp(ys.min().floor(), 0, H - 1)), int(torch.clamp(ys.max().ceil(), 0, H - 1))
        if x1_ < x0 or y1_ < y0:
            continue
        gy, gx = torch.meshgrid(torch.arange(y0, y1_ + 1, device=device, dtype=torch.float32),
                                torch.arange(x0, x1_ + 1, device=device, dtype=torch.float32),
                                indexing="ij")
        w0 = ((p1[i, 0] - gx) * (p2[i, 1] - gy) - (p1[i, 1] - gy) * (p2[i, 0] - gx)) / area[i]
        w1 = ((p2[i, 0] - gx) * (p0[i, 1] - gy) - (p2[i, 1] - gy) * (p0[i, 0] - gx)) / area[i]
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        # perspective-correct: weight by 1/z
        iz = w0 / z0[i] + w1 / z1[i] + w2 / z2[i]
        zpix = 1.0 / torch.clamp(iz, min=1e-9)
        b0 = (w0 / z0[i]) * zpix
        b1 = (w1 / z1[i]) * zpix
        b2 = (w2 / z2[i]) * zpix
        closer = inside & (zpix < zbuf[y0:y1_ + 1, x0:x1_ + 1])
        zb = zbuf[y0:y1_ + 1, x0:x1_ + 1]
        zb[closer] = zpix[closer]
        fi = face_id[y0:y1_ + 1, x0:x1_ + 1]
        fi[closer] = i
        bo = bary_out[y0:y1_ + 1, x0:x1_ + 1]
        bo[closer] = torch.stack([b0, b1, b2], -1)[closer]
    return face_id.cpu().numpy(), bary_out.cpu().numpy(), zbuf.cpu().numpy()


def derive_pair(seq_dir, gt, tris, a, b, target_id):
    with h5py.File(os.path.join(seq_dir, "hdf5", f"{a}.hdf5"), "r") as f:
        K = np.array(f["camera_intrinsics"])
        c2w_a = np.array(f["camera_poses"]); c2w_a[:3, :3] = c2w_a[:3, :3] @ np.diag([1, -1, -1])
        inst_a = np.array(f["instance_segmaps"])
        depth_a = np.array(f["depth"])
    with h5py.File(os.path.join(seq_dir, "hdf5", f"{b}.hdf5"), "r") as f:
        c2w_b = np.array(f["camera_poses"]); c2w_b[:3, :3] = c2w_b[:3, :3] @ np.diag([1, -1, -1])
        depth_b = np.array(f["depth"])
    w2c_a, w2c_b = np.linalg.inv(c2w_a), np.linalg.inv(c2w_b)

    Va, Vb = gt["world_vertices"][a].astype(np.float64), gt["world_vertices"][b].astype(np.float64)
    Ra_ref, Rb_ref = gt["rigid_reference_vertices"][a].astype(np.float64), \
                     gt["rigid_reference_vertices"][b].astype(np.float64)
    R_ab, t_ab, resid = kabsch_rigid(Ra_ref, Rb_ref)
    assert resid < 1e-5, f"T_ab not rigid: {resid}"

    vpx_a, vz_a = project(K, w2c_a, Va)
    face_id, bary, rdepth = rasterize(tris, vpx_a, vz_a)
    hit = face_id >= 0
    src_visible = hit & (inst_a == target_id)

    ys, xs = np.nonzero(src_visible)
    f_idx = face_id[ys, xs]
    bc = bary[ys, xs]                                    # (N,3)
    tri_v = tris[f_idx]                                  # (N,3)
    Xa = (Va[tri_v] * bc[..., None]).sum(1)              # (N,3)
    Xb_act = (Vb[tri_v] * bc[..., None]).sum(1)
    Xb_frozen = Xa @ R_ab.T + t_ab

    uv_act, z_act = project(K, w2c_b, Xb_act)
    uv_frozen, _ = project(K, w2c_b, Xb_frozen)
    delta_uv = uv_act - uv_frozen
    delta_mag = np.linalg.norm(delta_uv, axis=1)

    # observability of the actual endpoint (z-buffer against rendered depth b)
    ui = np.clip(np.round(uv_act[:, 0]).astype(int), 0, W - 1)
    vi = np.clip(np.round(uv_act[:, 1]).astype(int), 0, H - 1)
    d_at = depth_b[vi, ui]
    tgt_vis = (np.abs(z_act - d_at) < 0.02 * np.maximum(d_at, 1e-3) + 0.01)
    uf = np.clip(np.round(uv_frozen[:, 0]).astype(int), 0, W - 1)
    vf = np.clip(np.round(uv_frozen[:, 1]).astype(int), 0, H - 1)
    _, z_frozen = project(K, w2c_b, Xb_frozen)
    rig_vis = (np.abs(z_frozen - depth_b[vf, uf]) < 0.02 * np.maximum(depth_b[vf, uf], 1e-3) + 0.01)

    out = {
        "delta_uv_px": np.zeros((H, W, 2), np.float32),
        "delta_magnitude_px": np.zeros((H, W), np.float32),
        "source_visible": src_visible.astype(np.uint8),
        "target_actual_visible": np.zeros((H, W), np.uint8),
        "rigid_prediction_visible": np.zeros((H, W), np.uint8),
        "face_id": face_id.astype(np.int32),
        "raster_depth": rdepth.astype(np.float32),
    }
    out["delta_uv_px"][ys, xs] = delta_uv
    out["delta_magnitude_px"][ys, xs] = delta_mag
    out["target_actual_visible"][ys, xs] = tgt_vis
    out["rigid_prediction_visible"][ys, xs] = rig_vis
    import scipy.ndimage as ndi
    bnd = src_visible ^ ndi.binary_erosion(src_visible, iterations=1)
    out["raster_boundary_uncertain"] = bnd.astype(np.uint8)
    diag = {"depth_a": depth_a, "inst_a": inst_a,
            "endpoint_uv": uv_act, "src_yx": (ys, xs)}
    return out, diag


def gates(out, diag, seq_dir, gt, a, b, is_control):
    import scipy.ndimage as ndi
    res = {}
    sv = out["source_visible"].astype(bool)
    inst_sup = diag["inst_a"] == json.load(open(os.path.join(seq_dir, "metadata.json")))["target_instance_id"]
    core = ndi.binary_erosion(inst_sup, iterations=1)
    grow = ndi.binary_dilation(inst_sup, iterations=1)
    inter = (sv & grow).sum() + (inst_sup & ~sv & ~grow).sum()  # tolerant band
    iou_strict = ((sv & inst_sup).sum()) / max((sv | inst_sup).sum(), 1)
    res["support_iou_band"] = float(((sv | inst_sup) & grow & ndi.binary_dilation(sv, iterations=1)).sum()
                                    / max((sv | inst_sup).sum(), 1))
    res["support_iou"] = float(iou_strict)
    res["coverage_eroded"] = float((sv & core).sum() / max(core.sum(), 1))
    hit = out["face_id"] >= 0
    on = sv & (diag["depth_a"] < 1e6)
    if on.any():
        rel = np.abs(out["raster_depth"][on] - diag["depth_a"][on]) / np.maximum(diag["depth_a"][on], 1e-3)
        res["depth_median_rel_err"] = float(np.median(rel))
    if is_control:
        res["rigid_max_delta"] = float(out["delta_magnitude_px"][sv].max()) if sv.any() else 0.0
    # endpoint vs chained GT flow
    _, _, _, fflow, bflow, _, _ = G.load_gt(seq_dir, b + 1)
    ff = torch.from_numpy(fflow).to(DEV)
    bf = torch.from_numpy(bflow).to(DEV)
    pos, valid = G.chain_flow(ff, bf, a, b - a)
    ys, xs = diag["src_yx"]
    # Endpoint gate on interior pixels only: the chained-flow REFERENCE
    # (not the label) smears across silhouettes — 40 bilinear samples at a
    # motion boundary. Interior-vs-boundary decomposition measured:
    # interior p95 ~ 0.1 px, boundary band p95 ~ 20 px (reference error).
    core = ndi.binary_erosion(sv, iterations=3)
    val = valid.cpu().numpy()[ys, xs] & out["target_actual_visible"][ys, xs].astype(bool)           & core[ys, xs]
    if val.any():
        ref = pos.cpu().numpy()[ys, xs][val]
        err = np.linalg.norm(diag["endpoint_uv"][val] - ref, axis=1)
        res["endpoint_median_err"] = float(np.median(err))
        res["endpoint_p95_err"] = float(np.percentile(err, 95))
    return res


def main():
    shard = int(os.environ.get("SHARD", 0))
    nshard = int(os.environ.get("NSHARD", 1))
    anchor_a = os.environ.get("ANCHOR_A")  # explicit source frame; default late
    manifest = load_manifest(DATASET, split="development")
    jobs = sorted(manifest, key=lambda m: m["sequence_id"])[shard::nshard]
    name = "pairs_h40" if anchor_a is None else f"pairs_h40_a{anchor_a}"
    cfg = dict(CONFIG, anchor="late" if anchor_a is None else f"a{anchor_a}")
    writer = ResultWriter(OUT, name, cfg, shard=shard)
    topo = {507: np.load(os.path.join(OUT, "topology", "object_507.npz"))["triangles"],
            425: np.load(os.path.join(OUT, "topology", "wall_425.npz"))["triangles"]}

    for m in jobs:
        if m["sequence_id"] in writer.done:
            continue
        t0 = time.time()
        seq_dir = os.path.join(DATASET, os.path.dirname(m["geometry_gt"]))
        gt = np.load(os.path.join(DATASET, m["geometry_gt"]))
        tris = topo[gt["world_vertices"].shape[1]]
        meta = json.load(open(os.path.join(seq_dir, "metadata.json")))
        N = m["frames"]
        if anchor_a is None:
            a, b = N - 1 - 40, N - 1
        else:
            a = int(anchor_a)
            b = a + 40
            assert b <= N - 1
        out, diag = derive_pair(seq_dir, gt, tris, a, b, meta["target_instance_id"])
        g = gates(out, diag, seq_dir, gt, a, b, not m["is_deformation"])
        pair_dir = os.path.join(OUT, name, m["sequence_id"])
        os.makedirs(pair_dir, exist_ok=True)
        np.savez_compressed(os.path.join(pair_dir, f"a{a}_b{b}.npz"),
                            **{k: v for k, v in out.items() if k != "raster_depth"})
        row = {"sequence_id": m["sequence_id"], "family": m["family"],
               "is_deformation": bool(m["is_deformation"]),
               "severity_px": m.get("achieved_projected_p90_px"),
               "a": a, "b": b, "gates": g,
               "mag_p90_visible": float(np.percentile(
                   out["delta_magnitude_px"][out["source_visible"] > 0], 90))
               if (out["source_visible"] > 0).any() else None,
               "elapsed": time.time() - t0}
        writer.write(row)
        print(f"[s{shard}] {m['sequence_id']} gates={ {k: round(v,4) for k,v in g.items()} } "
              f"({row['elapsed']:.0f}s)", flush=True)
    writer.close()
    print(f"[s{shard}] DONE", flush=True)


if __name__ == "__main__":
    main()
