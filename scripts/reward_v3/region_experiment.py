#!/usr/bin/env python
"""Q1 predeclared label-independent region experiment: FEATURE PASS.

Strictly GT-free: RAFT-Large flow (fwd+bwd), DA3 depth/pose lift. Regions
are fixed overlapping multiscale windows (452 per anchor), identical for
every sequence. Channels per (region, anchor, horizon): held-out Sampson
error from a locally RANSAC-fitted fundamental matrix, strain p90, local
3D Procrustes residual p90. Bidirectional agreement is validity only.

Design is frozen in REWARD_V3_RESULTS.md section 13; no thresholds are
tuned here. Labels are joined ONLY in region_analysis.py.
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as TF

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bp_eval_lib import ResultWriter, load_manifest  # noqa: E402
import gt_formulation_study as G  # noqa: E402
from flow_bakeoff import RaftTV  # noqa: E402
from v3_term import batched_procrustes, procrustes_centers, strain_map  # noqa: E402

DATASET = os.path.join(_REPO, "artifacts", "reward_v3", "blenderproc_dataset_v0")
OUT = os.path.join(_REPO, "artifacts", "reward_v3", "region_experiment")
H, W = 480, 832
ANCHORS = (0, 20, 39)
HORIZONS = (8, 20, 40)
SCALES = (64, 128, 256)
DEV = "cuda"
CONFIG = {
    "schema_version": 1, "design": "REWARD_V3_RESULTS.md#13-predeclared",
    "anchors": list(ANCHORS), "horizons": list(HORIZONS), "scales": list(SCALES),
    "cycle_px": 1.5, "border_margin_px": 4, "sampson_grid_stride": 4,
    "sampson_checker_cell": 8, "sampson_min_half": 30, "sampson_cap": 600,
    "sampson_ransac_px": 1.0, "strain_min_px": 200, "proc_min_windows": 4,
    "flow": "raft_tv_C_T_SKHT_K_V2_fullres", "depth": "da3_upper_bound_504",
}


def region_grid():
    """Fixed multiscale windows (scale, x, y), flush-to-border final row/col."""
    regions = []
    for s in SCALES:
        xs = list(range(0, W - s + 1, s // 2))
        if xs[-1] != W - s:
            xs.append(W - s)
        ys = list(range(0, H - s + 1, s // 2))
        if ys[-1] != H - s:
            ys.append(H - s)
        regions.extend((s, x, y) for y in ys for x in xs)
    return regions


def cycle_validity(fl_ab, fl_ba):
    """Valid = fwd-bwd cycle < 1.5 px AND endpoint 4 px inside the image."""
    gy, gx = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32),
                            torch.arange(W, device=DEV, dtype=torch.float32),
                            indexing="ij")
    ex, ey = gx + fl_ab[0], gy + fl_ab[1]
    nx = (ex / (W - 1) * 2 - 1)
    ny = (ey / (H - 1) * 2 - 1)
    samp = TF.grid_sample(fl_ba[None], torch.stack([nx, ny], -1)[None],
                          mode="bilinear", align_corners=True)[0]
    cyc = torch.linalg.norm(fl_ab + samp, dim=0)
    inb = (ex >= 4) & (ex < W - 4) & (ey >= 4) & (ey < H - 4)
    return (cyc < 1.5) & inb


def sampson_dist(F, pa, pb):
    """Sampson distance for Nx2 pixel points under fundamental matrix F."""
    A = np.concatenate([pa, np.ones((len(pa), 1))], 1)
    B = np.concatenate([pb, np.ones((len(pb), 1))], 1)
    Fa = A @ F.T                      # (N,3) = F x_a
    Ftb = B @ F                       # (N,3) = F^T x_b
    num = (B * Fa).sum(1) ** 2
    den = Fa[:, 0] ** 2 + Fa[:, 1] ** 2 + Ftb[:, 0] ** 2 + Ftb[:, 1] ** 2
    return num / np.maximum(den, 1e-12)


def sampson_region(pa4, pb4, val4, par4, y, x, s, rng):
    """Held-out Sampson: fit F on one checker half, score median on the other.

    Inputs are stride-4 grids (H4, W4, ...): source coords, target coords,
    validity, checkerboard parity.
    """
    sl = (slice(y // 4, (y + s) // 4), slice(x // 4, (x + s) // 4))
    v = val4[sl]
    fit_m = v & (par4[sl] == 0)
    hold_m = v & (par4[sl] == 1)
    if fit_m.sum() < 30 or hold_m.sum() < 30:
        return np.nan
    pa_f, pb_f = pa4[sl][fit_m], pb4[sl][fit_m]
    pa_h, pb_h = pa4[sl][hold_m], pb4[sl][hold_m]
    if len(pa_f) > 600:
        idx = rng.choice(len(pa_f), 600, replace=False)
        pa_f, pb_f = pa_f[idx], pb_f[idx]
    if len(pa_h) > 600:
        idx = rng.choice(len(pa_h), 600, replace=False)
        pa_h, pb_h = pa_h[idx], pb_h[idx]
    F, _ = cv2.findFundamentalMat(pa_f.astype(np.float64), pb_f.astype(np.float64),
                                  cv2.FM_RANSAC, 1.0, 0.999)
    if F is None or F.shape != (3, 3):
        return np.nan
    return float(np.median(sampson_dist(F, pa_h, pb_h)))


def main():
    shard = int(os.environ.get("SHARD", 0))
    nshard = int(os.environ.get("NSHARD", 1))
    manifest = load_manifest(DATASET, split="development")
    jobs = sorted(manifest, key=lambda m: m["sequence_id"])[shard::nshard]
    writer = ResultWriter(OUT, "features", CONFIG, shard=shard)
    feat_dir = os.path.join(OUT, "features")
    os.makedirs(feat_dir, exist_ok=True)

    raft = RaftTV()
    from geoflow.reward_server import FastRewardWorker
    from geoflow.waft_loader import WAFT_DIR
    worker = FastRewardWorker(
        device=DEV,
        waft_cfg=os.path.join(WAFT_DIR, "config", "a1", "tar-c-t.json"),
        waft_ckpt=os.path.join(_REPO, "checkpoints", "waft", "tar-c-t.pth"))

    regions = region_grid()
    reg_arr = np.array(regions, np.int32)                 # (R, 3): s, x, y
    R = len(regions)
    pys, pxs = procrustes_centers(H, W)
    pys, pxs = pys.numpy(), pxs.numpy()
    gy4, gx4 = np.mgrid[0:H:4, 0:W:4].astype(np.float32)  # stride-4 grids
    par4 = ((gx4.astype(np.int64) // 8) + (gy4.astype(np.int64) // 8)) % 2
    grid = torch.stack(torch.meshgrid(
        torch.arange(H, device=DEV, dtype=torch.float32),
        torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")[::-1], -1)

    for m in jobs:
        if m["sequence_id"] in writer.done:
            continue
        t_start = time.time()
        seq_dir = os.path.join(DATASET, os.path.dirname(m["geometry_gt"]))
        N = m["frames"]
        files = sorted(glob.glob(os.path.join(seq_dir, "rgb", "*.png")))
        frames_np = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in files]
        frames = {}
        for a in ANCHORS:
            for k in HORIZONS:
                for t in (a, a + k):
                    if t not in frames:
                        frames[t] = torch.from_numpy(frames_np[t]).permute(2, 0, 1).float().to(DEV) / 255

        t1 = time.time()
        with torch.no_grad():
            pred = worker._da3.inference(frames_np, export_dir=None,
                                         process_res_method="upper_bound_resize", process_res=504)
        da3_s = time.time() - t1
        dep = TF.interpolate(torch.from_numpy(pred.depth).float()[None].to(DEV),
                             size=(H, W), mode="nearest")[0]
        sx, sy = W / pred.depth.shape[2], H / pred.depth.shape[1]
        Ks = pred.intrinsics.copy().astype(np.float64)
        Ks[:, 0, :] *= sx
        Ks[:, 1, :] *= sy
        E = np.tile(np.eye(4), (N, 1, 1))
        E[:, :3, :] = pred.extrinsics
        c2w = np.linalg.inv(E)

        feats = np.full((len(ANCHORS), R, len(HORIZONS), 3), np.nan, np.float32)
        valid_px = np.zeros((len(ANCHORS), R, len(HORIZONS)), np.int32)
        for ai, a in enumerate(ANCHORS):
            for ki, k in enumerate(HORIZONS):
                b = a + k
                fl = raft.flow(frames[a], frames[b])
                fl_b = raft.flow(frames[b], frames[a])
                valid = cycle_validity(fl, fl_b)
                st = strain_map(fl)
                pos = grid + fl.permute(1, 2, 0)
                ptsA, dA = G.lift_3d(grid, dep[a], Ks[a], c2w[a])
                eA = G.lift_3d.edge_ok
                ptsB, dB = G.lift_3d(pos, dep[b], Ks[b], c2w[b])
                eB = G.lift_3d.edge_ok
                proc = batched_procrustes(ptsA, ptsB, valid & (dA > 0) & (dB > 0) & eA & eB)
                proc_np = proc.cpu().numpy()

                st_np = st.cpu().numpy()
                val_np = valid.cpu().numpy()
                fl_np = fl.permute(1, 2, 0).cpu().numpy()
                val4 = val_np[::4, ::4]
                pa4 = np.stack([gx4, gy4], -1)
                pb4 = pa4 + fl_np[::4, ::4]
                for ri, (s, x, y) in enumerate(regions):
                    vsl = val_np[y:y + s, x:x + s]
                    nv = int(vsl.sum())
                    valid_px[ai, ri, ki] = nv
                    rng = np.random.default_rng(ri * 9 + ai * 3 + ki)
                    feats[ai, ri, ki, 0] = sampson_region(pa4, pb4, val4, par4, y, x, s, rng)
                    if nv >= 200:
                        feats[ai, ri, ki, 1] = np.percentile(st_np[y:y + s, x:x + s][vsl], 90)
                    cin = (pys >= y) & (pys < y + s)
                    win = (pxs >= x) & (pxs < x + s)
                    sub = proc_np[np.ix_(cin, win)]
                    fin = np.isfinite(sub)
                    if fin.sum() >= 4:
                        feats[ai, ri, ki, 2] = np.percentile(sub[fin], 90)

        fpath = os.path.join(feat_dir, f"{m['sequence_id']}.npz")
        np.savez_compressed(fpath, features=feats, valid_px=valid_px, regions=reg_arr,
                            channels=np.array(["sampson", "strain_p90", "proc_p90"]))
        writer.write({"sequence_id": m["sequence_id"], "family": m["family"],
                      "scene_id": m["scene_id"], "is_deformation": bool(m["is_deformation"]),
                      "severity_px": m.get("achieved_projected_p90_px"),
                      "features_npz": os.path.relpath(fpath, _REPO),
                      "da3_seconds": da3_s, "elapsed": time.time() - t_start})
        print(f"[s{shard}] {m['sequence_id']} "
              f"finite={np.isfinite(feats).mean():.2f} ({time.time()-t_start:.0f}s)", flush=True)
    writer.close()
    print(f"[s{shard}] DONE", flush=True)


if __name__ == "__main__":
    main()
