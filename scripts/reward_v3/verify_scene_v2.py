#!/usr/bin/env python
"""Verification battery for scene-v2 preview sequences.

1. GT self-consistency in the positive-K convention (same loaders as v0):
   pose+depth rigid flow vs stored forward flow (static px), depth
   reprojection error, forward/backward cycle error.
2. Proper render-noise measurement: photometric residual after warping
   frame t+1 back to t with GT flow (texture moves coherently with GT
   flow, so this isolates temporally independent render noise), v0 vs v2.
3. Estimators on upright vs rotated imagery: RAFT-Large direct k=40 EPE
   vs chained GT, and DA3 depth relative error (scale-aligned), on the
   matched clean sequence of scene-001000.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gt_formulation_study as G  # noqa: E402

H, W = 480, 832
DEV = "cuda"
V0 = os.path.join(_REPO, "artifacts/reward_v3/blenderproc_dataset_v0/sequences")
V2 = os.path.join(_REPO, "artifacts/reward_v3/scene_v2_preview/sequences")


def static_mask(inst, target_id, erode=2):
    mask = inst != target_id
    return cv2.erode(mask.astype(np.uint8), np.ones((2 * erode + 1,) * 2, np.uint8)).astype(bool)


def gt_consistency(seq_dir, n=80, pairs=((0, 1), (39, 40), (78, 79), (0, 40), (39, 79))):
    meta = json.load(open(os.path.join(seq_dir, "metadata.json")))
    target_id = meta["target_instance_id"]
    depth, K, poses, fflow, bflow, inst, _ = G.load_gt(seq_dir, n)
    out = {}
    grid = np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1).astype(np.float64)

    epes = []
    for a, b in pairs:
        if b - a == 1:
            flow_ref = fflow[a]
        else:
            ff = torch.from_numpy(fflow).to(DEV)
            bf = torch.from_numpy(bflow).to(DEV)
            pos, valid_chain = G.chain_flow(ff, bf, a, b - a)
            flow_ref = (pos.cpu().numpy() - grid).astype(np.float32)
        pred, dvalid = G.rigid_predict(depth[a], K, poses[a], poses[b])
        static = static_mask(inst[a], target_id) & dvalid & (depth[a] > 0)
        if b - a > 1:
            static &= valid_chain.cpu().numpy()
        # exclude pixels whose GT endpoint is occluded/out of frame
        end = grid + flow_ref
        inb = (end[..., 0] >= 0) & (end[..., 0] < W) & (end[..., 1] >= 0) & (end[..., 1] < H)
        static &= inb
        err = np.linalg.norm(pred - end, axis=-1)[static]
        epes.append((f"{a}->{b}", float(np.median(err)), float(np.percentile(err, 95))))
    out["pose_flow_epe"] = epes

    # depth reprojection 0 -> 40
    a, b = 0, 40
    pred, dvalid = G.rigid_predict(depth[a], K, poses[a], poses[b])
    w2c_b = np.linalg.inv(poses[b])
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    pix = np.stack([xs, ys, np.ones_like(xs)], 0).reshape(3, -1).astype(np.float64)
    pts_c0 = (np.linalg.inv(K) @ pix) * depth[a].reshape(1, -1)
    T = w2c_b @ poses[a]
    z_b = (T[:3, :3] @ pts_c0 + T[:3, 3:4])[2].reshape(H, W)
    db = torch.from_numpy(depth[b]).float()
    sampled = G.sample(db[..., None].to(DEV),
                       torch.from_numpy(pred).float().to(DEV))[..., 0].cpu().numpy()
    static = static_mask(inst[a], target_id) & static_mask(inst[b], target_id, 0) & \
        dvalid & (sampled > 0) & (z_b > 0)
    rel = np.abs(z_b - sampled)[static] / np.maximum(sampled[static], 1e-3)
    # occlusion tolerant: median + fraction within 2%
    out["depth_reproj"] = {"median_rel": float(np.median(rel)),
                           "frac_within_2pct": float((rel < 0.02).mean())}

    # forward/backward cycle, frame 39<->40
    ff = torch.from_numpy(fflow[39]).to(DEV)
    bf = torch.from_numpy(bflow[40]).to(DEV)
    gridt = torch.from_numpy(grid).float().to(DEV)
    back = G.sample(bf, gridt + ff)
    cyc = torch.linalg.norm(ff + back, dim=-1).cpu().numpy()
    static = static_mask(inst[39], target_id)
    out["fwd_bwd_cycle_median"] = float(np.median(cyc[static]))
    return out


def temporal_noise(seq_dir, frames=(20, 40, 60)):
    """Median photometric residual after GT-flow warp of t+1 back to t."""
    meta = json.load(open(os.path.join(seq_dir, "metadata.json")))
    target_id = meta["target_instance_id"]
    n = max(frames) + 2
    depth, K, poses, fflow, bflow, inst, _ = G.load_gt(seq_dir, n)
    paths = sorted(glob.glob(os.path.join(seq_dir, "rgb", "*.png")))
    residuals = []
    grid = np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1).astype(np.float32)
    for t in frames:
        img_t = cv2.imread(paths[t]).astype(np.float32)
        img_n = cv2.imread(paths[t + 1]).astype(np.float32)
        pos = torch.from_numpy(grid + fflow[t]).to(DEV)
        warped = G.sample(torch.from_numpy(img_n).to(DEV), pos).cpu().numpy()
        ff = torch.from_numpy(fflow[t]).to(DEV)
        bf = torch.from_numpy(bflow[t + 1]).to(DEV)
        cyc = torch.linalg.norm(
            ff + G.sample(bf, torch.from_numpy(grid).to(DEV) + ff), dim=-1
        ).cpu().numpy()
        # restrict to depth-valid (v0's void is constant -> zero residual)
        # and low-gradient pixels (texture + warp blur would penalize v2)
        gray = img_t.mean(-1)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        valid = static_mask(inst[t], target_id, 3) & (cyc < 0.5) & \
            (depth[t] > 0) & (np.hypot(gx, gy) < 8.0)
        residuals.append(np.median(np.abs(warped - img_t).mean(-1)[valid]))
    return float(np.median(residuals))


def raft_epe(seq_dir, a=39, k=40):
    from flow_bakeoff import RaftTV
    raft = RaftTV()
    paths = sorted(glob.glob(os.path.join(seq_dir, "rgb", "*.png")))
    frames = {t: torch.from_numpy(
        cv2.cvtColor(cv2.imread(paths[t]), cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().to(DEV) / 255
        for t in (a, a + k)}
    fl = raft.flow(frames[a], frames[a + k])
    depth, K, poses, fflow, bflow, inst, _ = G.load_gt(seq_dir, a + k + 1)
    ff = torch.from_numpy(fflow).to(DEV)
    bf = torch.from_numpy(bflow).to(DEV)
    ref, valid = G.chain_flow(ff, bf, a, k)
    grid = torch.stack(torch.meshgrid(
        torch.arange(H, device=DEV, dtype=torch.float32),
        torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")[::-1], -1)
    epe = torch.linalg.norm(grid + fl.permute(1, 2, 0) - ref, dim=-1)[valid]
    return float(epe.median())


def da3_depth_err(seq_dir, frames=(0, 20, 39, 40, 60, 79)):
    from geoflow.reward_server import FastRewardWorker
    from geoflow.waft_loader import WAFT_DIR
    import torch.nn.functional as TF
    worker = FastRewardWorker(
        device=DEV,
        waft_cfg=os.path.join(WAFT_DIR, "config", "a1", "tar-c-t.json"),
        waft_ckpt=os.path.join(_REPO, "checkpoints", "waft", "tar-c-t.pth"))
    paths = sorted(glob.glob(os.path.join(seq_dir, "rgb", "*.png")))
    imgs = [cv2.cvtColor(cv2.imread(paths[t]), cv2.COLOR_BGR2RGB) for t in frames]
    with torch.no_grad():
        pred = worker._da3.inference(imgs, export_dir=None,
                                     process_res_method="upper_bound_resize", process_res=504)
    est = TF.interpolate(torch.from_numpy(pred.depth).float()[None],
                         size=(H, W), mode="nearest")[0].numpy()
    depth, K, poses, fflow, bflow, inst, _ = G.load_gt(seq_dir, max(frames) + 1)
    errs = []
    for i, t in enumerate(frames):
        gt = depth[t]
        ok = (gt > 0) & (gt < 1e5) & (est[i] > 0)
        scale = np.median(gt[ok] / est[i][ok])
        errs.append(np.median(np.abs(est[i] * scale - gt)[ok] / gt[ok]))
    return float(np.median(errs))


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    v2_seqs = sorted(glob.glob(os.path.join(V2, "scene-001000__*")))
    if which in ("all", "gt"):
        for seq in v2_seqs:
            name = os.path.basename(seq)
            r = gt_consistency(seq)
            print(f"\n[GT] {name}")
            for pair, med, p95 in r["pose_flow_epe"]:
                print(f"  pose->flow EPE {pair}: median {med:.4f}px p95 {p95:.4f}px")
            print(f"  depth reproj 0->40: median rel {r['depth_reproj']['median_rel']:.5f}, "
                  f"within2% {r['depth_reproj']['frac_within_2pct']:.3f}")
            print(f"  fwd/bwd cycle median: {r['fwd_bwd_cycle_median']:.4f}px")
    if which in ("all", "noise"):
        for tag, seq in (("v0", os.path.join(V0, "scene-001000__clean")),
                         ("v2", os.path.join(V2, "scene-001000__clean"))):
            print(f"[NOISE] {tag} clean: GT-warp photometric residual "
                  f"{temporal_noise(seq):.3f} / 255")
    if which in ("all", "est"):
        for tag, seq in (("v0", os.path.join(V0, "scene-001000__clean")),
                         ("v2", os.path.join(V2, "scene-001000__clean"))):
            print(f"[RAFT] {tag} clean k=40 EPE median: {raft_epe(seq):.3f}px")
        for tag, seq in (("v0", os.path.join(V0, "scene-001000__clean")),
                         ("v2", os.path.join(V2, "scene-001000__clean"))):
            print(f"[DA3]  {tag} clean depth median rel err: {da3_depth_err(seq):.4f}")


if __name__ == "__main__":
    main()
