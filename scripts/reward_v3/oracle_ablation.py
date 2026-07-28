#!/usr/bin/env python
"""Reward v3 Step 4: oracle ablations A-D on the BlenderProc dev split.

Per sequence (stride 1, masks off, adjacent pairs only), computes the reward
maps under four input regimes:

    A: DA3 depth/pose + WAFT flow      (current estimated pipeline)
    B: GT  depth/pose + WAFT flow      (isolates depth/pose estimation)
    C: DA3 depth/pose + GT flow        (isolates flow estimation)
    D: GT  depth/pose + GT flow        (upper-bound geometry signal)

Rigid flow for B/D is DERIVED from GT depth+pose (camera-only); Blender's
forward_flow (full scene flow) is only ever used as flow_pred. Conventions
verified exactly (clean scene, EPE=0): camera_poses = cam2world, OpenGL axes.

Inside/outside stats use the instance-segmentation target support (works for
controls too); deformation-mask stats additionally recorded for deformations.

Shard with SHARD/NSHARD; resumable via oracle_shard<k>.jsonl.
"""
import glob
import json
import os
import sys
import time

import cv2
import h5py
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bp_eval_lib import inside_outside, load_manifest, mask_to_patch_occupancy, mask_to_pixel  # noqa: E402

DATASET = os.path.join(_REPO, "artifacts", "reward_v3", "blenderproc_dataset_v0")
OUT = os.path.join(_REPO, "artifacts", "reward_v3", "blenderproc_reward_eval")
H_PROC, W_PROC = 280, 504          # DA3 processing grid for 832x480 @ res 504
SEVERITIES = (4.0, 16.0)
GL_FLIP = np.diag([1.0, -1.0, -1.0])


def gt_to_w2c(pose_c2w_gl):
    c2w = pose_c2w_gl.copy()
    c2w[:3, :3] = c2w[:3, :3] @ GL_FLIP
    return np.linalg.inv(c2w)[:3, :]


def load_gt_sequence(seq_dir, n_frames):
    depths, poses, flows, inst = [], [], [], []
    K = None
    for i in range(n_frames):
        with h5py.File(os.path.join(seq_dir, "hdf5", f"{i}.hdf5"), "r") as f:
            d = np.array(f["depth"])
            depths.append(np.where(d > 1e6, 0.0, d).astype(np.float32))
            K = np.array(f["camera_intrinsics"])
            poses.append(gt_to_w2c(np.array(f["camera_poses"])))
            flows.append(np.array(f["forward_flow"]).astype(np.float32))
            inst.append(np.array(f["instance_segmaps"]))
    return (np.stack(depths), K.astype(np.float32), np.stack(poses).astype(np.float32),
            np.stack(flows), np.stack(inst))


def resize_depths(depths, h, w):
    return np.stack([cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST) for d in depths])


def resize_flows(flows, h, w):
    sx, sy = w / flows.shape[2], h / flows.shape[1]
    out = []
    for fl in flows:
        r = cv2.resize(fl, (w, h), interpolation=cv2.INTER_LINEAR)
        r[..., 0] *= sx
        r[..., 1] *= sy
        out.append(r)
    return np.stack(out).transpose(0, 3, 1, 2)  # (N, 2, H, W)


def main():
    import torch
    import torch.nn.functional as TF
    import torchvision.transforms.functional as TVF
    from geoflow.reward_server import (
        FastRewardWorker, compute_pair_rewards, compute_relative_poses_batch,
        depth_pose_to_flow_batch, warp_depth_batch, warp_image_batch)
    from geoflow.waft_loader import WAFT_DIR

    shard = int(os.environ.get("SHARD", 0))
    nshard = int(os.environ.get("NSHARD", 1))
    device = "cuda"

    manifest = load_manifest(DATASET, split="development")
    jobs = [m for m in sorted(manifest, key=lambda m: m["sequence_id"])
            if (not m["is_deformation"])
            or any(abs(m["achieved_projected_p90_px"] - s) < 0.5 for s in SEVERITIES)]
    jobs = jobs[shard::nshard]

    out_path = os.path.join(OUT, f"oracle_shard{shard}.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["sequence_id"] for l in open(out_path)}

    worker = FastRewardWorker(
        device=device,
        waft_cfg=os.path.join(WAFT_DIR, "config", "a1", "tar-c-t.json"),
        waft_ckpt=os.path.join(_REPO, "checkpoints", "waft", "tar-c-t.pth"),
    )
    torch_ = worker.torch

    fout = open(out_path, "a")
    for m in jobs:
        if m["sequence_id"] in done:
            continue
        t0 = time.time()
        seq_dir = os.path.join(DATASET, os.path.dirname(m["geometry_gt"]))
        meta = json.load(open(os.path.join(seq_dir, "metadata.json")))
        target_id = meta["target_instance_id"]
        files = sorted(glob.glob(os.path.join(seq_dir, "rgb", "*.png")))
        frames = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in files]
        N = len(frames)
        P = N - 1

        gt_depth, gt_K, gt_w2c, gt_flow, gt_inst = load_gt_sequence(seq_dir, N)
        gt_masks = np.load(os.path.join(DATASET, m["geometry_gt"]))["deformation_masks"]

        # common processing grid
        frame_t = torch_.stack([
            TVF.resize(torch_.from_numpy(f).permute(2, 0, 1).float() / 255.0,
                       [H_PROC, W_PROC], antialias=True) for f in frames]).to(device)

        # --- estimated geometry (DA3)
        with torch_.no_grad():
            pred = worker._da3.inference(frames, export_dir=None,
                                         process_res_method="upper_bound_resize",
                                         process_res=504)
        da3_depth = TF.interpolate(torch_.from_numpy(pred.depth).float().to(device).unsqueeze(1),
                                   size=(H_PROC, W_PROC), mode="bilinear", align_corners=False)[:, 0]
        sx, sy = W_PROC / pred.depth.shape[2], H_PROC / pred.depth.shape[1]
        Ks_da3 = torch_.from_numpy(pred.intrinsics.copy().astype(np.float32)).to(device)
        Ks_da3[:, 0, :] *= sx
        Ks_da3[:, 1, :] *= sy
        R_da3, t_da3 = compute_relative_poses_batch(pred.extrinsics, device)

        # --- GT geometry on the same grid
        gtd = torch_.from_numpy(resize_depths(gt_depth, H_PROC, W_PROC)).float().to(device)
        Kg = gt_K.copy()
        Kg[0, :] *= W_PROC / 832.0
        Kg[1, :] *= H_PROC / 480.0
        Ks_gt = torch_.from_numpy(Kg.astype(np.float32)).to(device).expand(N, 3, 3).contiguous()
        R_gt, t_gt = compute_relative_poses_batch(gt_w2c, device)

        # --- flows
        with torch_.no_grad():
            flow_waft = worker._waft_flow_batch(frame_t[:-1], frame_t[1:])
        flow_gt = torch_.from_numpy(resize_flows(gt_flow[:-1], H_PROC, W_PROC)).float().to(device)

        # --- DINO features of originals (shared)
        dino_feats, ph, pw = worker._dino_extract_batch(frame_t)

        # target support masks
        inst_support = (gt_inst == target_id)
        row = {"sequence_id": m["sequence_id"], "family": m["family"],
               "scene_id": m["scene_id"], "is_deformation": bool(m["is_deformation"]),
               "severity_px": m.get("achieved_projected_p90_px"), "variants": {}}

        VARIANTS = {
            "A": (da3_depth, Ks_da3, R_da3, t_da3, flow_waft),
            "B": (gtd, Ks_gt, R_gt, t_gt, flow_waft),
            "C": (da3_depth, Ks_da3, R_da3, t_da3, flow_gt),
            "D": (gtd, Ks_gt, R_gt, t_gt, flow_gt),
        }
        for vname, (dep, Ks, Rr, tr, fpred) in VARIANTS.items():
            flow_rigid = depth_pose_to_flow_batch(dep[:-1], Ks[:-1], Ks[1:], Rr, tr, device)
            depth_warped = warp_depth_batch(dep[:-1], Ks[:-1], Ks[1:], Rr, tr, device)
            warped = warp_image_batch(frame_t[1:], fpred, device)
            dino_warped, _, _ = worker._dino_extract_batch(warped)
            ones = torch_.ones(P, 1, H_PROC, W_PROC, device=device)
            valid = TF.interpolate(warp_image_batch(ones, fpred, device),
                                   size=(ph, pw), mode="bilinear", align_corners=False)[:, 0]
            out = compute_pair_rewards(
                flow_pred=fpred, flow_rigid=flow_rigid, depth_tgt=dep[1:],
                depth_warped=depth_warped, feats_src=dino_feats[:-1],
                feats_warped=dino_warped, flow_warp_ok=(valid > 0.5).float(),
                return_maps=True)
            maps = out["maps"]
            vrow = {"mean_R": float(out["r_combined"].mean()),
                    "mean_r_geo": float(out["r_geo"].mean()),
                    "mean_r_dino": float(out["r_dino"].mean()),
                    "pair_stats": []}
            for p in range(0, P, 4):
                sup = inst_support[p]
                if not sup.any():
                    continue
                px = mask_to_pixel(sup, H_PROC, W_PROC).astype(np.float64)
                occ = mask_to_patch_occupancy(sup, ph, pw)
                ps = {"pair": p, "support_frac": float(sup.mean()),
                      "def_frac": float((gt_masks[p] > 0).mean())}
                for k in ("epe_norm", "depth_rel_err", "geo_quality"):
                    arr = maps[k][p].cpu().numpy()
                    w = maps["geo_weights"][p].cpu().numpy()
                    ps[k] = inside_outside(arr, w, px, k)
                ps["cos_dist"] = inside_outside(
                    maps["cos_dist"][p].cpu().numpy(),
                    maps["dino_weights"][p].cpu().numpy(), occ, "cos_dist")
                vrow["pair_stats"].append(ps)
            row["variants"][vname] = vrow
        row["elapsed"] = time.time() - t0
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        print(f"[shard {shard}] {m['sequence_id']} A={row['variants']['A']['mean_R']:+.4f} "
              f"D={row['variants']['D']['mean_R']:+.4f} ({row['elapsed']:.0f}s)", flush=True)
    fout.close()
    print(f"[shard {shard}] DONE", flush=True)


if __name__ == "__main__":
    main()
