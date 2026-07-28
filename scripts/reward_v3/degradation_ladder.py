#!/usr/bin/env python
"""Reward v3: degradation ladder for the GT-winning formulations.

Levels (flow source x geometry source):
    L0: GT flow   + GT geo    (upper bound, from gt_formulation_study)
    L1: WAFT flow + GT geo    (flow estimation cost)
    L2: GT flow   + DA3 geo   (geometry estimation cost)
    L3: WAFT flow + DA3 geo   (production feasibility)

Candidates: strain@8 (flow-only), acc_residual@40, procrustes@40.
Dev split, severities {1,4,16} + controls. Native 480x832 grid.
Shard with SHARD/NSHARD; resumable.
"""
import glob
import json
import os
import sys
import time

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as TF

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bp_eval_lib import load_manifest  # noqa: E402
import gt_formulation_study as G  # noqa: E402  (sample, chain_flow, rigid_predict, lift_3d, stats_io)

DATASET = os.path.join(_REPO, "artifacts", "reward_v3", "blenderproc_dataset_v0")
OUT = os.path.join(_REPO, "artifacts", "reward_v3", "degradation_ladder")
H, W = 480, 832
SEVERITIES = (1.0, 4.0, 16.0)
DEV = "cuda"


def waft_flows(worker, frames_t):
    """Forward and backward WAFT flow for all adjacent pairs, chunked."""
    fwd, bwd = [], []
    for s in range(0, len(frames_t) - 1, 8):
        a = frames_t[s:s + 9][:-1]
        b = frames_t[s + 1:s + 9]
        with torch.no_grad():
            fwd.append(worker._waft_flow_batch(a, b))
            bwd.append(worker._waft_flow_batch(b, a))
    f = torch.cat(fwd).permute(0, 2, 3, 1).contiguous()
    b = torch.cat(bwd).permute(0, 2, 3, 1).contiguous()
    # index-align with GT convention: bflow[t] maps frame t back to t-1
    zeros = torch.zeros(1, H, W, 2, device=DEV)
    return torch.cat([f, zeros]), torch.cat([zeros, b])


def strain_at(pos, valid, k_smooth=5):
    U = pos - torch.stack(torch.meshgrid(
        torch.arange(H, device=DEV, dtype=torch.float32),
        torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")[::-1], -1)
    Ux = torch.gradient(U, dim=1)[0]
    Uy = torch.gradient(U, dim=0)[0]
    J11, J12 = 1 + Ux[..., 0], Uy[..., 0]
    J21, J22 = Ux[..., 1], 1 + Uy[..., 1]
    a = J11**2 + J12**2 + J21**2 + J22**2
    det = J11 * J22 - J12 * J21
    t1 = torch.sqrt(torch.clamp(a + 2 * det, min=0))
    t2 = torch.sqrt(torch.clamp(a - 2 * det, min=0))
    s1, s2 = (t1 + t2) / 2, torch.abs(t1 - t2) / 2
    strain = torch.abs(torch.log(torch.clamp(s1, 1e-3))) + \
             torch.abs(torch.log(torch.clamp(s2, 1e-3)))
    return TF.avg_pool2d(strain[None, None], k_smooth, 1, k_smooth // 2)[0, 0]


def procrustes_grid(pts_seq, valid, edge_ok, sup_g, t0, k, gh, gw, idx):
    p0 = pts_seq[t0].reshape(-1, 3)
    pk = pts_seq[t0 + k].reshape(-1, 3)
    vflat = valid.reshape(-1)
    eflat = edge_ok.reshape(-1)
    win = 5
    res_map = torch.full((gh, gw), float("nan"), device=DEV)
    for wy in range(0, gh - win + 1, 2):
        for wx in range(0, gw - win + 1, 2):
            sel = idx[wy:wy+win, wx:wx+win].reshape(-1)
            ok_ = vflat[sel] & eflat[sel]
            if ok_.sum() < 8:
                continue
            a = p0[sel][ok_]; b = pk[sel][ok_]
            def kr(a, b):
                ac, bc = a - a.mean(0), b - b.mean(0)
                U_, S_, Vt = torch.linalg.svd(ac.T @ bc)
                d = torch.sign(torch.det(Vt.T @ U_.T))
                Dm = torch.diag(torch.tensor([1.0, 1.0, float(d)], device=DEV))
                return torch.linalg.norm((( Vt.T @ Dm @ U_.T) @ ac.T).T - bc, dim=1)
            r1 = kr(a, b)
            keep = r1 <= torch.quantile(r1, 0.7)
            if keep.sum() < 6:
                continue
            res_map[wy + win//2, wx + win//2] = kr(a[keep], b[keep]).median()
    vr = ~torch.isnan(res_map)
    out = {}
    ins, outs = sup_g & vr, (~sup_g) & vr
    out["inside"] = float(res_map[ins].mean()) if ins.any() else None
    out["outside"] = float(res_map[outs].mean()) if outs.any() else None
    return out


def main():
    shard = int(os.environ.get("SHARD", 0))
    nshard = int(os.environ.get("NSHARD", 1))
    os.makedirs(OUT, exist_ok=True)
    manifest = load_manifest(DATASET, split="development")
    jobs = [m for m in sorted(manifest, key=lambda m: m["sequence_id"])
            if (not m["is_deformation"])
            or any(abs(m["achieved_projected_p90_px"] - s) < 0.5 for s in SEVERITIES)]
    jobs = jobs[shard::nshard]
    out_path = os.path.join(OUT, f"ladder_shard{shard}.jsonl")
    done = {json.loads(l)["sequence_id"] for l in open(out_path)} if os.path.exists(out_path) else set()

    from geoflow.reward_server import FastRewardWorker
    from geoflow.waft_loader import WAFT_DIR
    worker = FastRewardWorker(
        device=DEV,
        waft_cfg=os.path.join(WAFT_DIR, "config", "a1", "tar-c-t.json"),
        waft_ckpt=os.path.join(_REPO, "checkpoints", "waft", "tar-c-t.pth"))

    fout = open(out_path, "a")
    for m in jobs:
        if m["sequence_id"] in done:
            continue
        t_start = time.time()
        seq_dir = os.path.join(DATASET, os.path.dirname(m["geometry_gt"]))
        meta = json.load(open(os.path.join(seq_dir, "metadata.json")))
        target_id = meta["target_instance_id"]
        N = m["frames"]
        depth, K, poses, fflow, bflow, inst, _ = G.load_gt(seq_dir, N)
        files = sorted(glob.glob(os.path.join(seq_dir, "rgb", "*.png")))
        frames_t = torch.stack([
            torch.from_numpy(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
            for f in files]).to(DEV)

        flows = {"gtf": (torch.from_numpy(fflow).to(DEV), torch.from_numpy(bflow).to(DEV))}
        flows["waft"] = waft_flows(worker, frames_t)

        # geometry sources
        with torch.no_grad():
            pred = worker._da3.inference(
                [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in files],
                export_dir=None, process_res_method="upper_bound_resize", process_res=504)
        da3_depth = TF.interpolate(torch.from_numpy(pred.depth).float()[None].to(DEV),
                                   size=(H, W), mode="nearest")[0].cpu().numpy()
        sx, sy = W / pred.depth.shape[2], H / pred.depth.shape[1]
        Kd = pred.intrinsics.copy().astype(np.float64)
        Kd[:, 0, :] *= sx
        Kd[:, 1, :] *= sy
        E = np.tile(np.eye(4), (N, 1, 1))
        E[:, :3, :] = pred.extrinsics
        da3_c2w = np.linalg.inv(E)
        geos = {"gtg": (depth, np.tile(K, (N, 1, 1)), poses),
                "da3": (da3_depth, Kd, da3_c2w)}

        support0 = torch.from_numpy(inst[0] == target_id).to(DEV)
        row = {"sequence_id": m["sequence_id"], "family": m["family"],
               "scene_id": m["scene_id"], "is_deformation": bool(m["is_deformation"]),
               "severity_px": m.get("achieved_projected_p90_px"), "levels": {}}

        for fname_, (ff, bf) in flows.items():
            # strain@8 late window (flow-only candidate)
            t0 = N - 1 - 8
            pos8, valid8 = G.chain_flow(ff, bf, t0, 8)
            supt = torch.from_numpy(inst[t0] == target_id).to(DEV)
            st8 = strain_at(pos8, valid8)
            lvl = {"strain@8": G.stats_io(st8.cpu().numpy(), valid8.cpu().numpy(),
                                          supt.cpu().numpy())}
            for gname, (dep, Ks, c2w) in geos.items():
                # acc_residual@40 late
                k = 40
                t0k = N - 1 - k
                posk, validk = G.chain_flow(ff, bf, t0k, k)
                rigid, dvalid = G.rigid_predict(dep[t0k], Ks[t0k], c2w[t0k], c2w[t0k + k])
                res = torch.linalg.norm(posk - torch.from_numpy(rigid).to(DEV), dim=-1)
                v = validk & torch.from_numpy(dvalid).to(DEV)
                supk = torch.from_numpy(inst[t0k] == target_id).to(DEV)
                lvl[f"acc_residual@40|{gname}"] = G.stats_io(
                    res.cpu().numpy(), v.cpu().numpy(), supk.cpu().numpy())

                # procrustes@40: sparse tracks + 3D lift with this geometry
                step = 8
                ys, xs = np.meshgrid(np.arange(0, H, step), np.arange(0, W, step), indexing="ij")
                p = torch.stack([torch.from_numpy(xs).float(), torch.from_numpy(ys).float()], -1).to(DEV)
                gh, gw = p.shape[:2]
                idx = torch.arange(gh * gw, device=DEV).reshape(gh, gw)
                valid = torch.ones(gh, gw, dtype=torch.bool, device=DEV)
                edge_ok = torch.ones(gh, gw, dtype=torch.bool, device=DEV)
                pts_seq = []
                dep_t = torch.from_numpy(dep).to(DEV).float()
                for t in range(t0k, t0k + k + 1):
                    pts, d_ = G.lift_3d(p, dep_t[t], Ks[t], c2w[t])
                    pts_seq.append(pts)
                    valid &= d_ > 0
                    edge_ok &= G.lift_3d.edge_ok
                    if t < t0k + k:
                        fstep = G.sample(ff[t], p)
                        newp = p + fstep
                        bstep = G.sample(bf[t + 1], newp)
                        valid &= (torch.linalg.norm(fstep + bstep, dim=-1) < 1.0)
                        valid &= (newp[..., 0] >= 0) & (newp[..., 0] <= W - 1) & \
                                 (newp[..., 1] >= 0) & (newp[..., 1] <= H - 1)
                        p = newp
                pts_seq = torch.stack(pts_seq)
                sup_g = supk[::step, ::step]
                lvl[f"procrustes@40|{gname}"] = procrustes_grid(
                    pts_seq, valid, edge_ok, sup_g, 0, k, gh, gw, idx)
            row["levels"][fname_] = lvl
        # ---- direct long-baseline WAFT (no chaining): acc_residual + strain
        direct = {}
        for k in (8, 20, 40):
            t0 = N - 1 - k
            with torch.no_grad():
                fd = worker._waft_flow_batch(frames_t[t0:t0+1], frames_t[t0+k:t0+k+1])[0]
            pos = torch.stack(torch.meshgrid(
                torch.arange(H, device=DEV, dtype=torch.float32),
                torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")[::-1], -1)                 + fd.permute(1, 2, 0)
            supt = torch.from_numpy(inst[t0] == target_id).to(DEV)
            ones = torch.ones(H, W, device=DEV, dtype=torch.bool)
            for gname, (dep, Ks, c2w) in geos.items():
                rigid, dvalid = G.rigid_predict(dep[t0], Ks[t0], c2w[t0], c2w[t0 + k])
                res = torch.linalg.norm(pos - torch.from_numpy(rigid).to(DEV), dim=-1)
                v = torch.from_numpy(dvalid).to(DEV)
                direct[f"acc_residual_direct@{k}|{gname}"] = G.stats_io(
                    res.cpu().numpy(), v.cpu().numpy(), supt.cpu().numpy())
            std = strain_at(pos, ones)
            direct[f"strain_direct@{k}"] = G.stats_io(
                std.cpu().numpy(), ones.cpu().numpy(), supt.cpu().numpy())
        row["levels"]["waft_direct"] = direct
        row["elapsed"] = time.time() - t_start
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        print(f"[shard {shard}] {m['sequence_id']} ({row['elapsed']:.0f}s)", flush=True)
    fout.close()
    print(f"[shard {shard}] DONE", flush=True)


if __name__ == "__main__":
    main()
