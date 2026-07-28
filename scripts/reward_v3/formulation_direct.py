#!/usr/bin/env python
"""Reward v3: geometry-referenced formulations on DIRECT long-baseline flow.

acc_residual_direct@40 and procrustes_direct@40 with RAFT-Large / RoMa flow
plus DA3 geometry. Procrustes needs only the two endpoint frames (grid at
t0, grid+flow lifted at t0+k) — no chaining, so accurate direct flow makes
it production-viable. Latency is recorded per component.

FLOW_MODEL in {raft_tv, roma}; SHARD/NSHARD; resumable.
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
from bp_eval_lib import load_manifest  # noqa: E402
import gt_formulation_study as G  # noqa: E402
from flow_bakeoff import RaftTV, RomaFlow  # noqa: E402

DATASET = os.path.join(_REPO, "artifacts", "reward_v3", "blenderproc_dataset_v0")
OUT = os.path.join(_REPO, "artifacts", "reward_v3", "formulation_direct")
H, W = 480, 832
SEVERITIES = (1.0, 4.0, 16.0)
K_HORIZON = 40
DEV = "cuda"


def lift(pos, depth_np, K, c2w):
    dep = torch.from_numpy(depth_np).to(DEV).float()
    pts, d = G.lift_3d(pos, dep, K, c2w)
    return pts, d, G.lift_3d.edge_ok


def procrustes_direct(p0, pk, ok, sup, step=8, win=5):
    """Window Kabsch between two endpoint point sets on the full grid."""
    gh, gw = H // step, W // step
    p0g = p0[::step, ::step].reshape(-1, 3)
    pkg = pk[::step, ::step].reshape(-1, 3)
    okg = ok[::step, ::step].reshape(-1)
    supg = sup[::step, ::step]
    idx = torch.arange(gh * gw, device=DEV).reshape(gh, gw)
    res_map = torch.full((gh, gw), float("nan"), device=DEV)
    for wy in range(0, gh - win + 1, 2):
        for wx in range(0, gw - win + 1, 2):
            sel = idx[wy:wy+win, wx:wx+win].reshape(-1)
            m_ = okg[sel]
            if m_.sum() < 8:
                continue
            a, b = p0g[sel][m_], pkg[sel][m_]
            def kr(a, b):
                ac, bc = a - a.mean(0), b - b.mean(0)
                U_, S_, Vt = torch.linalg.svd(ac.T @ bc)
                d = torch.sign(torch.det(Vt.T @ U_.T))
                Dm = torch.diag(torch.tensor([1.0, 1.0, float(d)], device=DEV))
                return torch.linalg.norm(((Vt.T @ Dm @ U_.T) @ ac.T).T - bc, dim=1)
            r1 = kr(a, b)
            keep = r1 <= torch.quantile(r1, 0.7)
            if keep.sum() < 6:
                continue
            res_map[wy + win//2, wx + win//2] = kr(a[keep], b[keep]).median()
    vr = ~torch.isnan(res_map)
    ins, outs = supg & vr, (~supg) & vr
    return {"inside": float(res_map[ins].mean()) if ins.any() else None,
            "outside": float(res_map[outs].mean()) if outs.any() else None}


def main():
    shard = int(os.environ.get("SHARD", 0))
    nshard = int(os.environ.get("NSHARD", 1))
    model_name = os.environ.get("FLOW_MODEL", "raft_tv")
    os.makedirs(OUT, exist_ok=True)
    manifest = load_manifest(DATASET, split="development")
    jobs = [m for m in sorted(manifest, key=lambda m: m["sequence_id"])
            if (not m["is_deformation"])
            or any(abs(m["achieved_projected_p90_px"] - s) < 0.5 for s in SEVERITIES)]
    jobs = jobs[shard::nshard]
    out_path = os.path.join(OUT, f"{model_name}_shard{shard}.jsonl")
    done = {json.loads(l)["sequence_id"] for l in open(out_path)} if os.path.exists(out_path) else set()

    flow_model = {"raft_tv": RaftTV, "roma": RomaFlow}[model_name]()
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
        files = sorted(glob.glob(os.path.join(seq_dir, "rgb", "*.png")))
        frames_np = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in files]
        t0 = N - 1 - K_HORIZON

        with h5_support(seq_dir, t0) as inst_t0:
            sup = torch.from_numpy(inst_t0 == target_id).to(DEV)

        t_da3 = time.time()
        with torch.no_grad():
            pred = worker._da3.inference(frames_np, export_dir=None,
                                         process_res_method="upper_bound_resize", process_res=504)
        da3_seconds = time.time() - t_da3
        dep = TF.interpolate(torch.from_numpy(pred.depth).float()[None].to(DEV),
                             size=(H, W), mode="nearest")[0].cpu().numpy()
        sx, sy = W / pred.depth.shape[2], H / pred.depth.shape[1]
        Ks = pred.intrinsics.copy().astype(np.float64)
        Ks[:, 0, :] *= sx
        Ks[:, 1, :] *= sy
        E = np.tile(np.eye(4), (N, 1, 1))
        E[:, :3, :] = pred.extrinsics
        c2w = np.linalg.inv(E)

        fA = torch.from_numpy(frames_np[t0]).permute(2, 0, 1).float().to(DEV) / 255
        fB = torch.from_numpy(frames_np[t0 + K_HORIZON]).permute(2, 0, 1).float().to(DEV) / 255
        t_flow = time.time()
        fl = flow_model.flow(fA, fB)
        flow_seconds = time.time() - t_flow

        grid = torch.stack(torch.meshgrid(
            torch.arange(H, device=DEV, dtype=torch.float32),
            torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")[::-1], -1)
        pos = grid + fl.permute(1, 2, 0)

        t_stat = time.time()
        # acc_residual vs DA3 rigid prediction
        rigid, dvalid = G.rigid_predict(dep[t0], Ks[t0], c2w[t0], c2w[t0 + K_HORIZON])
        res = torch.linalg.norm(pos - torch.from_numpy(rigid).to(DEV), dim=-1)
        v = torch.from_numpy(dvalid).to(DEV)
        acc = G.stats_io(res.cpu().numpy(), v.cpu().numpy(), sup.cpu().numpy())

        # procrustes between the two lifted endpoint sets
        p0, d0, e0 = lift(grid, dep[t0], Ks[t0], c2w[t0])
        pk, dk, ek = lift(pos, dep[t0 + K_HORIZON], Ks[t0 + K_HORIZON], c2w[t0 + K_HORIZON])
        ok = (d0 > 0) & (dk > 0) & e0 & ek
        proc = procrustes_direct(p0, pk, ok, sup)
        stat_seconds = time.time() - t_stat

        row = {"sequence_id": m["sequence_id"], "family": m["family"],
               "scene_id": m["scene_id"], "is_deformation": bool(m["is_deformation"]),
               "severity_px": m.get("achieved_projected_p90_px"),
               "acc_residual": acc, "procrustes": proc,
               "timing": {"da3": da3_seconds, "flow": flow_seconds, "stat": stat_seconds},
               "elapsed": time.time() - t_start}
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        print(f"[{model_name} s{shard}] {m['sequence_id']} ({row['elapsed']:.0f}s)", flush=True)
    fout.close()
    print(f"[{model_name} s{shard}] DONE", flush=True)


class h5_support:
    def __init__(self, seq_dir, t):
        self.path = os.path.join(seq_dir, "hdf5", f"{t}.hdf5")

    def __enter__(self):
        import h5py
        self.f = h5py.File(self.path, "r")
        return np.array(self.f["instance_segmaps"])

    def __exit__(self, *a):
        self.f.close()


if __name__ == "__main__":
    main()
