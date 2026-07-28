#!/usr/bin/env python
"""Reward v3: video-level term evaluation on a benchmark split.

Production conditions: NO GT masks — components are aggregated over the
full frame with the blended tail. Per sequence:

  strain_waft   — strain of direct WAFT flow @k=40 (late window)
  strain_raft   — strain of direct RAFT flow @k=40
  proc_raft     — batched Procrustes residual (RAFT flow + DA3 lift) @k=40

Each aggregated under the execution-plan grid q in {5,10}%, alpha in
{0.1, 0.2} (all four recorded; config selection happens on development
only). SPLIT env selects the split; locked_holdout refuses to run unless
V3_FROZEN=1 is set (one-look discipline).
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
from flow_bakeoff import RaftTV  # noqa: E402
from v3_term import batched_procrustes, strain_map, tail_aggregate  # noqa: E402

DATASET = os.path.join(_REPO, "artifacts", "reward_v3", "blenderproc_dataset_v0")
OUT = os.path.join(_REPO, "artifacts", "reward_v3", "v3_eval")
H, W = 480, 832
K_HORIZON = 40
GRID = [(0.05, 0.1), (0.05, 0.2), (0.10, 0.1), (0.10, 0.2)]
DEV = "cuda"


def main():
    shard = int(os.environ.get("SHARD", 0))
    nshard = int(os.environ.get("NSHARD", 1))
    split = os.environ.get("SPLIT", "development")
    if split == "locked_holdout" and os.environ.get("V3_FROZEN") != "1":
        raise SystemExit("locked_holdout requires V3_FROZEN=1 (one-look discipline)")
    os.makedirs(OUT, exist_ok=True)
    manifest = load_manifest(DATASET, split=split)
    jobs = sorted(manifest, key=lambda m: m["sequence_id"])[shard::nshard]
    out_path = os.path.join(OUT, f"{split}_shard{shard}.jsonl")
    done = {json.loads(l)["sequence_id"] for l in open(out_path)} if os.path.exists(out_path) else set()

    raft = RaftTV()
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
        N = m["frames"]
        files = sorted(glob.glob(os.path.join(seq_dir, "rgb", "*.png")))
        frames_np = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in files]
        t0 = N - 1 - K_HORIZON
        fA = torch.from_numpy(frames_np[t0]).permute(2, 0, 1).float().to(DEV) / 255
        fB = torch.from_numpy(frames_np[t0 + K_HORIZON]).permute(2, 0, 1).float().to(DEV) / 255

        # short-horizon endpoints for the growth fingerprint
        t0s = N - 1 - 8
        fAs = torch.from_numpy(frames_np[t0s]).permute(2, 0, 1).float().to(DEV) / 255
        timing = {}
        t1 = time.time()
        with torch.no_grad():
            fl_waft = worker._waft_flow_batch(fA[None], fB[None])[0]
            fl_waft8 = worker._waft_flow_batch(fAs[None], fB[None])[0]
        timing["waft"] = time.time() - t1
        t1 = time.time()
        fl_raft = raft.flow(fA, fB)
        fl_raft8 = raft.flow(fAs, fB)
        timing["raft"] = time.time() - t1

        t1 = time.time()
        with torch.no_grad():
            pred = worker._da3.inference(frames_np, export_dir=None,
                                         process_res_method="upper_bound_resize", process_res=504)
        timing["da3"] = time.time() - t1
        dep = TF.interpolate(torch.from_numpy(pred.depth).float()[None].to(DEV),
                             size=(H, W), mode="nearest")[0].cpu().numpy()
        sx, sy = W / pred.depth.shape[2], H / pred.depth.shape[1]
        Ks = pred.intrinsics.copy().astype(np.float64)
        Ks[:, 0, :] *= sx
        Ks[:, 1, :] *= sy
        E = np.tile(np.eye(4), (N, 1, 1))
        E[:, :3, :] = pred.extrinsics
        c2w = np.linalg.inv(E)

        t1 = time.time()
        grid = torch.stack(torch.meshgrid(
            torch.arange(H, device=DEV, dtype=torch.float32),
            torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")[::-1], -1)
        pos_raft = grid + fl_raft.permute(1, 2, 0)
        sw40, sr40 = strain_map(fl_waft), strain_map(fl_raft)
        sw8, sr8 = strain_map(fl_waft8), strain_map(fl_raft8)
        consensus40 = torch.minimum(sw40, sr40)
        consensus8 = torch.minimum(sw8, sr8)
        growth = torch.clamp(consensus40 - consensus8, min=0)
        maps = {"strain_waft": sw40,
                "strain_raft": sr40,
                "consensus": consensus40,
                "growth": growth}
        p0, d0, e0 = None, None, None
        depA = torch.from_numpy(dep[t0]).to(DEV)
        depB = torch.from_numpy(dep[t0 + K_HORIZON]).to(DEV)
        ptsA, dA = G.lift_3d(grid, depA, Ks[t0], c2w[t0])
        eA = G.lift_3d.edge_ok
        ptsB, dB = G.lift_3d(pos_raft, depB, Ks[t0 + K_HORIZON], c2w[t0 + K_HORIZON])
        eB = G.lift_3d.edge_ok
        okv = (dA > 0) & (dB > 0) & eA & eB
        proc = batched_procrustes(ptsA, ptsB, okv)
        timing["stats"] = time.time() - t1

        ones = torch.ones(H, W, dtype=torch.bool, device=DEV)
        row = {"sequence_id": m["sequence_id"], "family": m["family"],
               "scene_id": m["scene_id"], "is_deformation": bool(m["is_deformation"]),
               "severity_px": m.get("achieved_projected_p90_px"),
               "split": split, "aggs": {}, "timing": timing,
               "propose_verify": None,
               "elapsed": time.time() - t_start}
        for name, mp in maps.items():
            for q, a in GRID:
                agg, diag = tail_aggregate(mp, ones, q=q, alpha=a)
                row["aggs"][f"{name}|q{int(q*100)}a{a}"] = agg
        # ---- propose-then-verify (maskless region routing)
        # propose: coherent blobs of long-horizon rigid residual
        rigid_pred, dvalid = G.rigid_predict(dep[t0], Ks[t0], c2w[t0], c2w[t0 + K_HORIZON])
        resid = torch.linalg.norm(pos_raft - torch.from_numpy(rigid_pred).to(DEV), dim=-1)
        rv = torch.from_numpy(dvalid).to(DEV)
        med = resid[rv].median()
        cand = (resid > torch.clamp(2.0 * med, min=1.5)) & rv
        # coherence: box-density like the dyn mask
        dens = TF.avg_pool2d(cand.float()[None, None], 15, 1, 7)[0, 0]
        cand = cand & (dens > 0.5)
        import scipy.ndimage as ndi
        labels, nlab = ndi.label(cand.cpu().numpy())
        regions = []
        cons_np = consensus40.cpu().numpy()
        proc_up = TF.interpolate(torch.nan_to_num(proc, nan=0.0)[None, None],
                                 size=(H, W), mode="nearest")[0, 0].cpu().numpy()
        import numpy as _np
        for lab in range(1, nlab + 1):
            mask_r = labels == lab
            area = int(mask_r.sum())
            if area < 400:
                continue
            # verify on the INTERIOR only: the boundary ring has huge strain
            # for rigid and deforming motion alike (motion discontinuity)
            interior = ndi.binary_erosion(mask_r, iterations=7)
            if interior.sum() < 150:
                continue
            regions.append({
                "area": area,
                "interior_area": int(interior.sum()),
                "resid_mean": float(resid.cpu().numpy()[mask_r].mean()),
                "strain_mean": float(cons_np[interior].mean()),
                "proc_mean": float(proc_up[interior][proc_up[interior] > 0].mean())
                             if (proc_up[interior] > 0).any() else None,
            })
        regions.sort(key=lambda r: -r["strain_mean"])
        row_regions = {
            "n_regions": len(regions),
            "proposal_frac": float(cand.float().mean()),
            "top_strain": regions[0]["strain_mean"] if regions else None,
            "top_proc": regions[0]["proc_mean"] if regions else None,
            "regions": regions[:5],
        }

        pv = ~torch.isnan(proc)
        proc0 = torch.where(pv, proc, torch.zeros_like(proc))
        for q, a in GRID:
            agg, diag = tail_aggregate(proc0, pv, q=q, alpha=a, patch=2, min_patches=10)
            row["aggs"][f"proc_raft|q{int(q*100)}a{a}"] = agg
        row["propose_verify"] = row_regions
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        print(f"[{split} s{shard}] {m['sequence_id']} ({row['elapsed']:.0f}s)", flush=True)
    fout.close()
    print(f"[{split} s{shard}] DONE", flush=True)


if __name__ == "__main__":
    main()
