#!/usr/bin/env python
"""Reward v3 Step 2: baseline the current reward on the BlenderProc dev split.

Scores every development sequence at strides 1/2/4/8 with the exact current
reward config (occ+dyn+long on, motion floor off). Computes inside/outside-
target map statistics inline against the GT deformation masks (Step 3 input)
and persists raw maps only for deterministic representative pairs.

Resumable: existing (sequence, stride) rows in scores.jsonl are skipped.
Shard with SHARD/NSHARD env vars (one process per GPU).

Usage:
    CUDA_VISIBLE_DEVICES=0 SHARD=0 NSHARD=8 python scripts/reward_v3/score_blenderproc.py
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bp_eval_lib import (  # noqa: E402
    inside_outside, load_manifest, mask_to_patch_occupancy, mask_to_pixel,
    ERROR_MAPS,
)

DATASET = os.path.join(_REPO, "artifacts", "reward_v3", "blenderproc_dataset_v0")
OUT_DEFAULT = os.path.join(_REPO, "artifacts", "reward_v3", "blenderproc_reward_eval")
SCHEMA_VERSION = 1
STRIDES = (1, 2, 4, 8)
# deterministic representative pairs (strided-pair indices) for raw-map dumps
MAP_DUMP_STRIDE = 2
MAP_DUMP_PAIRS = (5, 20, 35)


def load_frames(seq_dir, stride):
    files = sorted(glob.glob(os.path.join(seq_dir, "rgb", "*.png")))[::stride]
    return [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in files]


def enc(frames):
    return [cv2.imencode(".png", cv2.cvtColor(f, cv2.COLOR_RGB2BGR))[1].tobytes()
            for f in frames]


def pair_map_stats(maps, masks_gt, stride, is_deformation):
    """Per-pair inside/outside stats vs the GT deformation mask."""
    P, Hp, Wp = maps["epe_norm"].shape
    ph, pw = maps["cos_dist"].shape[1:3]
    rows = []
    for p in range(P):
        src_frame = p * stride
        if src_frame >= masks_gt.shape[0]:
            break
        gt = masks_gt[src_frame] > 0
        row = {"pair": p, "gt_frac": float(gt.mean())}
        if is_deformation and gt.any():
            px_mask = mask_to_pixel(gt, Hp, Wp).astype(np.float64)
            occ = mask_to_patch_occupancy(gt, ph, pw)
            for k in ("epe_norm", "depth_rel_err", "geo_quality"):
                row[k] = inside_outside(maps[k][p], maps["geo_weights"][p], px_mask, k)
            row["cos_dist"] = inside_outside(
                maps["cos_dist"][p], maps["dino_weights"][p], occ, "cos_dist")
            # how much of the target the masks erase
            dyn = maps["dyn_mask"][p] if maps.get("dyn_mask") is not None else None
            noc = maps["noc_mask"][p] if maps.get("noc_mask") is not None else None
            row["dyn_erase_frac"] = float((dyn * px_mask).sum() / max(px_mask.sum(), 1)) if dyn is not None else 0.0
            row["noc_erase_frac"] = float(((1 - noc) * px_mask).sum() / max(px_mask.sum(), 1)) if noc is not None else 0.0
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--split", default="development")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N jobs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "maps"), exist_ok=True)

    shard = int(os.environ.get("SHARD", 0))
    nshard = int(os.environ.get("NSHARD", 1))

    manifest = load_manifest(DATASET, split=args.split)
    jobs = [(m, s) for m in sorted(manifest, key=lambda m: m["sequence_id"])
            for s in STRIDES if s in m["available_frame_strides"]]
    jobs = jobs[shard::nshard]
    if args.limit:
        jobs = jobs[: args.limit]

    scores_path = os.path.join(args.out, f"scores_shard{shard}.jsonl")
    done = set()
    if os.path.exists(scores_path):
        for line in open(scores_path):
            r = json.loads(line)
            done.add((r["sequence_id"], r["stride"]))

    if shard == 0:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=_REPO,
                                capture_output=True, text=True).stdout.strip()
        with open(os.path.join(args.out, "run_config.json"), "w") as f:
            json.dump({
                "schema_version": SCHEMA_VERSION, "git_commit": commit,
                "split": args.split, "strides": STRIDES,
                "config": {"use_occlusion_masking": True, "use_dynamic_masking": True,
                           "use_long_pairs": True, "use_confidence_gating": False,
                           "motion_floor_px": 0.0},
                "dataset": DATASET, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, f, indent=2)

    from geoflow.reward_server import FastRewardWorker
    from geoflow.waft_loader import WAFT_DIR
    worker = FastRewardWorker(
        device="cuda",
        waft_cfg=os.path.join(WAFT_DIR, "config", "a1", "tar-c-t.json"),
        waft_ckpt=os.path.join(_REPO, "checkpoints", "waft", "tar-c-t.pth"),
        use_occlusion_masking=True,
        use_dynamic_masking=True,
    )

    fout = open(scores_path, "a")
    for m, stride in jobs:
        if (m["sequence_id"], stride) in done:
            continue
        seq_dir = os.path.join(DATASET, os.path.dirname(m["geometry_gt"]))
        t0 = time.time()
        frames = load_frames(seq_dir, stride)
        gt = np.load(os.path.join(DATASET, m["geometry_gt"]))
        masks_gt = gt["deformation_masks"]
        r = worker.score_video(enc(frames), fps=16.0 / stride, export_maps=True)
        maps = r["maps"]
        row = {
            "sequence_id": m["sequence_id"], "stride": stride,
            "family": m["family"], "scene_id": m["scene_id"],
            "is_deformation": bool(m["is_deformation"]),
            "severity_px": m.get("achieved_projected_p90_px"),
            "expected_rank": m.get("expected_rank"),
            "score": r["score"], "mean_R": r["mean_R"], "min_R": r["min_R"],
            "std_R": r["std_R"], "mean_r_geo": r["mean_r_geo"],
            "mean_r_dino": r["mean_r_dino"], "mean_R_long": r["mean_R_long"],
            "mean_r_geo_long": r["mean_r_geo_long"],
            "mean_r_dino_long": r["mean_r_dino_long"],
            "mean_flow_px": r["mean_flow_px"],
            "noc_coverage": r["mean_noc_coverage"], "dyn_frac": r["mean_dyn_frac"],
            "pairs": [{"R": p["R"], "r_geo": p["r_geo"], "r_dino": p["r_dino"]}
                      for p in r["pairs"]],
            "map_stats": pair_map_stats(maps, masks_gt, stride, m["is_deformation"]),
            "elapsed": time.time() - t0,
        }
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        # deterministic representative raw maps
        if stride == MAP_DUMP_STRIDE:
            for p in MAP_DUMP_PAIRS:
                if p >= maps["epe_norm"].shape[0]:
                    continue
                d = os.path.join(args.out, "maps", m["sequence_id"], f"stride-{stride}", f"pair{p:03d}")
                os.makedirs(d, exist_ok=True)
                np.savez_compressed(
                    os.path.join(d, "raw_maps.npz"),
                    **{k: maps[k][p] for k in
                       ("epe_norm", "depth_rel_err", "geo_quality", "cos_dist",
                        "geo_weights", "dino_weights")},
                    dyn_mask=maps["dyn_mask"][p] if maps.get("dyn_mask") is not None else np.zeros(1),
                    noc_mask=maps["noc_mask"][p] if maps.get("noc_mask") is not None else np.zeros(1),
                    frame=maps["frames"][p])
        print(f"[shard {shard}] {m['sequence_id']} s{stride} score={r['score']:+.4f} "
              f"({row['elapsed']:.1f}s)", flush=True)
    fout.close()
    print(f"[shard {shard}] DONE", flush=True)


if __name__ == "__main__":
    main()
