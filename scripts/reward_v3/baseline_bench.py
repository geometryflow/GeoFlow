#!/usr/bin/env python
"""Reward v3: score the epipolar and MEt3R baseline rewards on the benchmark.

Same dev subset as the ladder (severities 1/4/16 + controls), stride 2
(their normal operating regime, 40 frames). Question: do the baseline
consistency metrics see synthetic deformation at all?

METRIC in {epipolar, met3r}; SHARD/NSHARD; resumable.
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bp_eval_lib import load_manifest  # noqa: E402

DATASET = os.path.join(_REPO, "artifacts", "reward_v3", "blenderproc_dataset_v0")
OUT = os.path.join(_REPO, "artifacts", "reward_v3", "baseline_bench")
SEVERITIES = (1.0, 4.0, 16.0)


def main():
    shard = int(os.environ.get("SHARD", 0))
    nshard = int(os.environ.get("NSHARD", 1))
    metric = os.environ["METRIC"]
    os.makedirs(OUT, exist_ok=True)
    manifest = load_manifest(DATASET, split="development")
    jobs = [m for m in sorted(manifest, key=lambda m: m["sequence_id"])
            if (not m["is_deformation"])
            or any(abs(m["achieved_projected_p90_px"] - s) < 0.5 for s in SEVERITIES)]
    jobs = jobs[shard::nshard]
    out_path = os.path.join(OUT, f"{metric}_shard{shard}.jsonl")
    done = {json.loads(l)["sequence_id"] for l in open(out_path)} if os.path.exists(out_path) else set()

    if metric == "epipolar":
        from geoflow.epipolar import EpipolarScorer
        scorer = EpipolarScorer(device="cuda")
        score_one = lambda v: float(scorer([v])[0][0])
    else:
        from geoflow.met3r_scorer import MEt3RScorer
        scorer = MEt3RScorer(device="cuda")
        score_one = lambda v: float(scorer([v])[0])

    fout = open(out_path, "a")
    for m in jobs:
        if m["sequence_id"] in done:
            continue
        t0 = time.time()
        seq_dir = os.path.join(DATASET, os.path.dirname(m["geometry_gt"]))
        files = sorted(glob.glob(os.path.join(seq_dir, "rgb", "*.png")))[::2]
        video = np.stack([cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in files])
        try:
            s = score_one(video)
        except Exception as e:
            s = None
        row = {"sequence_id": m["sequence_id"], "family": m["family"],
               "scene_id": m["scene_id"], "is_deformation": bool(m["is_deformation"]),
               "severity_px": m.get("achieved_projected_p90_px"),
               "score": s, "elapsed": time.time() - t0}
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        print(f"[{metric} s{shard}] {m['sequence_id']} score={s} ({row['elapsed']:.0f}s)", flush=True)
    fout.close()
    print(f"[{metric} s{shard}] DONE", flush=True)


if __name__ == "__main__":
    main()
