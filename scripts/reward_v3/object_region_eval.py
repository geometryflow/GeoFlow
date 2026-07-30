#!/usr/bin/env python
"""Object-region structure score on v1 (the decisive split-score test).

Scoring region = the rendered target-instance mask (ALL families,
including clean — unlike target_mask, which zeroes clean). Calibration
still uses the true dynamic masks (background-only support). Implemented
by passing INVERTED instance masks as score_masks: the routing step then
keeps exactly the correspondences on the object at both endpoints.

run:    SHARD/NSHARD env, --protocol mixed|static_probe
report: static ladder (clean vs bend margins, severity rho) and the
        mixed relative test (moving_bend vs rigid_translate, per scene
        and severity) for raw and static_pnp_depth_scale.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bp_eval_lib import ResultWriter, load_results  # noqa: E402
from geco_static_eval import DATASET, FRAME_INDICES, load_rgb_paths  # noqa: E402
from geometry_backbone_bake import OUTPUT as GEOMETRY_ROOT, manifest_rows  # noqa: E402
from geometry_background_calibration_eval import (  # noqa: E402
    CalibratedBackgroundScorer,
)
from motion_mask_benchmark import target_mask  # noqa: E402

OUTPUT = Path(os.environ.get(
    "BP_OBJ_ROOT", REPO / "artifacts/reward_v3/object_region_v1"
))
BACKBONE = "monst3r_global_100"
VARIANTS = ("raw", "static_pnp_depth_scale")


def instance_masks(row: dict, device) -> list[torch.Tensor]:
    sequence_dir = DATASET / Path(row["geometry_gt"]).parent
    with (sequence_dir / "metadata.json").open() as handle:
        instance_id = int(json.load(handle)["target_instance_id"])
    masks = []
    for frame in FRAME_INDICES:
        with h5py.File(sequence_dir / f"hdf5/{frame}.hdf5", "r") as handle:
            masks.append(torch.from_numpy(
                handle["instance_segmaps"][()] == instance_id
            ).to(device=device, dtype=torch.bool))
    return masks


def run(protocol: str) -> None:
    shard = int(os.environ.get("SHARD", 0))
    nshard = int(os.environ.get("NSHARD", 1))
    rows = manifest_rows(protocol)[shard::nshard]
    writer = ResultWriter(
        OUTPUT / protocol,
        f"object_region_{protocol}",
        {"schema_version": 1, "backbone": BACKBONE, "protocol": protocol,
         "region": "target_instance_mask_both_endpoints",
         "calibration": "background-only, unchanged"},
        shard=shard,
    )
    scorer = CalibratedBackgroundScorer(
        GEOMETRY_ROOT / BACKBONE / protocol, "cuda"
    )
    for row in rows:
        if row["sequence_id"] in writer.done:
            continue
        scorer.sequence_id = row["sequence_id"]
        cal_masks = [
            torch.from_numpy(target_mask(DATASET, row, frame)).to("cuda")
            for frame in FRAME_INDICES
        ]
        score_masks = [~mask for mask in instance_masks(row, "cuda")]
        started = time.perf_counter()
        result = scorer.score(load_rgb_paths(row), cal_masks, routed=True,
                              score_masks=score_masks)
        writer.write({
            "sequence_id": row["sequence_id"], "scene_id": row["scene_id"],
            "family": row["family"],
            "severity_px": float(row.get("achieved_projected_p90_px") or 0),
            "variants": {
                v: {"structure": result["variants"][v]["structure"],
                    "pairs": [p["structure"] for p in result["variants"][v]["pairs"]]}
                for v in VARIANTS
            },
            "elapsed_seconds": time.perf_counter() - started,
        })
        print(f"[obj {protocol} s{shard}] {row['sequence_id']}", flush=True)
    writer.close()


def find(rows, scene, family, severity=None):
    m = [r for r in rows if r["scene_id"] == scene and r["family"] == family
         and (severity is None or round(r["severity_px"]) == severity)]
    assert len(m) == 1, (scene, family, severity, len(m))
    return m[0]


def report() -> None:
    static_rows = list(load_results(OUTPUT / "static_probe", "object_region_static_probe")[0].values())
    mixed_rows = list(load_results(OUTPUT / "mixed", "object_region_mixed")[0].values())
    scenes = sorted({r["scene_id"] for r in static_rows})
    for variant in VARIANTS:
        val = lambda r: r["variants"][variant]["structure"]["mean"]  # noqa: E731
        print(f"\n=== {variant} (object-region structure mean) ===")
        margins, rhos = {1: [], 4: [], 16: []}, []
        for scene in scenes:
            clean = val(find(static_rows, scene, "clean"))
            bends = {s: val(find(static_rows, scene, "bend", s)) for s in (1, 4, 16)}
            for s in (1, 4, 16):
                margins[s].append(bends[s] - clean)
            from scipy.stats import spearmanr
            rhos.append(spearmanr((0, 1, 4, 16),
                                  (clean, bends[1], bends[4], bends[16])).statistic)
        print("STATIC ladder: margin>0 fraction per severity: " +
              ", ".join(f"{s}px {np.mean([m > 0 for m in margins[s]]):.0%}"
                        f" (med {np.median(margins[s]):+.5f})" for s in (1, 4, 16)) +
              f" | severity rho median {np.nanmedian(rhos):.2f}")
        det = {s: [] for s in (1, 2, 4, 8, 16)}
        anti = []
        for scene in scenes:
            rigid = val(find(mixed_rows, scene, "rigid_translate"))
            clean = val(find(mixed_rows, scene, "clean"))
            anti.append(rigid - clean)
            for s in det:
                det[s].append(val(find(mixed_rows, scene, "moving_bend", s)) - rigid)
        print("MIXED relative test (moving_bend > rigid): " +
              ", ".join(f"{s}px {sum(d > 0 for d in det[s])}/5" for s in det))
        print("       median increments: " +
              ", ".join(f"{np.median(det[s]):+.5f}" for s in det))
        print(f"       object-region motion tax (rigid-clean): med {np.median(anti):+.5f} "
              f"IQR [{np.percentile(anti, 25):+.5f}, {np.percentile(anti, 75):+.5f}]")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1])
