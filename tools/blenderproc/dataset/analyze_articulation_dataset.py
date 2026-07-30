#!/usr/bin/env python
"""Hard-failing verification for the articulation dataset (handoff checks)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

TOL_SEVERITY = 0.05
MIN_VISIBLE_PX = 40


def load_manifest(root: Path):
    return [json.loads(l) for l in (root / "manifest.jsonl").read_text().splitlines()]


def gt(root: Path, sid: str):
    return np.load(root / "sequences" / sid / "articulation_gt.npz")


def meta(root: Path, sid: str):
    return json.loads((root / "sequences" / sid / "metadata.json").read_text())


def frame0(root: Path, sid: str):
    with h5py.File(root / "sequences" / sid / "hdf5/0.hdf5") as f:
        return np.array(f["colors"]).astype(np.int16)


def cam(root: Path, sid: str, frame: int):
    with h5py.File(root / "sequences" / sid / f"hdf5/{frame}.hdf5") as f:
        return np.array(f["camera_intrinsics"]), np.array(f["camera_poses"])


def visible_px(root: Path, sid: str, frames: int, part_ids):
    counts = np.zeros((frames, len(part_ids)), np.int64)
    for t in range(frames):
        with h5py.File(root / "sequences" / sid / f"hdf5/{t}.hdf5") as f:
            seg = np.array(f["instance_segmaps"])
        for i, pid in enumerate(part_ids):
            counts[t, i] = (seg == pid).sum()
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path,
                    default=Path("artifacts/reward_v3/articulation_dataset_v0"))
    args = ap.parse_args()
    rows = load_manifest(args.root)
    frames = rows[0]["frames"]
    failures = []

    def fail(msg):
        failures.append(msg)
        print("FAIL:", msg)

    controls = {r["sequence_id"]: r for r in rows
                if r["corruption_family"] == "control"}
    if len({r["sequence_id"] for r in rows}) != len(rows):
        fail("duplicate sequence ids")
    for r in rows:
        sid = r["sequence_id"]
        seq_dir = args.root / "sequences" / sid
        if not (seq_dir / "metadata.json").exists():
            fail(f"{sid}: missing render")
            continue
        m = meta(args.root, sid)
        g = gt(args.root, sid)
        for key in g.files:
            if not np.all(np.isfinite(g[key].astype(np.float64))) \
                    and g[key].dtype.kind == "f":
                fail(f"{sid}: non-finite GT {key}")
        # (2) camera constant across frames
        K0, P0 = cam(args.root, sid, 0)
        Kl, Pl = cam(args.root, sid, frames - 1)
        if not (np.allclose(K0, Kl) and np.allclose(P0, Pl)):
            fail(f"{sid}: camera not constant")
        # (3) root link transform constant
        T = g["part_world_transforms"]           # (frames, 3 links, 4, 4)
        if np.abs(T[:, 0] - T[0, 0]).max() > 1e-9:
            fail(f"{sid}: link1/root transform not constant")
        # (8) visibility
        pid = list(m["part_instance_ids"].values())
        vis = visible_px(args.root, sid, frames, pid)
        if vis.min() < MIN_VISIBLE_PX:
            fail(f"{sid}: link below {MIN_VISIBLE_PX}px visible (min {vis.min()})")
        if r["corruption_family"] == "control":
            # (5) control residuals and gaps zero
            if g["part_rigid_residual_px_p90"].max() > 1e-3:
                fail(f"{sid}: control rigid residual "
                     f"{g['part_rigid_residual_px_p90'].max():.2e}")
            if g["joint_gap_px"].max() > 1e-3:
                fail(f"{sid}: control joint gap {g['joint_gap_px'].max():.2e}")
            continue
        # ---- corrupt-only checks vs matched control
        cid = r["control_sequence_id"]
        gc = gt(args.root, cid)
        # (1) frame-0 identical within one 8-bit level
        d0 = np.abs(frame0(args.root, sid) - frame0(args.root, cid)).max()
        if d0 > 1:
            fail(f"{sid}: frame0 differs from control by {d0} levels")
        # (2b) identical camera across the pair
        Kc, Pc = cam(args.root, cid, 0)
        if not (np.allclose(K0, Kc) and np.allclose(P0, Pc)):
            fail(f"{sid}: camera differs from control")
        # (4) same joint trajectories
        if np.abs(g["joint_angles"] - gc["joint_angles"]).max() > 1e-9:
            fail(f"{sid}: joint trajectories differ from control")
        # (6) achieved severity
        if abs(m["achieved_severity_px"] - r["severity_px"]) > TOL_SEVERITY:
            fail(f"{sid}: severity {m['achieved_severity_px']:.3f} vs "
                 f"{r['severity_px']}")
        # (7) monotone over time (after clean interval, allow tiny jitter)
        prog = g["event_progress"]
        if r["corruption_family"] == "joint_anchor_drift":
            series = g["joint_gap_px"][:, 1]
        else:
            series = g["part_rigid_residual_px_p90"][:, 2]
        active = prog > 1e-6
        if np.any(series[~active] > 0.05):
            fail(f"{sid}: corruption visible during clean interval "
                 f"({series[~active].max():.3f}px)")
        diffs = np.diff(series[active])
        if np.any(diffs < -0.05 * max(series.max(), 1e-6)):
            fail(f"{sid}: corruption not monotone over time")
    # (7b) monotone across severity levels + (10) split integrity
    from collections import defaultdict
    ladder = defaultdict(dict)
    for r in rows:
        if r["corruption_family"] == "control":
            continue
        sid = r["sequence_id"]
        if not (args.root / "sequences" / sid / "metadata.json").exists():
            continue
        ladder[(r["scene_id"], r["articulation_profile"],
                r["corruption_family"])][r["severity_px"]] = \
            meta(args.root, sid)["achieved_severity_px"]
    for key, sevs in ladder.items():
        vals = [sevs[s] for s in sorted(sevs)]
        if any(b <= a for a, b in zip(vals, vals[1:])):
            fail(f"{key}: achieved severity not monotone across levels {vals}")
    scene_split = {}
    for r in rows:
        if scene_split.setdefault(r["scene_id"], r["split"]) != r["split"]:
            fail(f"{r['scene_id']}: split leak")
    print(f"\n{len(rows)} sequences checked: "
          f"{'ALL CHECKS PASS' if not failures else f'{len(failures)} FAILURES'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
