#!/usr/bin/env python
"""Orchestrate the articulation-first dataset (see the handoff doc)."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKER = Path("tools/blenderproc/dataset/render_articulation_variant.py")
RUNNER = REPO_ROOT / "tools/blenderproc/run_worker.sh"
FAMILIES = ("link_length_drift", "joint_anchor_drift", "link_bend")
PROFILES = ("small", "medium", "large")
PRINT_LOCK = threading.Lock()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", type=Path,
                   default=Path("artifacts/reward_v3/articulation_dataset_v0"))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--scene-count", type=int, default=8)
    p.add_argument("--seed-start", type=int, default=3000)
    p.add_argument("--severities", default="1,2,4,8,16")
    p.add_argument("--frames", type=int, default=80)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--fps", type=float, default=16.0)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def severity_slug(v: float) -> str:
    return f"{v:05.2f}".replace(".", "p")


def split_for_scene(index: int, count: int) -> str:
    if count < 3:
        return "development" if index == 0 else "validation"
    dev_end = max(1, math.ceil(count * 0.625))
    val_end = max(dev_end + 1, math.ceil(count * 0.75))
    if index < dev_end:
        return "development"
    return "validation" if index < val_end else "locked_holdout"


def build_specs(args):
    if args.pilot:
        seeds = range(args.seed_start, args.seed_start + 2)
        profiles = PROFILES[:2]
        severities = (2.0, 4.0, 8.0)
    else:
        seeds = range(args.seed_start, args.seed_start + args.scene_count)
        profiles = PROFILES
        severities = tuple(float(v) for v in args.severities.split(","))
    specs = []
    seeds = list(seeds)
    for i, seed in enumerate(seeds):
        scene = f"scene-{seed:06d}"
        split = split_for_scene(i, len(seeds))
        for prof in profiles:
            control_id = f"{scene}__{prof}__control"
            specs.append({"sequence_id": control_id, "scene_id": scene,
                          "scene_seed": seed, "articulation_profile": prof,
                          "corruption_family": "control", "severity_px": 0.0,
                          "split": split, "control_sequence_id": None})
            for fam in FAMILIES:
                for sev in severities:
                    specs.append({
                        "sequence_id":
                            f"{scene}__{prof}__{fam}-{severity_slug(sev)}px",
                        "scene_id": scene, "scene_seed": seed,
                        "articulation_profile": prof,
                        "corruption_family": fam, "severity_px": sev,
                        "split": split, "control_sequence_id": control_id})
    return specs


def render_one(spec, args, root, gpu):
    seq_dir = root / "sequences" / spec["sequence_id"]
    if (seq_dir / "metadata.json").exists() and not args.force:
        with PRINT_LOCK:
            print(f"[skip {gpu}] {spec['sequence_id']}", flush=True)
        return "skipped"
    seq_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(RUNNER), str(WORKER),
           "--output-dir", str(seq_dir.relative_to(REPO_ROOT)),
           "--scene-seed", str(spec["scene_seed"]),
           "--profile", spec["articulation_profile"],
           "--family", spec["corruption_family"],
           "--severity-px", str(spec["severity_px"]),
           "--frames", str(args.frames), "--width", str(args.width),
           "--height", str(args.height), "--samples", str(args.samples),
           "--fps", str(args.fps)]
    import os
    env = dict(os.environ, GPU_ID=gpu)
    with PRINT_LOCK:
        print(f"[start {gpu}] {spec['sequence_id']}", flush=True)
    done = subprocess.run(cmd, cwd=REPO_ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (seq_dir / "render.log").write_text(done.stdout)
    if done.returncode != 0:
        with PRINT_LOCK:
            print(f"[FAIL {gpu}] {spec['sequence_id']}", flush=True)
        return "failed"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-framerate", str(args.fps),
                    "-i", str(seq_dir / "rgb/%06d.png"), "-c:v", "libx264",
                    "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                    str(seq_dir / "video.mp4")], cwd=REPO_ROOT, check=True)
    with PRINT_LOCK:
        print(f"[done  {gpu}] {spec['sequence_id']}", flush=True)
    return "rendered"


def main():
    args = parse_args()
    root = (REPO_ROOT / args.output_root).resolve()
    specs = build_specs(args)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "manifest.jsonl").open("w") as f:
        for s in specs:
            f.write(json.dumps(dict(
                s, geometry_gt=f"sequences/{s['sequence_id']}/articulation_gt.npz",
                frames=args.frames,
                is_inconsistent=s["corruption_family"] != "control",
            ), sort_keys=True) + "\n")
    gpus = args.gpus.split(",")
    queues = {g: [] for g in gpus}
    for i, spec in enumerate(specs):
        queues[gpus[i % len(gpus)]].append(spec)
    results = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futs = [pool.submit(lambda g=g, q=q: [render_one(s, args, root, g)
                                              for s in q])
                for g, q in queues.items()]
        for fu in futs:
            results.extend(fu.result())
    print(f"Dataset ready: {root} "
          f"({results.count('rendered')} rendered, "
          f"{results.count('skipped')} skipped, "
          f"{results.count('failed')} failed)")


if __name__ == "__main__":
    main()
