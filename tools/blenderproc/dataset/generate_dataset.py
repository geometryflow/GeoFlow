#!/usr/bin/env python3

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading


REPO_ROOT = Path(__file__).resolve().parents[3]
WORKER = Path("tools/blenderproc/dataset/render_variant.py")
RUNNER = REPO_ROOT / "tools/blenderproc/run_worker.sh"
DEFORMATION_FAMILIES = (
    "bend",
    "twist",
    "bulge",
    "uniform_scale",
    "moving_bend",
    "wall_bend",
)
PRINT_LOCK = threading.Lock()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/reward_v3/blenderproc_dataset_v0"),
    )
    parser.add_argument("--scene-count", type=int, default=2)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--families", default=",".join(DEFORMATION_FAMILIES))
    parser.add_argument("--severities", default="1,2,4,8,16")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--fps", type=float, default=16.0)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--heldout-family", default="twist")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--force-families", default="")
    parser.add_argument("--scene-version", type=int, choices=(1, 2), default=1)
    parser.add_argument("--denoiser", choices=("none", "intel"), default="none")
    parser.add_argument("--noise-threshold", type=float, default=0.05)
    return parser.parse_args()


def severity_slug(value: float) -> str:
    return f"{value:05.2f}".replace(".", "p")


def build_specs(args: argparse.Namespace) -> list[dict]:
    families = parse_csv(args.families)
    unknown = sorted(set(families) - set(DEFORMATION_FAMILIES))
    if unknown:
        raise ValueError(f"Unknown deformation families: {unknown}")
    severities = sorted({float(value) for value in parse_csv(args.severities)})
    if not severities or severities[0] <= 0:
        raise ValueError("--severities must contain positive values")

    specs = []
    for scene_index in range(args.scene_count):
        seed = args.seed_start + scene_index
        scene_id = f"scene-{seed:06d}"
        specs.extend([
            {
                "sequence_id": f"{scene_id}__clean",
                "scene_id": scene_id,
                "scene_index": scene_index,
                "scene_seed": seed,
                "family": "clean",
                "severity_px": 0.0,
            },
            {
                "sequence_id": f"{scene_id}__rigid-translate",
                "scene_id": scene_id,
                "scene_index": scene_index,
                "scene_seed": seed,
                "family": "rigid_translate",
                "severity_px": 0.0,
            },
        ])
        if "wall_bend" in families:
            specs.append({
                "sequence_id": f"{scene_id}__wall-clean",
                "scene_id": scene_id,
                "scene_index": scene_index,
                "scene_seed": seed,
                "family": "wall_clean",
                "severity_px": 0.0,
            })
        for family in families:
            for severity in severities:
                specs.append({
                    "sequence_id": f"{scene_id}__{family}-{severity_slug(severity)}px",
                    "scene_id": scene_id,
                    "scene_index": scene_index,
                    "scene_seed": seed,
                    "family": family,
                    "severity_px": severity,
                })
    return specs


def split_for_scene(scene_index: int, scene_count: int) -> str:
    if scene_count < 3:
        return "development" if scene_index == 0 else "validation"
    development_end = max(1, math.ceil(scene_count * 0.625))
    validation_end = max(development_end + 1, math.ceil(scene_count * 0.75))
    if scene_index < development_end:
        return "development"
    if scene_index < validation_end:
        return "validation"
    return "locked_holdout"


def encode_video(sequence_dir: Path, fps: float) -> None:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(sequence_dir / "rgb/%06d.png"),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(sequence_dir / "video.mp4"),
    ]
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def render_one(spec: dict, args: argparse.Namespace, output_root: Path, gpu_id: str) -> dict:
    sequence_dir = output_root / "sequences" / spec["sequence_id"]
    metadata_path = sequence_dir / "metadata.json"
    video_path = sequence_dir / "video.mp4"
    forced_families = set(parse_csv(args.force_families))
    force_sequence = args.force or spec["family"] in forced_families
    if metadata_path.exists() and video_path.exists() and not force_sequence:
        with PRINT_LOCK:
            print(f"[skip gpu={gpu_id}] {spec['sequence_id']}", flush=True)
        return {"spec": spec, "status": "skipped"}

    sequence_dir.mkdir(parents=True, exist_ok=True)
    relative_output = sequence_dir.relative_to(REPO_ROOT)
    command = [
        str(RUNNER),
        str(WORKER),
        "--output-dir",
        str(relative_output),
        "--scene-seed",
        str(spec["scene_seed"]),
        "--family",
        spec["family"],
        "--severity-px",
        str(spec["severity_px"]),
        "--frames",
        str(args.frames),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--samples",
        str(args.samples),
        "--fps",
        str(args.fps),
        "--scene-version",
        str(args.scene_version),
        "--denoiser",
        args.denoiser,
        "--noise-threshold",
        str(args.noise_threshold),
    ]
    environment = os.environ.copy()
    environment["GPU_ID"] = gpu_id
    with PRINT_LOCK:
        print(f"[start gpu={gpu_id}] {spec['sequence_id']}", flush=True)
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    (sequence_dir / "render.log").write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0:
        return {
            "spec": spec,
            "status": "failed",
            "error": f"worker exited {completed.returncode}",
        }
    try:
        encode_video(sequence_dir, args.fps)
    except subprocess.CalledProcessError as error:
        return {"spec": spec, "status": "failed", "error": f"ffmpeg failed: {error}"}
    with PRINT_LOCK:
        print(f"[done  gpu={gpu_id}] {spec['sequence_id']}", flush=True)
    return {"spec": spec, "status": "rendered"}


def render_gpu_queue(gpu_id: str, specs: list[dict], args: argparse.Namespace, output_root: Path) -> list[dict]:
    return [render_one(spec, args, output_root, gpu_id) for spec in specs]


def write_manifests(specs: list[dict], args: argparse.Namespace, output_root: Path) -> None:
    rows = []
    split_ids = {
        "development": [],
        "validation": [],
        "family_holdout": [],
        "locked_holdout": [],
    }
    for spec in sorted(specs, key=lambda item: item["sequence_id"]):
        sequence_dir = output_root / "sequences" / spec["sequence_id"]
        metadata = json.loads((sequence_dir / "metadata.json").read_text(encoding="utf-8"))
        scene_split = split_for_scene(spec["scene_index"], args.scene_count)
        family_role = (
            "heldout"
            if args.heldout_family and spec["family"] == args.heldout_family
            else "development"
        )
        split = scene_split
        if family_role == "heldout" and scene_split != "locked_holdout":
            split = "family_holdout"
        row = {
            "sequence_id": spec["sequence_id"],
            "scene_id": spec["scene_id"],
            "split": split,
            "scene_split": scene_split,
            "family_role": family_role,
            "family": spec["family"],
            "is_deformation": metadata["is_deformation"],
            "target_severity_px": spec["severity_px"],
            "achieved_projected_p90_px": metadata["achieved_projected_p90_px"],
            "expected_rank": spec["severity_px"] if metadata["is_deformation"] else 0.0,
            "frames": args.frames,
            "fps": args.fps,
            "resolution": [args.width, args.height],
            "samples_per_pixel": args.samples,
            "available_frame_strides": [
                stride for stride in (1, 2, 4, 8) if stride < args.frames
            ],
            "video": str((sequence_dir / "video.mp4").relative_to(output_root)),
            "metadata": str((sequence_dir / "metadata.json").relative_to(output_root)),
            "geometry_gt": str((sequence_dir / "geometry_gt.npz").relative_to(output_root)),
            "hdf5": str((sequence_dir / "hdf5").relative_to(output_root)),
        }
        rows.append(row)
        split_ids[split].append(spec["sequence_id"])

    with (output_root / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for row in rows:
            manifest.write(json.dumps(row, sort_keys=True) + "\n")

    splits_dir = output_root / "splits"
    splits_dir.mkdir(exist_ok=True)
    for split, sequence_ids in split_ids.items():
        (splits_dir / f"{split}.txt").write_text(
            "".join(f"{sequence_id}\n" for sequence_id in sequence_ids),
            encoding="utf-8",
        )

    config = {
        "schema_version": 1,
        "scene_count": args.scene_count,
        "seed_start": args.seed_start,
        "families": parse_csv(args.families),
        "heldout_family": args.heldout_family or None,
        "severities_px": [float(value) for value in parse_csv(args.severities)],
        "frames": args.frames,
        "fps": args.fps,
        "resolution": [args.width, args.height],
        "samples_per_pixel": args.samples,
        "sequence_count": len(rows),
        "split_counts": {split: len(ids) for split, ids in split_ids.items()},
    }
    (output_root / "dataset_config.json").write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    output_root = (REPO_ROOT / args.output_root).resolve() if not args.output_root.is_absolute() else args.output_root.resolve()
    try:
        output_root.relative_to(REPO_ROOT)
    except ValueError as error:
        raise ValueError("--output-root must be inside the repository") from error
    output_root.mkdir(parents=True, exist_ok=True)

    gpu_ids = parse_csv(args.gpus)
    if not gpu_ids:
        raise ValueError("--gpus cannot be empty")
    specs = build_specs(args)
    print(f"Rendering {len(specs)} sequences across GPUs {gpu_ids}", flush=True)

    failures = []
    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as executor:
        futures = [
            executor.submit(
                render_gpu_queue,
                gpu_id,
                specs[gpu_index::len(gpu_ids)],
                args,
                output_root,
            )
            for gpu_index, gpu_id in enumerate(gpu_ids)
        ]
        for future in as_completed(futures):
            for result in future.result():
                if result["status"] == "failed":
                    failures.append(result)
                    print(
                        f"[failed] {result['spec']['sequence_id']}: {result['error']}",
                        file=sys.stderr,
                        flush=True,
                    )

    if failures:
        (output_root / "failures.json").write_text(
            json.dumps(failures, indent=2) + "\n",
            encoding="utf-8",
        )
        raise SystemExit(f"{len(failures)} sequence(s) failed")

    write_manifests(specs, args, output_root)
    print(f"Dataset ready: {output_root}", flush=True)


if __name__ == "__main__":
    main()
