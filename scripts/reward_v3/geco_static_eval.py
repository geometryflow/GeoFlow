#!/usr/bin/env python
"""Evaluate GeCo-derived static-scene inconsistency maps.

The published GeCo motion cue is the focal-length-normalized residual between
UFM correspondence flow and VGGT camera-induced rigid flow. This harness keeps
that cue unchanged and compares pairwise VGGT inference with one sparse
six-frame context over the existing three benchmark pairs.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


REPO = Path(__file__).resolve().parents[2]
GECO = REPO / "third_party/GeCo"
for path in (
    GECO,
    GECO / "external/UFM",
    GECO / "external/UFM/UniCeption",
    GECO / "external/vggt",
    Path(__file__).resolve().parent,
):
    sys.path.insert(0, str(path))

from bp_eval_lib import ResultWriter, load_manifest  # noqa: E402
from static_scene import is_static_manifest_row  # noqa: E402


DATASET = Path(os.environ.get(
    "BP_DATASET", REPO / "artifacts/reward_v3/blenderproc_dataset_v0"
))
OUTPUT = REPO / "artifacts/reward_v3/geco_static"
FRAME_INDICES = (0, 20, 39, 40, 60, 79)
PAIR_POSITIONS = ((0, 3), (1, 4), (2, 5))
SEVERITIES_PX = (1, 2, 4, 8, 16)
STAT_QUANTILES = (0.90, 0.95, 0.98, 0.99)


def selected_row(row: dict) -> bool:
    """Select the full static development ladder and matched controls."""
    if not is_static_manifest_row(row):
        return False
    if not row["is_deformation"]:
        return True
    severity = float(row["achieved_projected_p90_px"])
    return any(abs(severity - target) < 0.5 for target in SEVERITIES_PX)


def map_statistics(values: torch.Tensor, valid: torch.Tensor) -> dict[str, float]:
    """Summarize one dense error map without moving the full map to CPU."""
    samples = values[valid & torch.isfinite(values)].float()
    if samples.numel() == 0:
        return {
            "mean": float("nan"),
            **{f"q{round(q * 100)}": float("nan") for q in STAT_QUANTILES},
            "worst5_mean": float("nan"),
            "worst10_mean": float("nan"),
            "valid_fraction": 0.0,
        }

    quantiles = torch.quantile(
        samples,
        torch.tensor(STAT_QUANTILES, device=samples.device),
    )

    def worst_mean(fraction: float) -> float:
        count = max(1, round(samples.numel() * fraction))
        return float(torch.topk(samples, count, sorted=False).values.mean())

    return {
        "mean": float(samples.mean()),
        **{
            f"q{round(q * 100)}": float(value)
            for q, value in zip(STAT_QUANTILES, quantiles)
        },
        "worst5_mean": worst_mean(0.05),
        "worst10_mean": worst_mean(0.10),
        "valid_fraction": float(samples.numel() / values.numel()),
    }


def median_statistics(rows: list[dict[str, float]]) -> dict[str, float]:
    """Median-aggregate the fixed temporal pairs for each map statistic."""
    return {
        key: float(np.nanmedian([row[key] for row in rows]))
        for key in rows[0]
    }


def center_signed_error(
    signed_error: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Remove one robust pair-wide calibration bias before taking magnitude."""
    finite = valid & torch.isfinite(signed_error)
    if not finite.any():
        return torch.full_like(signed_error, float("nan"))
    return torch.abs(signed_error - torch.median(signed_error[finite]))


def config(split: str, geometry_context: str) -> dict:
    return {
        "schema_version": 1,
        "candidate": "geco_static",
        "split": split,
        "dataset": str(DATASET.relative_to(REPO)),
        "upstream": {
            "repository": "ShixuanGu/GeCo",
            "revision": "2bb2ea9eff85c15c8d8c38d36ae96da6a8e5d646",
            "vggt": "facebook/VGGT-1B",
            "ufm": "infinity1096/UFM-Base",
        },
        "geometry_context": geometry_context,
        "rendered_frame_indices": list(FRAME_INDICES),
        "pair_positions": [list(pair) for pair in PAIR_POSITIONS],
        "temporal_aggregation": "median",
        "covisibility_threshold": 0.5,
        "vggt_confidence_percentile": 20.0,
        "vggt_confidence_minimum": 0.2,
        "occlusion_relative_depth_threshold": 0.02,
        "motion_cue": "norm((ufm_flow - vggt_rigid_flow) / focal_length)",
        "map_statistics": [
            "mean",
            "q90",
            "q95",
            "q98",
            "q99",
            "worst5_mean",
            "worst10_mean",
        ],
        "severities_px": list(SEVERITIES_PX),
    }


def load_rgb_paths(row: dict) -> list[str]:
    sequence_dir = DATASET / Path(row["geometry_gt"]).parent
    paths = sorted(glob.glob(str(sequence_dir / "rgb/*.png")))
    if len(paths) <= max(FRAME_INDICES):
        raise ValueError(f"too few frames in {sequence_dir}: {len(paths)}")
    return [paths[index] for index in FRAME_INDICES]


class GeCoStaticScorer:
    """Thin adapter around the official GeCo VGGT/UFM functions."""

    def __init__(self, device: str = "cuda") -> None:
        from uniflowmatch.models.ufm import UniFlowMatchConfidence
        from vggt.models.vggt import VGGT

        self.device = torch.device(device)
        self.compute_dtype = (
            torch.bfloat16
            if self.device.type == "cuda"
            and torch.cuda.get_device_capability(self.device)[0] >= 8
            else torch.float32
        )
        self.vggt = VGGT.from_pretrained("facebook/VGGT-1B").to(self.device).eval()
        self.ufm = (
            UniFlowMatchConfidence.from_pretrained("infinity1096/UFM-Base")
            .float()
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def _infer_geometry(self, paths: list[str]) -> dict[str, torch.Tensor]:
        from utils import load_image_ufm, vggt_infer
        from vggt.utils.load_fn import load_and_preprocess_images

        height, width = load_image_ufm(paths[0]).shape[:2]
        images = load_and_preprocess_images(
            paths, "crop", patch_size=14
        ).to(self.device)[None]
        return vggt_infer(
            self.vggt,
            images,
            upsample_size=(height, width),
            point_prediction=False,
            compute_dtype=self.compute_dtype,
            device=self.device,
        )

    @torch.inference_mode()
    def _score_pair(
        self,
        source_image: np.ndarray,
        target_image: np.ndarray,
        geometry: dict[str, torch.Tensor],
        source: int,
        target: int,
    ) -> dict[str, dict[str, float]]:
        from utils import (
            compute_normalized_depth_error_unidirectional,
            create_confidence_mask_torch,
            normalize_flow_to_unitless,
            predict_correspondences,
            rigid_flow_from_camera_motion,
        )

        depth = geometry["depth_map"]
        intrinsics = geometry["intrinsic"]
        extrinsics = geometry["extrinsic"]
        confidence = geometry["vggt_conf"]

        flow, covisibility = predict_correspondences(
            self.ufm, source_image, target_image, "255"
        )
        rigid_flow, reprojection_valid = rigid_flow_from_camera_motion(
            depth[source],
            intrinsics[[source, target]],
            extrinsics[[source, target]],
        )
        confidence_valid = create_confidence_mask_torch(
            confidence[source, ..., 0],
            percentile_val=20.0,
            min_threshold=0.2,
        )
        covisible = torch.isfinite(covisibility) & (covisibility > 0.5)
        motion_valid = covisible & reprojection_valid & confidence_valid
        motion = torch.linalg.vector_norm(
            normalize_flow_to_unitless(
                flow - rigid_flow,
                intrinsics[source],
            ),
            dim=-1,
        )

        (
            depth_error,
            depth_valid,
            _,
            signed_depth_residual,
            positive_depth_residual,
        ) = (
            compute_normalized_depth_error_unidirectional(
                depth[source],
                intrinsics[source],
                extrinsics[source],
                depth[target],
                intrinsics[target],
                extrinsics[target],
            )
        )
        depth_no_occlusion = (
            covisible
            & reprojection_valid
            & confidence_valid
            & depth_valid
        )
        wrong_occlusion = (
            ~covisible
            & reprojection_valid
            & confidence_valid
            & depth_valid
            & ~(depth_valid & (positive_depth_residual > 0.02))
        )
        structure_valid = depth_no_occlusion | wrong_occlusion
        finite_structure = structure_valid & torch.isfinite(signed_depth_residual)
        centered_depth_error = center_signed_error(
            signed_depth_residual,
            finite_structure,
        )

        fused = torch.zeros_like(motion)
        fused[depth_no_occlusion] = (
            motion[depth_no_occlusion] + depth_error[depth_no_occlusion]
        ) / 2.0
        fused[wrong_occlusion] = depth_error[wrong_occlusion]
        motion_only = motion_valid & ~depth_no_occlusion
        fused[motion_only] = motion[motion_only]
        fused_valid = structure_valid | motion_only

        return {
            "motion": map_statistics(motion, motion_valid),
            "structure": map_statistics(depth_error, structure_valid),
            "structure_centered": map_statistics(
                centered_depth_error,
                finite_structure,
            ),
            "fused": map_statistics(fused, fused_valid),
        }

    def score(self, paths: list[str], geometry_context: str) -> dict:
        from utils import load_image_ufm

        images = [load_image_ufm(path) for path in paths]
        pair_rows = []
        if geometry_context == "six-frame":
            geometry = self._infer_geometry(paths)
            for source, target in PAIR_POSITIONS:
                pair_rows.append(
                    self._score_pair(
                        images[source],
                        images[target],
                        geometry,
                        source,
                        target,
                    )
                )
        elif geometry_context == "pairwise":
            for source, target in PAIR_POSITIONS:
                geometry = self._infer_geometry([paths[source], paths[target]])
                pair_rows.append(
                    self._score_pair(
                        images[source],
                        images[target],
                        geometry,
                        0,
                        1,
                    )
                )
        else:
            raise ValueError(f"unknown geometry context: {geometry_context}")

        return {
            cue: median_statistics([row[cue] for row in pair_rows])
            for cue in (
                "motion",
                "structure",
                "structure_centered",
                "fused",
            )
        } | {"pairs": pair_rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=("development", "validation"),
        default="development",
    )
    parser.add_argument(
        "--geometry-context",
        choices=("pairwise", "six-frame"),
        default="pairwise",
    )
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--shard", type=int, default=int(os.environ.get("SHARD", 0)))
    parser.add_argument(
        "--num-shards",
        type=int,
        default=int(os.environ.get("NSHARD", 1)),
    )
    args = parser.parse_args()
    if args.split == "validation" and not args.frozen:
        raise SystemExit("validation requires --frozen")
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit("--shard must be in [0, --num-shards)")

    manifest = load_manifest(str(DATASET), split=args.split)
    jobs = [
        row
        for row in sorted(manifest, key=lambda item: item["sequence_id"])
        if selected_row(row)
    ][args.shard :: args.num_shards]
    name = f"geco_{args.geometry_context}_{args.split}"
    writer = ResultWriter(
        OUTPUT,
        name,
        config(args.split, args.geometry_context),
        shard=args.shard,
    )
    scorer = GeCoStaticScorer()
    try:
        for row in jobs:
            if row["sequence_id"] in writer.done:
                continue
            started = time.perf_counter()
            scores = scorer.score(load_rgb_paths(row), args.geometry_context)
            result = {
                "sequence_id": row["sequence_id"],
                "family": row["family"],
                "scene_id": row["scene_id"],
                "is_deformation": bool(row["is_deformation"]),
                "severity_px": float(
                    row.get("achieved_projected_p90_px") or 0
                ),
                "scores": scores,
                "elapsed_seconds": time.perf_counter() - started,
            }
            writer.write(result)
            print(
                f"[{args.geometry_context} {args.split} "
                f"{args.shard}/{args.num_shards}] {row['sequence_id']} "
                f"motion={scores['motion']['mean']:.7f}",
                flush=True,
            )
    finally:
        writer.close()


if __name__ == "__main__":
    main()
