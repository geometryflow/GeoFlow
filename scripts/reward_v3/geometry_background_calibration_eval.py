#!/usr/bin/env python
"""Robust background calibration on cached MonST3R geometry (oracle masks).

Per REWARD_V3_DYNAMIC_BACKBONE_HANDOFF.md: test whether one robust
per-pair correction of the target camera (static-correspondence PnP)
and/or one multiplicative target-depth scale removes the residual
clean-to-rigid background shift, without weakening the static ladder.

Variants per frozen pair: raw, depth_scale, static_pnp,
static_pnp_depth_scale. Calibration uses ONLY static UFM correspondences
(rendered oracle masks exclude the moving/deforming target at both
endpoints). The final GeCo validity and aggregation rules are unchanged:
calibration modifies the geometry supplied to the existing structure
calculation, never its scoring formula.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


REPO = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
GECO = REPO / "third_party/GeCo"
for path in (
    GECO,
    GECO / "external/UFM",
    GECO / "external/UFM/UniCeption",
    SCRIPT_DIR,
):
    sys.path.insert(0, str(path))

from bp_eval_lib import ResultWriter  # noqa: E402
from geco_mixed_routing_eval import static_route_validity  # noqa: E402
from geco_static_eval import (  # noqa: E402
    DATASET,
    FRAME_INDICES,
    PAIR_POSITIONS,
    center_signed_error,
    load_rgb_paths,
    map_statistics,
    median_statistics,
)
from geometry_backbone_bake import (  # noqa: E402
    OUTPUT as GEOMETRY_ROOT,
    manifest_rows,
)
from geometry_backbone_eval import CachedGeometryMixin  # noqa: E402
from motion_mask_benchmark import target_mask  # noqa: E402
from static_scene import pixel_grid, sample_map  # noqa: E402


OUTPUT = Path(os.environ.get(
    "BP_CAL_ROOT", REPO / "artifacts/reward_v3/geometry_background_calibration"
))
CAL_BACKBONES = ("monst3r_global_100", "monst3r_global_300")
VARIANTS = ("raw", "depth_scale", "static_pnp", "static_pnp_depth_scale")
SCALE_CLAMP = (0.5, 2.0)
SCALE_MIN_SUPPORT = 50
CAL_GRID_STRIDE = 4
PNP_MAX_POINTS = 5000
PNP_REPROJECTION_PX = 2.0
PNP_ITERATIONS = 1000
PNP_CONFIDENCE = 0.999
PNP_MIN_INLIERS = 100
PNP_MIN_INLIER_FRACTION = 0.20


# --------------------------------------------------------------- pure helpers
def subsample_indices(count: int, maximum: int) -> np.ndarray:
    """Deterministic, evenly spaced (spatially spread in row-major order)."""
    if count <= maximum:
        return np.arange(count)
    return np.unique(np.linspace(0, count - 1, maximum).round().astype(np.int64))


def fit_depth_scale(
    z_projected: np.ndarray,
    depth_sampled: np.ndarray,
) -> tuple[float, dict]:
    """One robust multiplicative target-depth scale (clamped log-median).

    scale rescales the TARGET depth so it matches the source projection:
    log(scale) = median(log(Z_projected) - log(D_target_sampled)).
    """
    ok = (
        np.isfinite(z_projected)
        & np.isfinite(depth_sampled)
        & (z_projected > 0)
        & (depth_sampled > 0)
    )
    diagnostics = {"support": int(ok.sum()), "fitted": False, "scale": 1.0}
    if ok.sum() < SCALE_MIN_SUPPORT:
        return 1.0, diagnostics
    raw = float(np.exp(np.median(np.log(z_projected[ok]) - np.log(depth_sampled[ok]))))
    scale = float(np.clip(raw, *SCALE_CLAMP))
    diagnostics.update({"fitted": True, "raw_scale": raw, "scale": scale})
    return scale, diagnostics


def solve_static_pnp(
    points_source_camera: np.ndarray,
    pixels_target: np.ndarray,
    intrinsic_target: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """EPnP + RANSAC source-camera -> target-camera transform.

    Returns (R_rel, t_rel, diagnostics); (None, None, diagnostics) when the
    inlier checks fail — callers must fall back to the original pose.
    """
    count = len(points_source_camera)
    diagnostics = {
        "success": False,
        "points": int(count),
        "inlier_count": 0,
        "inlier_fraction": 0.0,
    }
    if count < max(PNP_MIN_INLIERS, 6):
        return None, None, diagnostics
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        objectPoints=points_source_camera.astype(np.float64).reshape(-1, 1, 3),
        imagePoints=pixels_target.astype(np.float64).reshape(-1, 1, 2),
        cameraMatrix=intrinsic_target.astype(np.float64),
        distCoeffs=None,
        flags=cv2.SOLVEPNP_EPNP,
        reprojectionError=PNP_REPROJECTION_PX,
        iterationsCount=PNP_ITERATIONS,
        confidence=PNP_CONFIDENCE,
    )
    if not ok or inliers is None:
        return None, None, diagnostics
    inliers = inliers.ravel()
    diagnostics["inlier_count"] = int(len(inliers))
    diagnostics["inlier_fraction"] = float(len(inliers) / count)
    if (
        len(inliers) < PNP_MIN_INLIERS
        or diagnostics["inlier_fraction"] < PNP_MIN_INLIER_FRACTION
    ):
        return None, None, diagnostics
    rvec, tvec = cv2.solvePnPRefineLM(
        objectPoints=points_source_camera[inliers].astype(np.float64).reshape(-1, 1, 3),
        imagePoints=pixels_target[inliers].astype(np.float64).reshape(-1, 1, 2),
        cameraMatrix=intrinsic_target.astype(np.float64),
        distCoeffs=None,
        rvec=rvec,
        tvec=tvec,
    )
    rotation, _ = cv2.Rodrigues(rvec)
    diagnostics["success"] = True
    return rotation, tvec.ravel(), diagnostics


def apply_relative_pose(
    extrinsic_source: np.ndarray,
    rotation_relative: np.ndarray,
    translation_relative: np.ndarray,
) -> np.ndarray:
    """Update world->target-camera pose from world->source-camera and PnP."""
    rotation_source = extrinsic_source[:3, :3]
    translation_source = extrinsic_source[:3, 3]
    updated = np.empty((3, 4), dtype=np.float64)
    updated[:3, :3] = rotation_relative @ rotation_source
    updated[:3, 3] = rotation_relative @ translation_source + translation_relative
    return updated


# --------------------------------------------------------------------- scorer
class CalibratedBackgroundScorer(CachedGeometryMixin):
    """UFM + cached geometry + per-pair background calibration variants."""

    def __init__(self, geometry_dir: Path, device: str) -> None:
        self._init_cached(geometry_dir, device)

    @torch.inference_mode()
    def _pair_geometry_variants(
        self,
        geometry: dict[str, torch.Tensor],
        source: int,
        target: int,
        flow: torch.Tensor,
        covisibility: torch.Tensor,
        source_dynamic: torch.Tensor,
        target_dynamic: torch.Tensor,
    ) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict]:
        """Fit the calibrations; return variant -> (target_depth, target_E)."""
        from utils import create_confidence_mask_torch

        depth = geometry["depth_map"]
        intrinsics = geometry["intrinsic"]
        extrinsics = geometry["extrinsic"]
        height, width = depth.shape[1:3]
        device = depth.device

        confidence_valid = create_confidence_mask_torch(
            geometry["vggt_conf"][source, ..., 0],
            percentile_val=20.0,
            min_threshold=0.2,
        )
        covisible = torch.isfinite(covisibility) & (covisibility > 0.5)
        target_pixels = pixel_grid(height, width, device) + flow
        finite_flow = torch.isfinite(flow).all(dim=-1)
        in_bounds = (
            finite_flow
            & (target_pixels[..., 0] >= 0)
            & (target_pixels[..., 0] <= width - 1)
            & (target_pixels[..., 1] >= 0)
            & (target_pixels[..., 1] <= height - 1)
        )
        target_dynamic_at_match = sample_map(
            target_dynamic.float(),
            torch.where(finite_flow[..., None], target_pixels, torch.zeros_like(target_pixels)),
            mode="nearest",
        ) >= 0.5
        source_depth = depth[source, ..., 0]
        support = (
            covisible
            & confidence_valid
            & in_bounds
            & ~source_dynamic
            & ~target_dynamic_at_match
            & torch.isfinite(source_depth)
            & (source_depth > 0)
        )
        grid = torch.zeros_like(support)
        grid[::CAL_GRID_STRIDE, ::CAL_GRID_STRIDE] = True
        support = support & grid

        ys, xs = torch.nonzero(support, as_tuple=True)
        source_k = intrinsics[source].double().cpu().numpy()
        target_k = intrinsics[target].double().cpu().numpy()
        source_e = extrinsics[source].double().cpu().numpy()
        target_e_raw = extrinsics[target].double().cpu().numpy()
        pix = np.stack(
            [
                xs.cpu().numpy().astype(np.float64),
                ys.cpu().numpy().astype(np.float64),
                np.ones(len(xs)),
            ],
            axis=0,
        )
        z_source = source_depth[ys, xs].double().cpu().numpy()
        points_source = (np.linalg.inv(source_k) @ pix) * z_source
        pixels_target_np = target_pixels[ys, xs].double().cpu().numpy()

        started = time.perf_counter()
        keep = subsample_indices(len(z_source), PNP_MAX_POINTS)
        rotation_rel, translation_rel, pnp = solve_static_pnp(
            points_source.T[keep],
            pixels_target_np[keep],
            target_k,
        )
        target_e_pnp = (
            apply_relative_pose(source_e, rotation_rel, translation_rel)
            if pnp["success"]
            else target_e_raw
        )

        def scale_under_pose(target_e: np.ndarray) -> tuple[float, dict]:
            relative_r = target_e[:3, :3] @ source_e[:3, :3].T
            relative_t = target_e[:3, 3] - relative_r @ source_e[:3, 3]
            projected = relative_r @ points_source + relative_t[:, None]
            z_projected = projected[2]
            with np.errstate(invalid="ignore", divide="ignore"):
                u = target_k[0, 0] * (projected[0] / z_projected) + target_k[0, 2]
                v = target_k[1, 1] * (projected[1] / z_projected) + target_k[1, 2]
            positions = torch.from_numpy(np.stack([u, v], axis=-1)).float().to(device)
            sampled = sample_map(depth[target, ..., 0], positions[None])[0]
            static_at_projection = sample_map(
                target_dynamic.float(),
                positions[None],
                mode="nearest",
            )[0] < 0.5
            inside = (
                (z_projected > 0)
                & np.isfinite(u)
                & np.isfinite(v)
                & (u >= 0)
                & (u <= width - 1)
                & (v >= 0)
                & (v <= height - 1)
                & static_at_projection.cpu().numpy()
            )
            return fit_depth_scale(
                np.where(inside, z_projected, np.nan),
                np.where(inside, sampled.double().cpu().numpy(), np.nan),
            )

        scale_raw, scale_raw_diag = scale_under_pose(target_e_raw)
        scale_pnp, scale_pnp_diag = scale_under_pose(target_e_pnp)
        calibration_seconds = time.perf_counter() - started

        def tensors(target_e: np.ndarray, scale: float):
            return (
                depth[target] * scale,
                torch.from_numpy(target_e).to(device=device, dtype=extrinsics.dtype),
            )

        variants = {
            "raw": tensors(target_e_raw, 1.0),
            "depth_scale": tensors(target_e_raw, scale_raw),
            "static_pnp": tensors(target_e_pnp, 1.0),
            "static_pnp_depth_scale": tensors(target_e_pnp, scale_pnp),
        }
        diagnostics = {
            "calibration_support": int(len(z_source)),
            "pnp": pnp,
            "scale_raw_pose": scale_raw_diag,
            "scale_pnp_pose": scale_pnp_diag,
            "calibration_seconds": calibration_seconds,
        }
        return variants, diagnostics

    @torch.inference_mode()
    def _score_pair_variants(
        self,
        source_image: np.ndarray,
        target_image: np.ndarray,
        geometry: dict[str, torch.Tensor],
        source: int,
        target: int,
        source_dynamic: torch.Tensor,
        target_dynamic: torch.Tensor,
        routed: bool,
        score_masks: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[dict[str, dict], dict]:
        from utils import (
            compute_normalized_depth_error_unidirectional,
            create_confidence_mask_torch,
            predict_correspondences,
            rigid_flow_from_camera_motion,
        )

        depth = geometry["depth_map"]
        intrinsics = geometry["intrinsic"]
        extrinsics = geometry["extrinsic"]
        flow, covisibility = predict_correspondences(
            self.ufm,
            source_image,
            target_image,
            "255",
        )
        variant_geometry, diagnostics = self._pair_geometry_variants(
            geometry,
            source,
            target,
            flow,
            covisibility,
            source_dynamic,
            target_dynamic,
        )
        confidence_valid = create_confidence_mask_torch(
            geometry["vggt_conf"][source, ..., 0],
            percentile_val=20.0,
            min_threshold=0.2,
        )
        covisible = torch.isfinite(covisibility) & (covisibility > 0.5)

        results = {}
        for variant, (target_depth, target_extrinsic) in variant_geometry.items():
            pair_extrinsics = torch.stack(
                [extrinsics[source], target_extrinsic]
            )
            _, reprojection_valid = rigid_flow_from_camera_motion(
                depth[source],
                intrinsics[[source, target]],
                pair_extrinsics,
            )
            (
                depth_error,
                depth_valid,
                _,
                signed_depth_residual,
                positive_depth_residual,
            ) = compute_normalized_depth_error_unidirectional(
                depth[source],
                intrinsics[source],
                extrinsics[source],
                target_depth,
                intrinsics[target],
                target_extrinsic,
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
            base_valid = depth_no_occlusion | wrong_occlusion
            if routed:
                # score_masks lets callers score a DIFFERENT region than the
                # calibration excludes (e.g. inverted instance masks =
                # object-region scoring with background-fitted calibration)
                exclude_src, exclude_tgt = (
                    score_masks if score_masks is not None
                    else (source_dynamic, target_dynamic)
                )
                valid, routing = static_route_validity(
                    base_valid,
                    flow,
                    exclude_src,
                    exclude_tgt,
                )
            else:
                valid = base_valid
                routing = {
                    "retained_valid_fraction": 1.0,
                    "excluded_valid_fraction": 0.0,
                }
            centered = center_signed_error(
                signed_depth_residual,
                valid & torch.isfinite(signed_depth_residual),
            )
            results[variant] = {
                "structure": map_statistics(depth_error, valid),
                "structure_centered": map_statistics(centered, valid),
                "routing": routing,
            }
        return results, diagnostics

    def score(
        self,
        paths: list[str],
        dynamic_masks: list[torch.Tensor],
        routed: bool,
        score_masks: list[torch.Tensor] | None = None,
    ) -> dict:
        from utils import load_image_ufm

        images = [load_image_ufm(path) for path in paths]
        geometry = self._infer_geometry(paths)
        per_variant: dict[str, list[dict]] = {variant: [] for variant in VARIANTS}
        calibration = []
        for source, target in PAIR_POSITIONS:
            pair_results, diagnostics = self._score_pair_variants(
                images[source],
                images[target],
                geometry,
                source,
                target,
                dynamic_masks[source],
                dynamic_masks[target],
                routed,
                None if score_masks is None
                else (score_masks[source], score_masks[target]),
            )
            for variant in VARIANTS:
                per_variant[variant].append(pair_results[variant])
            calibration.append(diagnostics)
        variants = {}
        for variant, pairs in per_variant.items():
            variants[variant] = {
                "structure": median_statistics(
                    [pair["structure"] for pair in pairs]
                ),
                "structure_centered": median_statistics(
                    [pair["structure_centered"] for pair in pairs]
                ),
                "pairs": pairs,
            }
        return {"variants": variants, "calibration": calibration}


def evaluation_config(backbone: str, protocol: str) -> dict:
    return {
        "schema_version": 1,
        "candidate": f"{backbone}_background_calibration",
        "handoff": "REWARD_V3_DYNAMIC_BACKBONE_HANDOFF.md",
        "split": "development",
        "dataset": str(DATASET.relative_to(REPO)),
        "protocol": protocol,
        "geometry_backbone": backbone,
        "geometry_cache": str(
            (GEOMETRY_ROOT / backbone / protocol).relative_to(REPO)
        ),
        "variants": list(VARIANTS),
        "masks": "rendered oracle target-instance masks at both endpoints",
        "calibration": {
            "support": (
                "static source AND static UFM endpoint AND covisible AND "
                "confidence-valid AND finite in-bounds"
            ),
            "grid_stride": CAL_GRID_STRIDE,
            "depth_scale": {
                "estimator": "median(log(Z_projected) - log(D_target_sampled))",
                "clamp": list(SCALE_CLAMP),
                "min_support": SCALE_MIN_SUPPORT,
            },
            "pnp": {
                "solver": "SOLVEPNP_EPNP + RANSAC + solvePnPRefineLM",
                "max_points": PNP_MAX_POINTS,
                "reprojection_px": PNP_REPROJECTION_PX,
                "iterations": PNP_ITERATIONS,
                "confidence": PNP_CONFIDENCE,
                "min_inliers": PNP_MIN_INLIERS,
                "min_inlier_fraction": PNP_MIN_INLIER_FRACTION,
                "failure_fallback": "original MonST3R pose, recorded",
            },
        },
        "scoring": "unchanged GeCo structure validity/aggregation per variant",
        "rendered_frame_indices": list(FRAME_INDICES),
        "pair_positions": [list(pair) for pair in PAIR_POSITIONS],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=CAL_BACKBONES, required=True)
    parser.add_argument(
        "--protocol",
        choices=("mixed", "static_probe"),
        required=True,
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard", type=int, default=int(os.environ.get("SHARD", 0)))
    parser.add_argument(
        "--num-shards",
        type=int,
        default=int(os.environ.get("NSHARD", 1)),
    )
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit("--shard must be in [0, --num-shards)")

    rows = manifest_rows(args.protocol)[args.shard :: args.num_shards]
    writer = ResultWriter(
        OUTPUT / args.backbone / args.protocol,
        f"{args.backbone}_{args.protocol}_calibration_development",
        evaluation_config(args.backbone, args.protocol),
        shard=args.shard,
    )
    scorer = CalibratedBackgroundScorer(
        GEOMETRY_ROOT / args.backbone / args.protocol,
        args.device,
    )
    try:
        for index, row in enumerate(rows, start=1):
            if row["sequence_id"] in writer.done:
                continue
            scorer.sequence_id = row["sequence_id"]
            masks = [
                torch.from_numpy(target_mask(DATASET, row, frame)).to(
                    device=scorer.device,
                    dtype=torch.bool,
                )
                for frame in FRAME_INDICES
            ]
            started = time.perf_counter()
            result = scorer.score(
                load_rgb_paths(row),
                masks,
                routed=args.protocol == "mixed",
            )
            torch.cuda.synchronize()
            writer.write(
                {
                    "sequence_id": row["sequence_id"],
                    "scene_id": row["scene_id"],
                    "family": row["family"],
                    "is_deformation": bool(row["is_deformation"]),
                    "severity_px": float(
                        row.get("achieved_projected_p90_px") or 0
                    ),
                    **result,
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
            raw = result["variants"]["raw"]["structure"]["mean"]
            combined = result["variants"]["static_pnp_depth_scale"]["structure"]["mean"]
            print(
                f"[{args.backbone} {args.protocol} {index}/{len(rows)}] "
                f"{row['sequence_id']} raw={raw:.7f} pnp+scale={combined:.7f}",
                flush=True,
            )
    finally:
        writer.close()


if __name__ == "__main__":
    main()
