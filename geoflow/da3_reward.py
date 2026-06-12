"""Unified geometric reward using Depth Anything 3.

DA3 provides depth, camera poses, intrinsics, and confidence from a single
model. This module computes regime-appropriate geometric consistency metrics
from those outputs:

- Camera regimes (CAMERA_AROUND, SCENE_PAN, etc.): reprojection error
- OBJECT_TURN: depth temporal consistency
- ARTICULATED: depth stability + smoothness
- MULTI_OBJECT: depth layout consistency

All metrics return scores in [0, 1], higher = better.
"""

from __future__ import annotations

import logging
logging.getLogger("depth_anything_3").setLevel(logging.WARNING)

import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class DA3Result:
    """Result of DA3-based geometric scoring."""
    video_path: str
    score: float
    regime: str
    reward_group: str
    details: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Frame sampling  (reuse from multi_view_consistency.py style)
# ---------------------------------------------------------------------------

def sample_frames_for_da3(
    video_path: str,
    num_frames: int = 12,
    max_resolution: int = 504,
) -> Optional[list[str]]:
    """Extract evenly-spaced frames from a video, save to temp files.

    DA3's API expects a list of image file paths.

    Returns:
        List of temp image file paths, or None if video can't be read.
    """
    import tempfile
    import os

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.warning(f"Cannot open video: {video_path}")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 2:
        cap.release()
        return None

    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    indices = np.unique(indices)

    temp_dir = tempfile.mkdtemp(prefix="da3_frames_")
    paths = []

    for idx_i, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        # Resize preserving aspect ratio
        h, w = frame.shape[:2]
        scale = max_resolution / max(h, w)
        if scale < 1.0:
            new_h, new_w = int(h * scale), int(w * scale)
            # DA3 uses ViT patches of 14
            new_h = (new_h // 14) * 14
            new_w = (new_w // 14) * 14
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        path = os.path.join(temp_dir, f"frame_{idx_i:04d}.png")
        cv2.imwrite(path, frame)
        paths.append(path)

    cap.release()

    if len(paths) < 2:
        return None

    return paths


def _cleanup_temp_frames(frame_paths: list[str]) -> None:
    """Remove temp frame files and directory."""
    import os
    import shutil

    if frame_paths:
        temp_dir = os.path.dirname(frame_paths[0])
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# DA3 Client wrapper
# ---------------------------------------------------------------------------

class DA3Client:
    """Thin wrapper around DepthAnything3 model."""

    def __init__(
        self,
        model_name: str = "da3-large",
        device: str = "cuda",
    ):
        from depth_anything_3.api import DepthAnything3
        import torch

        self.model = DepthAnything3(model_name=model_name)
        self.model = self.model.to(device)
        self.device = device
        logger.info(f"DA3 model '{model_name}' loaded on {device}")

    def predict(
        self,
        frame_paths: list[str],
        process_res: int = 504,
    ) -> dict:
        """Run DA3 inference on a list of frame images.

        Returns dict with keys:
            depth: (N, H, W) float32
            conf: (N, H, W) float32
            extrinsics: (N, 3, 4) float32 — world-to-cam
            intrinsics: (N, 3, 3) float32
        """
        prediction = self.model.inference(
            image=frame_paths,
            process_res=process_res,
        )

        result = {
            "depth": prediction.depth,       # (N, H, W)
            "conf": prediction.conf,         # (N, H, W)
        }

        if hasattr(prediction, "extrinsics") and prediction.extrinsics is not None:
            result["extrinsics"] = prediction.extrinsics  # (N, 3, 4)
        if hasattr(prediction, "intrinsics") and prediction.intrinsics is not None:
            result["intrinsics"] = prediction.intrinsics  # (N, 3, 3)

        return result


# ---------------------------------------------------------------------------
# Metric: Reprojection error (for camera-motion regimes)
# ---------------------------------------------------------------------------

def compute_reprojection_error_da3(
    depth: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    conf: np.ndarray,
    conf_threshold: float = 0.3,
    max_pairs: int = 20,
    subsample: int = 8,
) -> tuple[float, int]:
    """Compute reprojection error from DA3 depth + poses.

    For each view pair (i, j):
    1. Unproject depth map i to 3D using intrinsics_i
    2. Transform to world using inv(extrinsics_i)
    3. Project into view j using extrinsics_j and intrinsics_j
    4. Compare projected 2D coords with actual pixel coords
    5. Weight by confidence

    Args:
        depth: (N, H, W) depth maps
        extrinsics: (N, 3, 4) world-to-camera matrices
        intrinsics: (N, 3, 3) camera intrinsics
        conf: (N, H, W) confidence maps
        conf_threshold: minimum confidence for valid points
        max_pairs: maximum view pairs to evaluate
        subsample: pixel subsampling factor for speed

    Returns:
        (mean_error, num_valid_pairs)
    """
    n_views, h, w = depth.shape

    if n_views < 2:
        return 0.0, 0

    # Build pixel coordinate grid (subsampled)
    ys, xs = np.mgrid[0:h:subsample, 0:w:subsample]
    h_sub, w_sub = ys.shape

    # Subsample depth and conf
    depth_sub = depth[:, ::subsample, ::subsample]   # (N, h', w')
    conf_sub = conf[:, ::subsample, ::subsample]     # (N, h', w')

    # Generate view pairs with varying baselines
    all_pairs = []
    for stride in [1, 2, 4, 8]:
        for i in range(0, n_views - stride, max(1, stride)):
            j = i + stride
            if j < n_views:
                all_pairs.append((i, j))
    all_pairs = list(set(all_pairs))
    if len(all_pairs) > max_pairs:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(all_pairs), max_pairs, replace=False)
        all_pairs = [all_pairs[k] for k in sorted(idx)]

    errors = []
    weights = []

    for i, j in all_pairs:
        # Unproject view i to 3D
        K_i = intrinsics[i]  # (3, 3)
        fx_i, fy_i = K_i[0, 0], K_i[1, 1]
        cx_i, cy_i = K_i[0, 2], K_i[1, 2]

        z_i = depth_sub[i]  # (h', w')
        x_3d = (xs - cx_i) * z_i / fx_i
        y_3d = (ys - cy_i) * z_i / fy_i
        pts_3d_cam_i = np.stack([x_3d, y_3d, z_i], axis=-1)  # (h', w', 3)

        # Camera i to world: world = inv(ext_i) @ cam_i
        # extrinsics is (3, 4) world-to-cam, so we need to invert
        R_i = extrinsics[i, :3, :3]
        t_i = extrinsics[i, :3, 3]
        # cam_to_world: R_i.T @ (pt - t_i) = R_i.T @ pt - R_i.T @ t_i
        pts_flat = pts_3d_cam_i.reshape(-1, 3)
        pts_world = (R_i.T @ (pts_flat - t_i).T).T  # (M, 3)

        # World to camera j
        R_j = extrinsics[j, :3, :3]
        t_j = extrinsics[j, :3, 3]
        pts_cam_j = (R_j @ pts_world.T).T + t_j  # (M, 3)

        # Project to 2D using intrinsics j
        K_j = intrinsics[j]
        fx_j, fy_j = K_j[0, 0], K_j[1, 1]
        cx_j, cy_j = K_j[0, 2], K_j[1, 2]

        z_j = pts_cam_j[:, 2]
        valid_z = z_j > 1e-6

        proj_x = fx_j * pts_cam_j[:, 0] / np.clip(z_j, 1e-6, None) + cx_j
        proj_y = fy_j * pts_cam_j[:, 1] / np.clip(z_j, 1e-6, None) + cy_j

        # Ground truth pixel positions
        gt_x = xs.flatten().astype(np.float32)
        gt_y = ys.flatten().astype(np.float32)

        # Reprojection error (pixels)
        err = np.sqrt((proj_x - gt_x)**2 + (proj_y - gt_y)**2)

        # Confidence mask
        c_i = conf_sub[i].flatten()
        c_j = conf_sub[j].flatten()
        valid = valid_z & (c_i > conf_threshold) & (c_j > conf_threshold) & (z_i.flatten() > 1e-6)

        if valid.sum() < 10:
            continue

        # Confidence-weighted error
        joint_conf = c_i[valid] * c_j[valid]
        weighted_err = float(np.average(err[valid], weights=joint_conf))
        errors.append(weighted_err)
        weights.append(float(joint_conf.sum()))

    if not errors:
        return 0.0, 0

    mean_error = float(np.average(errors, weights=weights))
    return mean_error, len(errors)


# ---------------------------------------------------------------------------
# Metric: Depth temporal consistency (for OBJECT_TURN, MULTI_OBJECT)
# ---------------------------------------------------------------------------

def compute_depth_consistency(
    depth: np.ndarray,
    conf: np.ndarray,
    conf_threshold: float = 0.3,
) -> float:
    """Measure temporal consistency of depth maps.

    Computes rank-order correlation of depth between consecutive frames.
    A good video should have gradually evolving depth, not random jumps.

    Returns:
        Score in [0, 1] — higher means more consistent.
    """
    n_frames = depth.shape[0]
    if n_frames < 2:
        return 0.5

    correlations = []
    for i in range(n_frames - 1):
        d_i = depth[i].flatten()
        d_j = depth[i + 1].flatten()
        c_i = conf[i].flatten()
        c_j = conf[i + 1].flatten()

        # Mask low-confidence pixels
        valid = (c_i > conf_threshold) & (c_j > conf_threshold) & \
                (d_i > 1e-6) & (d_j > 1e-6)

        if valid.sum() < 100:
            continue

        # Pearson correlation of depth values
        di_valid = d_i[valid]
        dj_valid = d_j[valid]

        # Normalize
        di_norm = (di_valid - di_valid.mean()) / (di_valid.std() + 1e-8)
        dj_norm = (dj_valid - dj_valid.mean()) / (dj_valid.std() + 1e-8)

        corr = float(np.mean(di_norm * dj_norm))
        correlations.append(np.clip(corr, -1, 1))

    if not correlations:
        return 0.5

    # Mean correlation → score
    # Perfect correlation = 1.0, no correlation = 0.5
    mean_corr = float(np.mean(correlations))
    return float(np.clip((mean_corr + 1) / 2, 0, 1))


# ---------------------------------------------------------------------------
# Metric: Depth spatial smoothness
# ---------------------------------------------------------------------------

def compute_depth_smoothness(
    depth: np.ndarray,
    conf: np.ndarray,
    conf_threshold: float = 0.3,
) -> float:
    """Measure spatial smoothness of depth maps.

    Uses gradient magnitude — smooth depth = low gradient = good.

    Returns:
        Score in [0, 1].
    """
    smoothness_scores = []

    for i in range(depth.shape[0]):
        d = depth[i]
        c = conf[i]

        # Normalize depth to [0, 1] range
        d_min, d_max = d.min(), d.max()
        if d_max - d_min < 1e-6:
            smoothness_scores.append(1.0)
            continue
        d_norm = (d - d_min) / (d_max - d_min)

        # Gradient magnitude
        gx = np.abs(np.diff(d_norm, axis=1))
        gy = np.abs(np.diff(d_norm, axis=0))

        # Mean gradient (weighted by confidence)
        c_x = np.minimum(c[:, :-1], c[:, 1:])
        c_y = np.minimum(c[:-1, :], c[1:, :])

        valid_x = c_x > conf_threshold
        valid_y = c_y > conf_threshold

        mean_gx = float(np.mean(gx[valid_x])) if valid_x.sum() > 0 else 0
        mean_gy = float(np.mean(gy[valid_y])) if valid_y.sum() > 0 else 0

        mean_grad = (mean_gx + mean_gy) / 2
        # Convert to score: lower gradient = better
        score = float(np.exp(-mean_grad * 10))
        smoothness_scores.append(score)

    return float(np.mean(smoothness_scores)) if smoothness_scores else 0.5


# ---------------------------------------------------------------------------
# Metric: Mean confidence (regime-agnostic quality signal)
# ---------------------------------------------------------------------------

def compute_mean_confidence(conf: np.ndarray) -> float:
    """Mean DA3 confidence across all frames.

    DA3 assigns lower confidence to geometrically implausible regions
    (artifacts, flickering, inconsistent depth). Mean confidence serves
    as a lightweight, regime-agnostic quality signal.

    Returns:
        Score in [0, 1].
    """
    return float(np.clip(np.mean(conf), 0, 1))


# ---------------------------------------------------------------------------
# Scoring functions per reward group
# ---------------------------------------------------------------------------

def score_reprojection(prediction: dict, sigma: float = 5.0) -> float:
    """Reprojection-based score for camera-motion regimes.

    Same principle as Pi3X: project points across views, measure consistency.
    """
    if "extrinsics" not in prediction or "intrinsics" not in prediction:
        logger.warning("DA3 did not return poses — falling back to depth consistency")
        return score_depth_consistency(prediction)

    error, n_pairs = compute_reprojection_error_da3(
        depth=prediction["depth"],
        extrinsics=prediction["extrinsics"],
        intrinsics=prediction["intrinsics"],
        conf=prediction["conf"],
    )

    if n_pairs == 0:
        return 0.5

    # exp(-error / sigma)
    return float(np.clip(np.exp(-error / sigma), 0, 1))


def score_depth_consistency(prediction: dict) -> float:
    """Depth-based score for OBJECT_TURN / MULTI_OBJECT.

    Measures: 60% temporal consistency + 40% spatial smoothness.
    """
    temporal = compute_depth_consistency(
        prediction["depth"], prediction["conf"]
    )
    spatial = compute_depth_smoothness(
        prediction["depth"], prediction["conf"]
    )
    return float(np.clip(0.6 * temporal + 0.4 * spatial, 0, 1))


def score_depth_stability(prediction: dict) -> float:
    """Depth-based score for ARTICULATED regime.

    Focuses more on temporal stability (70%) — human motion should
    produce gradually evolving depth, not flickering.
    """
    temporal = compute_depth_consistency(
        prediction["depth"], prediction["conf"]
    )
    spatial = compute_depth_smoothness(
        prediction["depth"], prediction["conf"]
    )
    return float(np.clip(0.7 * temporal + 0.3 * spatial, 0, 1))


# ---------------------------------------------------------------------------
# Top-level API
# ---------------------------------------------------------------------------

# Mapping from regime to reward group
PI3X_REGIMES = {"CAMERA_AROUND", "SCENE_PAN", "FORWARD_MOTION", "STATIC_SCENE"}

_REWARD_GROUP = {
    "CAMERA_AROUND": "reprojection",
    "SCENE_PAN": "reprojection",
    "FORWARD_MOTION": "reprojection",
    "STATIC_SCENE": "reprojection",
    "OBJECT_TURN": "depth_consistency",
    "ARTICULATED": "depth_stability",
    "MULTI_OBJECT": "depth_consistency",
    "UNKNOWN": "depth_consistency",
}

_SCORE_FN = {
    "reprojection": score_reprojection,
    "depth_consistency": score_depth_consistency,
    "depth_stability": score_depth_stability,
}


class DA3Scorer:
    """Unified DA3-based geometric reward scorer."""

    def __init__(
        self,
        model_name: str = "da3-large",
        device: str = "cuda",
        num_frames: int = 12,
        max_resolution: int = 504,
        confidence_weight: float = 0.0,
    ):
        self.client = DA3Client(model_name=model_name, device=device)
        self.num_frames = num_frames
        self.max_resolution = max_resolution
        self.confidence_weight = confidence_weight

    def score_video(
        self,
        video_path: str,
        regime: str = "UNKNOWN",
    ) -> DA3Result:
        """Score a single video using DA3.

        Args:
            video_path: Path to the video file.
            regime: The classified regime of the prompt.

        Returns:
            DA3Result with score in [0, 1].
        """
        t0 = time.time()
        reward_group = _REWARD_GROUP.get(regime, "depth_consistency")

        # 1. Sample frames
        frame_paths = sample_frames_for_da3(
            video_path, self.num_frames, self.max_resolution
        )
        if frame_paths is None:
            return DA3Result(
                video_path=video_path,
                score=-1.0,
                regime=regime,
                reward_group=reward_group,
                details={"error": "Could not read video"},
            )

        try:
            # 2. DA3 inference
            prediction = self.client.predict(frame_paths)

            # 3. Compute regime-appropriate score
            score_fn = _SCORE_FN[reward_group]
            metric_score = score_fn(prediction)

            # 4. Optionally blend in mean confidence
            if self.confidence_weight > 0:
                conf_score = compute_mean_confidence(prediction["conf"])
                w = self.confidence_weight
                score = (1 - w) * metric_score + w * conf_score
            else:
                score = metric_score
                conf_score = None

            elapsed = time.time() - t0
            return DA3Result(
                video_path=video_path,
                score=score,
                regime=regime,
                reward_group=reward_group,
                details={
                    "elapsed_seconds": elapsed,
                    "num_frames": len(frame_paths),
                    "metric_score": metric_score,
                    "confidence_score": conf_score,
                },
            )

        except Exception as e:
            logger.error(f"DA3 scoring failed for {video_path}: {e}")
            return DA3Result(
                video_path=video_path,
                score=-1.0,
                regime=regime,
                reward_group=reward_group,
                details={"error": str(e)},
            )

        finally:
            _cleanup_temp_frames(frame_paths)

    def __call__(
        self,
        video_paths: list[str],
        regimes: Optional[list[str]] = None,
    ) -> list[DA3Result]:
        """Score a batch of videos.

        Args:
            video_paths: List of video file paths.
            regimes: Optional list of regimes (one per video).

        Returns:
            List of DA3Result objects.
        """
        if regimes is None:
            regimes = ["UNKNOWN"] * len(video_paths)

        results = []
        for path, regime in zip(video_paths, regimes):
            result = self.score_video(path, regime)
            results.append(result)

        return results
