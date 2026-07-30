"""Unit tests for the background-calibration math (CPU only)."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "reward_v3"))
from geometry_background_calibration_eval import (  # noqa: E402
    apply_relative_pose,
    fit_depth_scale,
    solve_static_pnp,
    subsample_indices,
)


def synthetic_scene(count=800, seed=0):
    rng = np.random.default_rng(seed)
    points = rng.uniform([-3, -2, 3], [3, 2, 9], (count, 3))
    intrinsic = np.array([[500.0, 0, 208], [0, 500.0, 120], [0, 0, 1]])
    rotation, _ = cv2.Rodrigues(np.array([0.03, -0.02, 0.01]))
    translation = np.array([0.25, -0.05, 0.1])
    transformed = points @ rotation.T + translation
    pixels = (transformed / transformed[:, 2:]) @ intrinsic.T
    return points, pixels[:, :2], intrinsic, rotation, translation


def test_pnp_recovers_known_relative_pose():
    points, pixels, intrinsic, rotation, translation = synthetic_scene()
    recovered_r, recovered_t, diag = solve_static_pnp(points, pixels, intrinsic)
    assert diag["success"]
    assert np.abs(recovered_r - rotation).max() < 1e-4
    assert np.abs(recovered_t - translation).max() < 1e-3


def test_pnp_survives_outliers():
    points, pixels, intrinsic, rotation, translation = synthetic_scene()
    rng = np.random.default_rng(1)
    corrupt = rng.choice(len(pixels), len(pixels) // 5, replace=False)
    pixels = pixels.copy()
    pixels[corrupt] += rng.uniform(20, 80, (len(corrupt), 2))
    recovered_r, recovered_t, diag = solve_static_pnp(points, pixels, intrinsic)
    assert diag["success"]
    assert diag["inlier_fraction"] < 1.0
    assert np.abs(recovered_r - rotation).max() < 1e-3
    assert np.abs(recovered_t - translation).max() < 1e-2


def test_pnp_falls_back_below_minimum_inliers():
    points, pixels, intrinsic, _, _ = synthetic_scene(count=60)
    recovered_r, recovered_t, diag = solve_static_pnp(points, pixels, intrinsic)
    assert recovered_r is None and recovered_t is None
    assert not diag["success"]


def test_apply_relative_pose_roundtrip():
    rng = np.random.default_rng(2)
    r_source, _ = cv2.Rodrigues(rng.normal(0, 0.4, 3))
    r_target, _ = cv2.Rodrigues(rng.normal(0, 0.4, 3))
    extrinsic_source = np.hstack([r_source, rng.normal(0, 1, (3, 1))])
    extrinsic_target = np.hstack([r_target, rng.normal(0, 1, (3, 1))])
    relative_r = extrinsic_target[:, :3] @ extrinsic_source[:, :3].T
    relative_t = extrinsic_target[:, 3] - relative_r @ extrinsic_source[:, 3]
    rebuilt = apply_relative_pose(extrinsic_source, relative_r, relative_t)
    assert np.abs(rebuilt - extrinsic_target).max() < 1e-12


def test_depth_scale_direction_outliers_and_clamp():
    rng = np.random.default_rng(3)
    depth = rng.uniform(2, 8, 500)
    z_projected = depth.copy()
    sampled = depth / 1.3                       # target depth 1.3x too small
    sampled[:50] *= rng.uniform(3, 10, 50)      # 10% gross outliers
    scale, diag = fit_depth_scale(z_projected, sampled)
    assert diag["fitted"]
    assert abs(scale - 1.3) < 0.02              # median ignores the outliers
    scale, diag = fit_depth_scale(z_projected, depth / 5.0)
    assert scale == 2.0                         # clamped to [0.5, 2.0]
    assert diag["raw_scale"] > 4.0
    scale, diag = fit_depth_scale(z_projected[:10], sampled[:10])
    assert scale == 1.0 and not diag["fitted"]  # below minimum support


def test_subsample_indices_deterministic_and_bounded():
    idx = subsample_indices(100, 200)
    assert np.array_equal(idx, np.arange(100))
    idx = subsample_indices(10_000, 500)
    assert len(idx) <= 500
    assert idx[0] == 0 and idx[-1] == 9_999
    assert np.array_equal(idx, subsample_indices(10_000, 500))
