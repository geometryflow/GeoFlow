"""Unit tests for the Q1 region experiment mechanics (CPU only)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "reward_v3"))
from region_analysis import average_precision, region_labels  # noqa: E402
from region_experiment import region_grid, sampson_dist, H, W  # noqa: E402


def test_region_grid_counts_and_coverage():
    regions = region_grid()
    assert len(regions) == 452
    for s in (64, 128, 256):
        rs = [(x, y) for sc, x, y in regions if sc == s]
        xs = {x for x, _ in rs}
        ys = {y for _, y in rs}
        assert max(xs) + s == W and max(ys) + s == H  # flush to border
        assert min(xs) == 0 and min(ys) == 0


def test_sampson_holdout_separates_rigid_from_deformed():
    import cv2
    rng = np.random.default_rng(0)
    X = rng.uniform([-2, -2, 4], [2, 2, 8], (400, 3))
    K = np.array([[600.0, 0, 416], [0, 600.0, 240], [0, 0, 1]])
    R, _ = cv2.Rodrigues(np.array([0.02, -0.03, 0.01]))
    t = np.array([0.3, 0.05, 0.02])
    pa = (X / X[:, 2:]) @ K.T
    Xb = X @ R.T + t
    pb = (Xb / Xb[:, 2:]) @ K.T
    pa, pb = pa[:, :2], pb[:, :2]
    F, _ = cv2.findFundamentalMat(pa[::2], pb[::2], cv2.FM_RANSAC, 1.0, 0.999)
    rigid = np.median(sampson_dist(F, pa[1::2], pb[1::2]))
    assert rigid < 0.05
    pb_def = pb.copy()
    pb_def[1::2] += rng.normal(0, 3.0, (200, 2))  # deform the holdout half
    deform = np.median(sampson_dist(F, pa[1::2], pb_def[1::2]))
    assert deform > 10 * max(rigid, 1e-6)


def test_region_labels_threshold_and_count():
    delta = np.zeros((H, W), np.float32)
    delta[10:30, 10:30] = 1.5          # 400 px at 1.5 -> pos at tau 0.5/1, not 2
    regions = np.array([[64, 0, 0], [64, 400, 300]])
    lab = region_labels(delta, regions, (0.5, 1.0, 2.0))
    assert lab[0].tolist() == [True, True, False]
    assert not lab[1].any()
    delta2 = np.zeros((H, W), np.float32)
    delta2[0:9, 0:11] = 5.0            # 99 px: below the 100-px minimum
    assert not region_labels(delta2, regions, (1.0,))[0, 0]


def test_average_precision_perfect_and_null():
    y = np.array([0, 0, 1, 1])
    assert average_precision(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert average_precision(np.zeros(4), np.arange(4.0)) is None
    ap = average_precision(y, np.array([0.9, 0.8, 0.2, 0.1]))  # inverted
    assert ap < 0.6
