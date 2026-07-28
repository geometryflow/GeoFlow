"""Unit tests for the BlenderProc reward-evaluation helpers (CPU only)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "reward_v3"))
from bp_eval_lib import (  # noqa: E402
    CONTROL_OF,
    control_sequence_id,
    inside_outside,
    mask_to_patch_occupancy,
    tail_stats,
)


def test_tail_direction_error_vs_quality():
    arr = np.arange(100, dtype=np.float64)
    valid = np.ones(100)
    err = tail_stats(arr, valid, "cos_dist")       # error: worst = largest
    qual = tail_stats(arr, valid, "geo_quality")   # quality: worst = smallest
    assert err["worst5"] > err["mean"] > qual["worst5"]
    assert err["worst5"] >= 95.0
    assert qual["worst5"] <= 4.0


def test_tail_stats_respects_weights():
    arr = np.array([0.0, 1.0])
    s = tail_stats(arr, np.array([1.0, 0.0]), "cos_dist")
    assert s["mean"] == 0.0 and s["worst5"] == 0.0


def test_patch_occupancy_preserves_small_targets():
    mask = np.zeros((100, 100))
    mask[10:15, 10:15] = 1  # 25 px target, 0.25% of image
    occ = mask_to_patch_occupancy(mask, 10, 10)
    assert abs(occ.sum() * (10 * 10) - 25) < 1e-6  # exact mass preserved
    assert occ[1, 1] > 0.2                          # not vanished


def test_inside_outside_gap_sign():
    arr = np.zeros((10, 10))
    arr[:5] = 1.0                      # high error inside target
    target = np.zeros((10, 10)); target[:5] = 1.0
    w = np.ones((10, 10))
    io_err = inside_outside(arr, w, target, "cos_dist")
    assert io_err["gap"] > 0.9         # error map: inside worse => positive gap
    q = 1.0 - arr                       # quality low inside target
    io_q = inside_outside(q, w, target, "geo_quality")
    assert io_q["gap"] > 0.9           # quality map: inside worse => positive gap


def test_matched_control_lookup():
    manifest = [
        {"scene_id": "s1", "family": "clean", "sequence_id": "s1__clean"},
        {"scene_id": "s1", "family": "rigid_translate", "sequence_id": "s1__rt"},
        {"scene_id": "s2", "family": "clean", "sequence_id": "s2__clean"},
    ]
    assert control_sequence_id(manifest, {"scene_id": "s1", "family": "bend"}) == "s1__clean"
    assert control_sequence_id(manifest, {"scene_id": "s1", "family": "moving_bend"}) == "s1__rt"
    assert control_sequence_id(manifest, {"scene_id": "s2", "family": "bend"}) == "s2__clean"
    assert control_sequence_id(manifest, {"scene_id": "s1", "family": "clean"}) is None
    assert set(CONTROL_OF) == {"bend", "twist", "bulge", "uniform_scale", "moving_bend", "wall_bend"}


def test_result_writer_config_safety(tmp_path):
    from bp_eval_lib import ResultWriter, load_results
    d = str(tmp_path)
    w = ResultWriter(d, "run", {"horizon": 40, "model": "raft"})
    w.write({"sequence_id": "a", "score": 1})
    w.write({"sequence_id": "b", "score": 2})
    w.close()
    # same config resumes, knows done set
    w2 = ResultWriter(d, "run", {"model": "raft", "horizon": 40})
    assert w2.done == {"a", "b"}
    w2.close()
    # changed config is rejected
    import pytest
    with pytest.raises(RuntimeError):
        ResultWriter(d, "run", {"horizon": 20, "model": "raft"})
    rows, cfg = load_results(d, "run")
    assert set(rows) == {"a", "b"} and cfg["horizon"] == 40
