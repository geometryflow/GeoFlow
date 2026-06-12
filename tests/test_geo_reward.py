"""Sanity tests for the GeoFlow reward (geoflow/reward_server.py).

Two layers are covered:

1. The geometry pipeline that produces the reward inputs — rigid flow from
   depth + pose, depth warping, image warping.
2. The reward itself (compute_pair_rewards) — a perfectly consistent video
   scores ~0 (the maximum), and every kind of corruption (non-rigid flow,
   inconsistent depth, inconsistent appearance) lowers the reward,
   monotonically in the corruption strength.

Run with:  pytest tests/
"""

import numpy as np
import pytest
import torch

from geoflow.reward_server import (
    compute_pair_rewards,
    compute_relative_poses_batch,
    depth_pose_to_flow_batch,
    warp_depth_batch,
    warp_image_batch,
)

# ===========================================================================
# Geometry helpers
# ===========================================================================

H, W = 48, 64
FX = FY = 100.0


def identity_extrinsics(n):
    return np.tile(np.hstack([np.eye(3), np.zeros((3, 1))]), (n, 1, 1)).astype(np.float64)


def intrinsics(p):
    K = torch.tensor([[FX, 0, W / 2], [0, FY, H / 2], [0, 0, 1.0]])
    return K.expand(p, 3, 3).contiguous()


def test_relative_pose_of_static_camera_is_identity():
    R, t = compute_relative_poses_batch(identity_extrinsics(3), "cpu")
    assert torch.allclose(R, torch.eye(3).expand(2, 3, 3), atol=1e-6)
    assert torch.allclose(t, torch.zeros(2, 3), atol=1e-6)


def test_static_camera_induces_zero_rigid_flow():
    R, t = compute_relative_poses_batch(identity_extrinsics(3), "cpu")
    depths = torch.full((2, H, W), 2.0)
    flow = depth_pose_to_flow_batch(depths, intrinsics(2), intrinsics(2), R, t, "cpu")
    assert flow.abs().max() < 1e-4


def test_translating_camera_induces_expected_flow():
    # Relative translation of (-0.5, 0, 0) at depth 2 with fx=100:
    # flow_x = fx * tx / z = 100 * -0.5 / 2 = -25 px, flow_y = 0
    R = torch.eye(3).expand(2, 3, 3).contiguous()
    t = torch.tensor([[-0.5, 0.0, 0.0]]).expand(2, 3).contiguous()
    depths = torch.full((2, H, W), 2.0)
    flow = depth_pose_to_flow_batch(depths, intrinsics(2), intrinsics(2), R, t, "cpu")
    assert abs(flow[:, 0].mean().item() + 25.0) < 1e-3
    assert flow[:, 1].abs().max() < 1e-3


def test_identity_warp_preserves_depth():
    R, t = compute_relative_poses_batch(identity_extrinsics(3), "cpu")
    depths = torch.full((2, H, W), 2.0)
    warped = warp_depth_batch(depths, intrinsics(2), intrinsics(2), R, t, "cpu")
    assert torch.allclose(warped, depths, atol=1e-4)


def test_zero_flow_image_warp_is_identity():
    imgs = torch.rand(2, 3, H, W, generator=torch.Generator().manual_seed(0))
    out = warp_image_batch(imgs, torch.zeros(2, 2, H, W), "cpu")
    assert torch.allclose(out, imgs, atol=1e-5)


def test_constant_flow_shifts_image():
    # A flow of +4 px in x samples the source 4 px to the right
    imgs = torch.zeros(1, 1, H, W)
    imgs[0, 0, :, 20] = 1.0
    flow = torch.zeros(1, 2, H, W)
    flow[:, 0] = 4.0
    out = warp_image_batch(imgs, flow, "cpu")
    assert out[0, 0, :, 16].min() > 0.99  # column moved 20 → 16
    assert out[0, 0, :, 20].max() < 0.01


# ===========================================================================
# Reward math
# ===========================================================================

P, N, HH, WW = 2, 3, 16, 16
PH, PW, D = 4, 4, 8


def perfect_inputs(seed=0):
    """Inputs describing a perfectly consistent video: predicted flow equals
    rigid flow, warped depth equals target depth, warped features equal
    target features."""
    g = torch.Generator().manual_seed(seed)
    flow_rigid = torch.randn(P, 2, HH, WW, generator=g) * 2.0
    depths = torch.full((N, HH, WW), 2.0)
    dino_feats = torch.randn(N, PH, PW, D, generator=g)
    return dict(
        flow_pred=flow_rigid.clone(),
        flow_rigid=flow_rigid,
        depths=depths,
        depth_warped=depths[1:].clone(),
        dino_feats=dino_feats,
        dino_warped=dino_feats[1:].clone(),
        flow_warp_ok=torch.ones(P, PH, PW),
    )


def test_perfect_video_scores_zero():
    out = compute_pair_rewards(**perfect_inputs())
    assert torch.allclose(out["r_geo"], torch.zeros(P), atol=1e-5)
    assert torch.allclose(out["r_dino"], torch.zeros(P), atol=1e-5)
    assert torch.allclose(out["r_combined"], torch.zeros(P), atol=1e-5)
    assert torch.allclose(out["rigid_ratios"], torch.ones(P), atol=1e-5)


def test_combined_is_mean_of_components():
    inputs = perfect_inputs()
    inputs["flow_pred"] = inputs["flow_pred"] + 10.0
    inputs["dino_warped"] = torch.randn_like(inputs["dino_warped"])
    out = compute_pair_rewards(**inputs)
    assert torch.allclose(
        out["r_combined"], 0.5 * out["r_geo"] + 0.5 * out["r_dino"], atol=1e-6
    )


def test_nonrigid_flow_lowers_reward():
    inputs = perfect_inputs()
    inputs["flow_pred"] = inputs["flow_pred"] + 20.0
    out = compute_pair_rewards(**inputs)
    assert (out["r_geo"] < -0.1).all()
    assert (out["rigid_ratios"] < 0.9).all()
    # appearance untouched — only the geometric term should drop
    assert torch.allclose(out["r_dino"], torch.zeros(P), atol=1e-5)


def test_reward_monotonic_in_flow_error():
    rewards = []
    for offset in [0.0, 2.0, 5.0, 20.0]:
        inputs = perfect_inputs()
        inputs["flow_pred"] = inputs["flow_pred"] + offset
        out = compute_pair_rewards(**inputs)
        rewards.append(out["r_geo"].mean().item())
    assert rewards == sorted(rewards, reverse=True), rewards
    assert rewards[0] > rewards[-1]


def test_inconsistent_depth_lowers_reward():
    inputs = perfect_inputs()
    inputs["depth_warped"] = inputs["depth_warped"] * 1.5  # 50% relative error
    out = compute_pair_rewards(**inputs)
    assert (out["r_geo"] < -0.2).all()
    assert torch.allclose(out["r_dino"], torch.zeros(P), atol=1e-5)


def test_reward_monotonic_in_depth_error():
    rewards = []
    for scale in [1.0, 1.1, 1.3, 1.8]:
        inputs = perfect_inputs()
        inputs["depth_warped"] = inputs["depth_warped"] * scale
        out = compute_pair_rewards(**inputs)
        rewards.append(out["r_geo"].mean().item())
    assert rewards == sorted(rewards, reverse=True), rewards


def test_inconsistent_appearance_lowers_reward():
    inputs = perfect_inputs()
    inputs["dino_warped"] = torch.randn(P, PH, PW, D, generator=torch.Generator().manual_seed(99))
    out = compute_pair_rewards(**inputs)
    assert (out["r_dino"] < -0.5).all()  # random features ⇒ cos distance ≈ 1
    # geometry untouched — only the appearance term should drop
    assert torch.allclose(out["r_geo"], torch.zeros(P), atol=1e-5)


def test_invalid_depth_regions_are_ignored():
    inputs = perfect_inputs()
    # Half the warped depth is missing (occluded / out of view) — the valid
    # half is perfect, so the reward should still be ~0, not penalised.
    inputs["depth_warped"][:, :, : WW // 2] = 0.0
    out = compute_pair_rewards(**inputs)
    assert torch.allclose(out["r_geo"], torch.zeros(P), atol=1e-5)


def test_rewards_are_bounded():
    # Worst case everything: wildly wrong flow, depth, and features
    inputs = perfect_inputs()
    inputs["flow_pred"] = inputs["flow_pred"] + 1000.0
    inputs["depth_warped"] = inputs["depth_warped"] * 100.0
    inputs["dino_warped"] = -inputs["dino_feats"][1:].clone()  # cos distance = 2
    out = compute_pair_rewards(**inputs)
    assert (out["r_geo"] >= -1.0 - 1e-6).all()
    assert (out["r_dino"] >= -2.0 - 1e-6).all()
    assert (out["r_combined"] < -0.9).all()


def test_confidence_gating_reports_coverage():
    inputs = perfect_inputs()
    confs = torch.zeros(N, HH, WW)
    confs[:, : HH // 2] = 1.0  # only the top half is confident
    out = compute_pair_rewards(**inputs, confs=confs)
    assert torch.allclose(out["gating_coverages"], torch.full((P,), 0.5), atol=1e-5)
    # perfect video stays perfect under gating
    assert torch.allclose(out["r_combined"], torch.zeros(P), atol=1e-5)


# ===========================================================================
# End-to-end: geometry → reward on a synthetic rigid scene
# ===========================================================================

def test_rigid_scene_pipeline_scores_near_zero():
    """Drive the actual geometry pipeline (rigid flow + depth warp) for a
    translating camera over a constant-depth scene and feed the results
    through the reward — a fully rigid scene must score ~0."""
    g = torch.Generator().manual_seed(0)
    n = 3
    p = n - 1
    K = intrinsics(p)
    R = torch.eye(3).expand(p, 3, 3).contiguous()
    t = torch.tensor([[-0.2, 0.0, 0.0]]).expand(p, 3).contiguous()
    depths = torch.full((n, H, W), 2.0)

    flow_rigid = depth_pose_to_flow_batch(depths[:-1], K, K, R, t, "cpu")
    depth_warped = warp_depth_batch(depths[:-1], K, K, R, t, "cpu")

    # The "observed" flow agrees with the rigid flow (consistent video),
    # and appearance features track the warp perfectly.
    feats = torch.randn(n, PH, PW, D, generator=g)
    out = compute_pair_rewards(
        flow_pred=flow_rigid.clone(),
        flow_rigid=flow_rigid,
        depths=depths,
        depth_warped=depth_warped,
        dino_feats=feats,
        dino_warped=feats[1:].clone(),
        flow_warp_ok=torch.ones(p, PH, PW),
    )
    # depth_warped has small invalid borders from the warp; valid regions
    # are perfect, so the reward should be very close to 0
    assert (out["r_combined"] > -0.05).all(), out["r_combined"]

    # A dynamic object (extra non-rigid motion in part of the frame)
    # must lower the reward
    flow_dynamic = flow_rigid.clone()
    flow_dynamic[:, :, :, : W // 2] += 15.0
    out_dyn = compute_pair_rewards(
        flow_pred=flow_dynamic,
        flow_rigid=flow_rigid,
        depths=depths,
        depth_warped=depth_warped,
        dino_feats=feats,
        dino_warped=feats[1:].clone(),
        flow_warp_ok=torch.ones(p, PH, PW),
    )
    assert (out_dyn["r_combined"] < out["r_combined"] - 0.05).all()
