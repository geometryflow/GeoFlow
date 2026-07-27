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
    compute_relative_poses_pairs,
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


def test_relative_pose_of_long_range_pair_accumulates():
    # Camera translating by -0.25 in x per frame (world-to-camera):
    # the (0, 2) pair must show twice the per-step translation.
    ext = identity_extrinsics(3)
    for i in range(3):
        ext[i, 0, 3] = -0.25 * i
    R, t = compute_relative_poses_pairs(ext, [0], [2], "cpu")
    assert torch.allclose(R[0], torch.eye(3), atol=1e-6)
    assert torch.allclose(t[0], torch.tensor([-0.5, 0.0, 0.0]), atol=1e-6)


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


def test_depth_occlusion_mask_visible_for_unoccluded_plane():
    from geoflow.reward_server import depth_occlusion_mask
    # Constant-depth plane, translating camera: nothing occludes anything,
    # so every pixel that lands inside the frame must be visible.
    R = torch.eye(3).expand(2, 3, 3).contiguous()
    t = torch.tensor([[-0.2, 0.0, 0.0]]).expand(2, 3).contiguous()
    depths = torch.full((2, H, W), 2.0)
    K = intrinsics(2)
    flow = depth_pose_to_flow_batch(depths, K, K, R, t, "cpu")
    mask = depth_occlusion_mask(depths, depths, K, R, t, flow, "cpu")
    # flow is -10 px in x, so all but the 10 px left border lands in-frame
    assert mask[:, :, 11:].min() > 0.99
    # a foreground object in the target at the landing spot occludes it:
    # source column x lands at x - 10, so x in [10, W/2 + 10) is behind it
    depths_tgt = depths.clone()
    depths_tgt[:, :, : W // 2] = 0.5
    mask_occ = depth_occlusion_mask(depths, depths_tgt, K, R, t, flow, "cpu")
    assert mask_occ[:, :, 11 : W // 2 + 9].max() < 0.01
    assert mask_occ[:, :, W // 2 + 11 :].min() > 0.99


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
    """Inputs describing a perfectly consistent set of pairs: predicted flow
    equals rigid flow, warped depth equals target depth, and the flow-warped
    target features equal the source features."""
    g = torch.Generator().manual_seed(seed)
    flow_rigid = torch.randn(P, 2, HH, WW, generator=g) * 2.0
    depth_tgt = torch.full((P, HH, WW), 2.0)
    feats_src = torch.randn(P, PH, PW, D, generator=g)
    return dict(
        flow_pred=flow_rigid.clone(),
        flow_rigid=flow_rigid,
        depth_tgt=depth_tgt,
        depth_warped=depth_tgt.clone(),
        feats_src=feats_src,
        feats_warped=feats_src.clone(),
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
    inputs["feats_warped"] = torch.randn_like(inputs["feats_warped"])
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
    inputs["feats_warped"] = torch.randn(P, PH, PW, D, generator=torch.Generator().manual_seed(99))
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
    inputs["feats_warped"] = -inputs["feats_src"].clone()  # cos distance = 2
    out = compute_pair_rewards(**inputs)
    assert (out["r_geo"] >= -1.0 - 1e-6).all()
    assert (out["r_dino"] >= -2.0 - 1e-6).all()
    assert (out["r_combined"] < -0.9).all()


def test_occlusion_mask_excludes_masked_regions():
    inputs = perfect_inputs()
    # Corrupt the flow in the left half of the frame; with that half marked
    # occluded the reward must stay perfect, without the mask it must drop.
    inputs["flow_pred"][:, :, :, : WW // 2] += 30.0
    out_unmasked = compute_pair_rewards(**inputs)
    assert (out_unmasked["r_geo"] < -0.1).all()

    noc = torch.ones(P, HH, WW)
    noc[:, :, : WW // 2] = 0.0
    out_masked = compute_pair_rewards(**inputs, noc_mask=noc)
    assert torch.allclose(out_masked["r_geo"], torch.zeros(P), atol=1e-5)
    assert torch.allclose(out_masked["r_dino"], torch.zeros(P), atol=1e-5)


def test_occlusion_floor_penalises_low_coverage():
    # A perfect video whose flow is "occluded" almost everywhere: coverage
    # (1/8) falls below the floor (0.3), so the missing mass counts as
    # zero quality — the pair is penalised, not forgiven.
    inputs = perfect_inputs()
    noc = torch.zeros(P, HH, WW)
    noc[:, :, : WW // 8] = 1.0
    out = compute_pair_rewards(**inputs, noc_mask=noc)
    expected = (1 / 8) / 0.3 - 1.0  # ≈ -0.583
    assert torch.allclose(out["r_geo"], torch.full((P,), expected), atol=1e-4)
    assert (out["r_dino"] < -0.5).all()


def test_dynamic_mask_keeps_blobs_drops_noise_and_voids_full_frame():
    from geoflow.reward_server import compute_dynamic_mask
    H_, W_ = 64, 64
    epe = torch.zeros(3, H_, W_)
    # pair 0: coherent 24x24 blob of disagreement -> masked as dynamic
    epe[0, 20:44, 20:44] = 0.6
    # pair 1: scattered salt-noise disagreement -> not masked
    g = torch.Generator().manual_seed(0)
    noise_idx = torch.rand(H_, W_, generator=g) > 0.9
    epe[1][noise_idx] = 0.6
    # pair 2: 80% of the frame "dynamic" -> mask voided
    epe[2, :, : int(W_ * 0.8)] = 0.6
    dyn = compute_dynamic_mask(epe)
    assert dyn[0, 28:36, 28:36].min() == 1.0     # blob core masked
    assert dyn[1].mean() < 0.02                   # noise rejected
    assert dyn[2].sum() == 0.0                    # voided


def test_dynamic_mask_excuses_geo_but_respects_floor():
    from geoflow.reward_server import compute_dynamic_mask
    inputs = perfect_inputs()
    # A dynamic object: coherent flow disagreement in a quarter of the frame
    inputs["flow_pred"][:, :, : HH // 2, : WW // 2] += 20.0
    out_plain = compute_pair_rewards(**inputs)
    assert (out_plain["r_geo"] < -0.05).all()

    dyn = torch.zeros(P, HH, WW)
    dyn[:, : HH // 2, : WW // 2] = 1.0
    out_masked = compute_pair_rewards(**inputs, dyn_mask=dyn)
    assert torch.allclose(out_masked["r_geo"], torch.zeros(P), atol=1e-5)
    assert torch.allclose(out_masked["dyn_fracs"], torch.full((P,), 0.25), atol=1e-5)

    # Excusing 75% of the frame hits the dyn_floor: remaining-perfect pixels
    # cannot carry more than 1/dyn_floor of their weight
    dyn_big = torch.zeros(P, HH, WW)
    dyn_big[:, :, : int(WW * 0.75)] = 1.0
    inputs2 = perfect_inputs()
    inputs2["flow_pred"][:, :, :, : int(WW * 0.75)] += 20.0
    out_floor = compute_pair_rewards(**inputs2, dyn_mask=dyn_big)
    expected = 0.25 / 0.5 - 1.0   # kept-perfect fraction / dyn_floor - 1
    assert torch.allclose(out_floor["r_geo"], torch.full((P,), expected), atol=1e-4)


def test_return_maps_is_diagnostic_only():
    inputs = perfect_inputs()
    inputs["flow_pred"] = inputs["flow_pred"] + 5.0
    out_plain = compute_pair_rewards(**inputs)
    out_maps = compute_pair_rewards(**inputs, return_maps=True)
    for k in ("r_combined", "r_geo", "r_dino"):
        assert torch.equal(out_plain[k], out_maps[k])
    m = out_maps["maps"]
    for k in ("epe_norm", "depth_rel_err", "geo_quality", "cos_dist"):
        assert k in m
    assert m["epe_norm"].shape == (P, HH, WW)
    assert m["cos_dist"].shape == (P, PH, PW)
    assert "maps" not in out_plain


def test_confidence_gating_reports_coverage():
    inputs = perfect_inputs()
    conf_pair = torch.zeros(P, HH, WW)
    conf_pair[:, : HH // 2] = 1.0  # only the top half is confident
    out = compute_pair_rewards(**inputs, conf_pair=conf_pair)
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
        depth_tgt=depths[1:],
        depth_warped=depth_warped,
        feats_src=feats[:-1],
        feats_warped=feats[:-1].clone(),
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
        depth_tgt=depths[1:],
        depth_warped=depth_warped,
        feats_src=feats[:-1],
        feats_warped=feats[:-1].clone(),
        flow_warp_ok=torch.ones(p, PH, PW),
    )
    assert (out_dyn["r_combined"] < out["r_combined"] - 0.05).all()
