"""Unit tests for the v3 deformation-term components (CPU)."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "reward_v3"))
from v3_term import batched_procrustes, strain_map, tail_aggregate  # noqa: E402


def test_strain_zero_for_rigid_translation():
    flow = torch.ones(2, 64, 64) * 5.0        # pure translation
    st = strain_map(flow)
    assert st.max() < 1e-4


def test_strain_detects_local_scaling():
    ys, xs = torch.meshgrid(torch.arange(64.), torch.arange(64.), indexing="ij")
    flow = torch.stack([(xs - 32) * 0.05, (ys - 32) * 0.05])  # 5% dilation
    st = strain_map(flow)
    assert st[20:44, 20:44].mean() > 0.05


def test_batched_procrustes_zero_residual_for_rigid_motion():
    g = torch.Generator().manual_seed(0)
    ys, xs = torch.meshgrid(torch.arange(80.), torch.arange(80.), indexing="ij")
    depth = 2.0 + 0.1 * torch.rand(80, 80, generator=g)
    p0 = torch.stack([xs * 0.01, ys * 0.01, depth], -1)
    ang = torch.tensor(0.1)
    R = torch.tensor([[torch.cos(ang), -torch.sin(ang), 0],
                      [torch.sin(ang), torch.cos(ang), 0], [0, 0, 1.0]])
    pk = p0 @ R.T + torch.tensor([0.3, -0.2, 0.5])
    res = batched_procrustes(p0, pk, torch.ones(80, 80, dtype=torch.bool), step=4)
    assert torch.nanquantile(res.flatten(), 0.5) < 1e-4


def test_batched_procrustes_detects_local_deformation():
    g = torch.Generator().manual_seed(0)
    ys, xs = torch.meshgrid(torch.arange(80.), torch.arange(80.), indexing="ij")
    depth = 2.0 + 0.1 * torch.rand(80, 80, generator=g)
    p0 = torch.stack([xs * 0.01, ys * 0.01, depth], -1)
    pk = p0.clone()
    pk[30:50, 30:50, 2] += 0.05 * torch.rand(20, 20, generator=g)  # local warp
    res = batched_procrustes(p0, pk, torch.ones(80, 80, dtype=torch.bool), step=4)
    h, w = res.shape
    inside = res[h // 3: 2 * h // 3, w // 3: 2 * w // 3]
    border = torch.cat([res[:2].flatten(), res[-2:].flatten()])
    assert torch.nanquantile(inside.flatten(), 0.8) > 5 * torch.nanquantile(border, 0.8)


def test_tail_aggregate_blend_and_fallback():
    err = torch.zeros(64, 64)
    err[:8, :8] = 1.0                            # small hot region
    valid = torch.ones(64, 64, dtype=torch.bool)
    agg_plain, d0 = tail_aggregate(err, valid, q=0.05, alpha=0.0)
    agg_tail, d1 = tail_aggregate(err, valid, q=0.05, alpha=0.2)
    assert agg_tail > agg_plain                  # tail amplifies local signal
    # tiny valid area -> falls back to mean (tail == mean)
    small = torch.zeros(64, 64, dtype=torch.bool)
    small[:8, :8] = True
    _, d2 = tail_aggregate(err, small, q=0.05, alpha=0.2, min_patches=200)
    assert d2["tail"] == d2["mean"]


def test_batched_procrustes_partial_validity():
    """F4 regression: partially valid windows must still produce finite
    residuals matching the loop semantics (validity-aware trimming)."""
    g = torch.Generator().manual_seed(0)
    ys, xs = torch.meshgrid(torch.arange(80.), torch.arange(80.), indexing="ij")
    depth = 2.0 + 0.1 * torch.rand(80, 80, generator=g)
    p0 = torch.stack([xs * 0.01, ys * 0.01, depth], -1)
    pk = p0 + torch.tensor([0.3, -0.2, 0.5])
    valid = torch.rand(80, 80, generator=g) < 0.75
    res = batched_procrustes(p0, pk, valid, step=4)
    finite = (~torch.isnan(res)).float().mean()
    assert finite > 0.8                      # was 0/64 before the fix
    assert torch.nanquantile(res.flatten(), 0.5) < 1e-4  # rigid => ~0


def test_procrustes_centers_registration():
    from v3_term import procrustes_centers
    ys, xs = procrustes_centers(480, 832)
    assert ys[0] > 0 and xs[0] > 0
    assert ys[-1] < 480 and xs[-1] < 832
    assert len(ys) * len(xs) == batched_procrustes(
        torch.zeros(480, 832, 3), torch.zeros(480, 832, 3),
        torch.ones(480, 832, dtype=torch.bool)).numel()
