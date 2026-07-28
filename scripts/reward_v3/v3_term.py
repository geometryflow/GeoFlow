"""Reward v3 deformation term: production-grade components.

Components per long pair (t0, t0+k):
  strain map     — gradient non-rigidity of a direct flow field (any model)
  procrustes map — batched windowed Kabsch residual of 3D-lifted endpoints

Aggregation: blended patch-level lower/upper tail per the execution plan
(mean stays dominant), with border erosion, minimum valid-patch count and
coverage-aware fallback.

All torch, GPU-batched; the Procrustes here is the vectorized equivalent of
the loop version in formulation_direct.py (unit-tested for agreement).
"""
import torch
import torch.nn.functional as TF


def strain_map(flow, smooth=5):
    """Non-rigidity of a displacement field. flow: (2, H, W) px."""
    U = flow.permute(1, 2, 0)
    Ux = torch.gradient(U, dim=1)[0]
    Uy = torch.gradient(U, dim=0)[0]
    J11, J12 = 1 + Ux[..., 0], Uy[..., 0]
    J21, J22 = Ux[..., 1], 1 + Uy[..., 1]
    a = J11 ** 2 + J12 ** 2 + J21 ** 2 + J22 ** 2
    det = J11 * J22 - J12 * J21
    t1 = torch.sqrt(torch.clamp(a + 2 * det, min=0))
    t2 = torch.sqrt(torch.clamp(a - 2 * det, min=0))
    s1, s2 = (t1 + t2) / 2, torch.abs(t1 - t2) / 2
    st = torch.abs(torch.log(torch.clamp(s1, 1e-3))) + \
         torch.abs(torch.log(torch.clamp(s2, 1e-3)))
    return TF.avg_pool2d(st[None, None], smooth, 1, smooth // 2)[0, 0]


def batched_procrustes(p0, pk, valid, step=8, win=5, stride=2, trim=0.7):
    """Windowed rigid-fit residual, fully batched.

    p0, pk: (H, W, 3) 3D endpoint sets on the pixel grid.
    valid:  (H, W) bool.
    Returns res_map (gh', gw') with NaN where undecidable, on the subsampled
    window-center grid.
    """
    device = p0.device
    p0s = p0[::step, ::step]
    pks = pk[::step, ::step]
    vs = valid[::step, ::step]
    gh, gw = p0s.shape[:2]

    def unfold(x):
        # (gh, gw, C) -> (Nw, win*win, C)
        C = x.shape[-1] if x.dim() == 3 else 1
        t = x.reshape(gh, gw, -1).permute(2, 0, 1)[None].float()
        u = TF.unfold(t, win, stride=stride)              # (1, C*win*win, Nw)
        return u[0].reshape(C, win * win, -1).permute(2, 1, 0)

    A = unfold(p0s)                                        # (Nw, K, 3)
    B = unfold(pks)
    Wv = unfold(vs[..., None].float())[..., 0]             # (Nw, K)
    nvalid = Wv.sum(1)
    ok_w = nvalid >= 8

    def fit(A, B, Wv):
        wsum = Wv.sum(1, keepdim=True).clamp(min=1e-6)
        ca = (A * Wv[..., None]).sum(1, keepdim=True) / wsum[..., None]
        cb = (B * Wv[..., None]).sum(1, keepdim=True) / wsum[..., None]
        Ac, Bc = (A - ca) * Wv[..., None], B - cb
        H = Ac.transpose(1, 2) @ Bc                        # (Nw, 3, 3)
        U, S, Vt = torch.linalg.svd(H)
        d = torch.sign(torch.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
        D = torch.eye(3, device=device)[None].repeat(len(A), 1, 1)
        D[:, 2, 2] = d
        R = Vt.transpose(1, 2) @ D @ U.transpose(1, 2)
        resid = torch.linalg.norm((A - ca) @ R.transpose(1, 2) - (B - cb), dim=2)
        return resid

    def masked_quantile(r, w, q):
        """Per-row quantile over entries with w>0 (validity-aware)."""
        big = torch.tensor(float("inf"), device=device)
        rm = torch.where(w > 0, r, big)
        srt, _ = torch.sort(rm, dim=1)
        n = (w > 0).sum(1)
        idx = torch.clamp((q * (n.float() - 1)).round().long(), min=0)
        return srt.gather(1, idx[:, None])

    r1 = fit(A, B, Wv)
    thr = masked_quantile(r1, Wv, trim)
    W2 = Wv * (r1 <= thr).float()
    ok_w &= W2.sum(1) >= 6
    r2 = fit(A, B, W2)
    med = masked_quantile(r2, W2, 0.5)[:, 0]
    med = torch.where(ok_w, med, torch.tensor(float("nan"), device=device))
    gh2 = (gh - win) // stride + 1
    gw2 = (gw - win) // stride + 1
    return med.reshape(gh2, gw2)


def tail_aggregate(err_map, valid, q=0.05, alpha=0.1, patch=4,
                   min_patches=20, erode=1):
    """Blended mean + upper-tail aggregate of an error map.

    Patch-pools to `patch`-cell patches, erodes `erode` border patches,
    requires min valid patches; falls back to plain mean when the tail is
    undecidable. Returns (aggregate, diagnostics).
    """
    v = valid.float()
    if erode:
        v = -TF.max_pool2d(-v[None, None], 2 * erode + 1, 1, erode)[0, 0]
    e = err_map.clone()
    e[v < 0.5] = 0
    pe = TF.avg_pool2d(e[None, None], patch, patch)[0, 0]
    pv = TF.avg_pool2d(v[None, None], patch, patch)[0, 0]
    ok = pv > 0.5
    vals = (pe / pv.clamp(min=1e-6))[ok]
    if vals.numel() == 0:
        return None, {"n_patches": 0}
    mean = vals.mean()
    if vals.numel() >= min_patches:
        kq = max(1, int(round(q * vals.numel())))
        tail = torch.topk(vals, kq).values.mean()
    else:
        tail = mean
    agg = (1 - alpha) * mean + alpha * tail
    return float(agg), {"mean": float(mean), "tail": float(tail),
                        "n_patches": int(vals.numel())}


def procrustes_centers(H, W, step=8, win=5, stride=2):
    """Pixel coordinates of batched_procrustes window centers (y, x arrays)."""
    gh, gw = H // step, W // step
    gh2 = (gh - win) // stride + 1
    gw2 = (gw - win) // stride + 1
    ys = (torch.arange(gh2) * stride + win // 2) * step + step // 2
    xs = (torch.arange(gw2) * stride + win // 2) * step + step // 2
    return ys, xs
