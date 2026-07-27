#!/usr/bin/env python3
"""
GeoFlow geometric reward server (DA3 + WAFT, multi-GPU).

This is the reward used to train GeoFlow.  Models (DA3 pose/depth, WAFT
optical flow, DINOv2 features) are loaded once per GPU worker at startup,
and all GPU operations (flow, features, depth→flow projection, depth
warping, reward computation) are fully batched.

Per consecutive frame pair:

    R = ½·R_geo + ½·R_dino

    R_geo  = mean((1 - epe_norm) · (1 - depth_err)) - 1
    R_dino = -mean(cosine_distance) on flow-warped DINO features

Long-range pairs (t, t + long_pair_gap) are scored the same way but with
the DA3 rigid flow as the warp (WAFT is unreliable at large baselines) and
no EPE term — they catch slow drift ("simmering") that per-neighbour
scoring underprices because it accumulates a little per frame.  Their DINO
term is restricted to low-flow patches (long_pair_max_flow), where the
warp is trustworthy; pairs with no such patches get a neutral DINO term.

Per-video score = (1 - min_weight)·mean(all pairs)
                + min_weight·min(adjacent pairs)
so a short local glitch cannot be diluted away by an otherwise clean clip.

Usage:
    python -m geoflow.reward_server --num-workers 8 --port 18090

Protocol (HTTP + pickle):
    POST /score  → pickle({"videos": [[png_bytes, ...], ...], "fps": ...})
    GET  /health → JSON status
"""

import argparse
import asyncio
import os
import pickle
import queue
import time
import traceback
from multiprocessing import Process, Queue

import cv2
import numpy as np

from geoflow.dino_features import DinoFeatureExtractor
from geoflow.waft_loader import WAFT_DIR, load_waft

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ===========================================================================
# Pure-torch geometry helpers — everything stays on GPU
# ===========================================================================

def compute_relative_poses_pairs(extrinsics, src_idx, tgt_idx, device):
    """Relative poses (src → tgt) for arbitrary frame pairs.

    Args:
        extrinsics: (N, 3, 4) numpy array, world-to-camera.
        src_idx, tgt_idx: index lists of equal length P.
        device: torch device.

    Returns:
        R_rel: (P, 3, 3) tensor on device.
        t_rel: (P, 3) tensor on device.
    """
    import torch
    N = len(extrinsics)
    E = torch.zeros(N, 4, 4, dtype=torch.float64, device=device)
    E[:, :3, :] = torch.from_numpy(extrinsics.astype(np.float64)).to(device)
    E[:, 3, 3] = 1.0

    T = E[tgt_idx] @ torch.linalg.inv(E[src_idx])   # (P, 4, 4)
    return T[:, :3, :3].float(), T[:, :3, 3].float()


def compute_relative_poses_batch(extrinsics, device):
    """Relative poses for all consecutive pairs."""
    n = len(extrinsics)
    return compute_relative_poses_pairs(
        extrinsics, list(range(n - 1)), list(range(1, n)), device)


def depth_pose_to_flow_batch(depths, K_src, K_tgt, R_rels, t_rels, device):
    """Rigid optical flow for ALL pairs at once — pure torch on GPU.

    Args:
        depths:  (P, H, W) tensor on device — source depth maps.
        K_src:   (P, 3, 3) tensor on device — source intrinsics.
        K_tgt:   (P, 3, 3) tensor on device — target intrinsics.
        R_rels:  (P, 3, 3) tensor on device.
        t_rels:  (P, 3) tensor on device.

    Returns:
        flows: (P, 2, H, W) tensor on device (float32).
    """
    import torch
    P, H, W = depths.shape

    # Pixel grid
    vs, us = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    ones = torch.ones(H, W, device=device, dtype=torch.float32)
    pixels = torch.stack([us.reshape(-1), vs.reshape(-1), ones.reshape(-1)], dim=0)  # (3, HW)

    # Unproject: rays = K_src^{-1} @ pixels
    K_inv = torch.linalg.inv(K_src)              # (P, 3, 3)
    rays = K_inv @ pixels.unsqueeze(0)            # (P, 3, HW)

    # 3D points
    d_flat = depths.reshape(P, 1, H * W)          # (P, 1, HW)
    pts3d = rays * d_flat                          # (P, 3, HW)

    # Transform to target camera
    pts_tgt = R_rels @ pts3d + t_rels.unsqueeze(-1)  # (P, 3, HW)

    # Project
    proj = K_tgt @ pts_tgt                         # (P, 3, HW)
    z = proj[:, 2:3, :]                            # (P, 1, HW)
    valid = z > 1e-6

    u_flat = us.reshape(-1)
    v_flat = vs.reshape(-1)

    u_p = torch.where(valid[:, 0], proj[:, 0] / (z[:, 0] + 1e-12), u_flat.unsqueeze(0))
    v_p = torch.where(valid[:, 0], proj[:, 1] / (z[:, 0] + 1e-12), v_flat.unsqueeze(0))

    fx = (u_p - u_flat.unsqueeze(0)).reshape(P, H, W)
    fy = (v_p - v_flat.unsqueeze(0)).reshape(P, H, W)
    return torch.stack([fx, fy], dim=1)  # (P, 2, H, W)


def warp_depth_batch(depths, K_src, K_tgt, R_rels, t_rels, device):
    """Depth warping for ALL pairs at once — pure torch on GPU.

    Uses scatter_reduce("amin") for the z-buffer.

    Args:
        depths:  (P, H, W) source depth maps on device.
        K_src, K_tgt: (P, 3, 3) on device.
        R_rels: (P, 3, 3), t_rels: (P, 3) on device.

    Returns:
        warped: (P, H, W) on device (float32).
    """
    import torch
    P, H, W = depths.shape
    HW = H * W

    vs, us = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    ones = torch.ones(H, W, device=device, dtype=torch.float32)
    pixels = torch.stack([us.reshape(-1), vs.reshape(-1), ones.reshape(-1)], dim=0)

    K_inv = torch.linalg.inv(K_src)
    rays = K_inv @ pixels.unsqueeze(0)
    d_flat = depths.reshape(P, 1, HW)
    pts3d = rays * d_flat
    pts_tgt = R_rels @ pts3d + t_rels.unsqueeze(-1)
    proj = K_tgt @ pts_tgt
    z = proj[:, 2, :]  # (P, HW)
    valid = z > 1e-6

    u_int = torch.round(torch.where(valid, proj[:, 0] / (z + 1e-12),
                                     torch.tensor(-1.0, device=device))).long()
    v_int = torch.round(torch.where(valid, proj[:, 1] / (z + 1e-12),
                                     torch.tensor(-1.0, device=device))).long()

    in_bounds = valid & (u_int >= 0) & (u_int < W) & (v_int >= 0) & (v_int < H)

    # Scatter-min z-buffer per pair
    warped = torch.zeros(P, HW, device=device, dtype=torch.float32)

    for p in range(P):
        mask = in_bounds[p]
        if not mask.any():
            continue
        tgt_idx = v_int[p, mask] * W + u_int[p, mask]  # flat target indices
        z_vals = z[p, mask].float()

        buf = torch.full((HW,), float("inf"), device=device)
        buf.scatter_reduce_(0, tgt_idx, z_vals, reduce="amin",
                            include_self=True)
        buf[buf == float("inf")] = 0.0
        warped[p] = buf

    return warped.reshape(P, H, W)


def depth_occlusion_mask(depths_src, depths_tgt, K_src, R_rels, t_rels,
                         flow_rigid, device, rel_thresh=0.1):
    """Visibility mask on the source grid from depth-based occlusion checks.

    A source pixel is occluded in the target view when its transformed depth
    lands behind the surface the target actually sees at that location.
    Used for long-range pairs where forward-backward flow is unavailable.

    Args:
        depths_src, depths_tgt: (P, H, W) on device.
        K_src: (P, 3, 3) source intrinsics on device.
        R_rels: (P, 3, 3), t_rels: (P, 3) relative poses src → tgt.
        flow_rigid: (P, 2, H, W) rigid flow src → tgt.
        rel_thresh: relative depth margin before a pixel counts as occluded.

    Returns:
        (P, H, W) float mask, 1 = visible in both frames.
    """
    import torch
    P, H, W = depths_src.shape

    vs, us = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    ones = torch.ones(H, W, device=device, dtype=torch.float32)
    pixels = torch.stack([us.reshape(-1), vs.reshape(-1), ones.reshape(-1)], dim=0)

    rays = torch.linalg.inv(K_src) @ pixels.unsqueeze(0)          # (P, 3, HW)
    pts3d = rays * depths_src.reshape(P, 1, H * W)
    z_proj = (R_rels @ pts3d + t_rels.unsqueeze(-1))[:, 2, :].reshape(P, H, W)

    # Target depth sampled where each source pixel lands (zeros out of view)
    d_tgt_at = warp_image_batch(depths_tgt.unsqueeze(1), flow_rigid, device)[:, 0]

    valid = (z_proj > 1e-6) & (d_tgt_at > 1e-6)
    visible = valid & ((z_proj - d_tgt_at) <= rel_thresh * d_tgt_at.clamp(min=1e-6))
    return visible.float()


def warp_image_batch(imgs, flows, device):
    """Warp N images by N flow fields via grid_sample.

    Args:
        imgs:  (N, C, H, W) tensor on device.
        flows: (N, 2, H, W) tensor on device (dx, dy).

    Returns:
        Warped images (N, C, H, W).
    """
    import torch
    import torch.nn.functional as TF
    N, C, H, W = imgs.shape
    gy, gx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    gx = gx.unsqueeze(0).expand(N, -1, -1)
    gy = gy.unsqueeze(0).expand(N, -1, -1)
    grid = torch.stack([
        2.0 * (gx + flows[:, 0]) / (W - 1) - 1.0,
        2.0 * (gy + flows[:, 1]) / (H - 1) - 1.0,
    ], dim=-1)
    return TF.grid_sample(imgs, grid, mode="bilinear",
                          padding_mode="zeros", align_corners=True)


def compute_dynamic_mask(epe_norm, noc_mask=None, thresh=0.25, blur_ks=15,
                         blob_frac=0.6, max_dynamic_frac=0.5):
    """Per-pixel dynamic-content mask from the flow-vs-rigid-flow residual.

    A pixel is "dynamic" when the predicted flow coherently disagrees with
    the rigid (depth + camera pose) flow: high normalized EPE that survives
    spatial smoothing (blob-like, not scattered estimator noise) and — when
    an occlusion mask is available — is not explained by occlusion.

    Guard rails against reward hacking (warping artifacts are also coherent
    non-rigid motion): the mask only ever excuses the EPE factor of R_geo
    (depth consistency and the DINO term still apply), and callers cap the
    excused area via dyn_floor. If more than max_dynamic_frac of a frame
    is "dynamic", the mask is voided for that pair — a scene that is
    mostly non-rigid is indistinguishable from incoherence.

    Args:
        epe_norm: (P, H, W) normalized flow disagreement.
        noc_mask: (P, H, W) non-occlusion mask, or None.

    Returns:
        dyn_mask: (P, H, W) float, 1 = dynamic (to be excused from EPE).
    """
    import torch
    import torch.nn.functional as TF

    raw = (epe_norm > thresh).float()
    if noc_mask is not None:
        raw = raw * noc_mask  # occluded pixels are handled by noc, not dyn
    # Spatial coherence: keep only pixels whose neighbourhood is mostly
    # disagreeing too (box filter ≈ cheap blob test).
    density = TF.avg_pool2d(raw.unsqueeze(1), blur_ks, stride=1,
                            padding=blur_ks // 2).squeeze(1)
    dyn = (raw > 0.5) & (density > blob_frac)
    dyn = dyn.float()
    # Void the mask where "dynamic" covers most of the frame
    frac = dyn.mean(dim=(1, 2), keepdim=True)
    return torch.where(frac <= max_dynamic_frac, dyn, torch.zeros_like(dyn))


def compute_pair_rewards(flow_pred, flow_rigid, depth_tgt, depth_warped,
                         feats_src, feats_warped, flow_warp_ok, conf_pair=None,
                         noc_mask=None, noc_floor=0.3,
                         dyn_mask=None, dyn_floor=0.5, return_maps=False):
    """The GeoFlow reward, computed for a batch of frame pairs at once.

        R = ½·R_geo + ½·R_dino

    All inputs are per-pair; the pairs may be consecutive frames or
    arbitrary (src, tgt) combinations (long-range pairs pass the rigid flow
    as flow_pred, which zeroes the EPE term).

    Args:
        flow_pred:    (P, 2, H, W) predicted (WAFT) optical flow src → tgt.
        flow_rigid:   (P, 2, H, W) rigid flow from depth + relative pose.
        depth_tgt:    (P, H, W) target-frame depth maps.
        depth_warped: (P, H, W) source depths warped into the target views.
        feats_src:    (P, ph, pw, D) DINO features of the source frames.
        feats_warped: (P, ph, pw, D) DINO features of the targets backward-
                      warped onto the source grid by flow_pred.
        flow_warp_ok: (P, ph, pw) patch-level validity of the flow warp.
        conf_pair:    (P, H, W) per-pair depth confidence (min of the two
                      frames), or None to disable gating.
        noc_mask:     (P, H, W) non-occlusion mask from forward-backward flow
                      consistency, or None to disable occlusion masking.
        noc_floor:    The averaging denominator never drops below this
                      fraction of the pre-occlusion pixel count, so occlusion
                      can excuse at most (1 - noc_floor) of the frame — a
                      video whose flow is inconsistent almost everywhere is
                      penalised for the missing coverage instead of forgiven.

    Returns:
        Dict with per-pair tensors: r_combined, r_geo, r_dino, rigid_ratios,
        gating_coverages — each of shape (P,).
    """
    import torch
    import torch.nn.functional as TF

    P = flow_pred.shape[0]
    device = flow_pred.device
    ph, pw = flow_warp_ok.shape[1], flow_warp_ok.shape[2]

    # EPE
    diff = flow_pred - flow_rigid                                 # (P, 2, H, W)
    epe = torch.sqrt((diff ** 2).sum(dim=1))                     # (P, H, W)
    pred_mag = torch.sqrt((flow_pred ** 2).sum(dim=1))
    rigid_mag = torch.sqrt((flow_rigid ** 2).sum(dim=1))
    epe_norm = epe / (pred_mag + rigid_mag + 5)                   # (P, H, W)
    s_rigid = torch.clamp(1.0 - epe_norm, 0.0, 1.0)
    rigid_ratios = s_rigid.mean(dim=(1, 2))                       # (P,)

    # Confidence gating
    if conf_pair is not None:
        M = torch.clamp(conf_pair, 0, 1)                          # (P, H, W)
        gating_coverages = M.mean(dim=(1, 2))
    else:
        M = None
        gating_coverages = torch.ones(P, device=device)

    # R_geo — vectorised
    valid_warp = depth_warped > 0                                  # (P, H, W)
    depth_valid = valid_warp & (depth_tgt > 1e-6)
    depth_rel_err = torch.where(
        depth_valid,
        torch.abs(depth_warped - depth_tgt) / (depth_tgt + 1e-6),
        torch.ones_like(depth_warped),
    )
    depth_rel_err = torch.clamp(depth_rel_err, 0.0, 1.0)
    epe_norm_clipped = torch.clamp(epe_norm, 0.0, 1.0)
    geo_quality = (1.0 - epe_norm_clipped) * (1.0 - depth_rel_err)

    if M is not None:
        geo_weights = M * depth_valid.float()
    else:
        geo_weights = depth_valid.float()
    geo_count_full = geo_weights.sum(dim=(1, 2))
    if noc_mask is not None:
        geo_weights = geo_weights * noc_mask
    geo_count_noc = geo_weights.sum(dim=(1, 2))
    if dyn_mask is not None:
        # Dynamic pixels: the rigid warp (EPE and depth factors alike) is
        # invalid — exclude from the geo average. The DINO term still
        # scores them. dyn_floor bounds how much can be excused.
        geo_weights = geo_weights * (1.0 - dyn_mask)

    geo_sum = (geo_quality * geo_weights).sum(dim=(1, 2))
    geo_count = geo_weights.sum(dim=(1, 2)).clamp(min=1e-6)
    if dyn_mask is not None:
        geo_count = torch.maximum(geo_count, dyn_floor * geo_count_noc)
    if noc_mask is not None:
        geo_count = torch.maximum(geo_count, noc_floor * geo_count_full)
    r_geo = geo_sum / geo_count - 1.0                             # (P,)
    dyn_fracs = (dyn_mask.mean(dim=(1, 2)) if dyn_mask is not None
                 else torch.zeros(P, device=device))

    # R_dino — vectorised. feats_warped is the target warped onto the source
    # grid, so it is compared against the *source* features.
    feat_wf_n = TF.normalize(feats_warped, dim=-1)                 # (P, ph, pw, D)
    feat_src_n = TF.normalize(feats_src, dim=-1)                   # (P, ph, pw, D)
    cos_dist = 1.0 - (feat_wf_n * feat_src_n).sum(dim=-1)         # (P, ph, pw)

    if M is not None:
        gate_patches = TF.interpolate(
            M.unsqueeze(1), size=(ph, pw), mode="bilinear", align_corners=False,
        )[:, 0]  # (P, ph, pw)
        dino_weights = flow_warp_ok * gate_patches
    else:
        dino_weights = flow_warp_ok
    dino_count_full = dino_weights.sum(dim=(1, 2))
    if noc_mask is not None:
        noc_patches = TF.interpolate(
            noc_mask.unsqueeze(1), size=(ph, pw), mode="bilinear", align_corners=False,
        )[:, 0]  # (P, ph, pw)
        dino_weights = dino_weights * (noc_patches > 0.5).float()

    # Written as mean(quality) - 1 (algebraically -mean(cos_dist) when the
    # floor does not bind) so that floored-out coverage counts as quality 0.
    dino_sum = ((1.0 - cos_dist) * dino_weights).sum(dim=(1, 2))
    dino_counts_raw = dino_weights.sum(dim=(1, 2))
    dino_count = dino_counts_raw.clamp(min=1e-6)
    if noc_mask is not None:
        dino_count = torch.maximum(dino_count, noc_floor * dino_count_full)
    r_dino = dino_sum / dino_count - 1.0                           # (P,)

    r_combined = 0.5 * r_geo + 0.5 * r_dino                       # (P,)

    out = {
        "r_combined": r_combined,
        "r_geo": r_geo,
        "r_dino": r_dino,
        "rigid_ratios": rigid_ratios,
        "gating_coverages": gating_coverages,
        "dino_counts": dino_counts_raw,
        "dyn_fracs": dyn_fracs,
    }
    if return_maps:
        # Diagnostic only — never used in score computation.
        out["maps"] = {
            "epe_norm": epe_norm,
            "depth_rel_err": depth_rel_err,
            "geo_quality": geo_quality,
            "geo_weights": geo_weights,
            "cos_dist": cos_dist,
            "dino_weights": dino_weights,
        }
    return out


# ===========================================================================
# Worker — DA3 + WAFT + DINO, fully batched
# ===========================================================================

class FastRewardWorker:
    """DA3 + WAFT + DINO on one GPU.  All scoring is batched on GPU."""

    def __init__(
        self,
        device: str,
        model_dir: str = "depth-anything/DA3-LARGE-1.1",
        process_res: int = 504,
        waft_cfg: str = "",
        waft_ckpt: str = "",
        dino_model: str = "facebook/dinov2-base",
        use_confidence_gating: bool = False,
        use_occlusion_masking: bool = False,
        use_dynamic_masking: bool = False,
        use_long_pairs: bool = True,
        long_pair_gap: int = 8,
        long_pair_stride: int = 4,
        long_pair_max_flow: float = 4.0,
        long_pair_geo_weight: float = 0.25,
        min_weight: float = 0.3,
        motion_floor_px: float = 0.0,
        motion_penalty_weight: float = 0.5,
    ):
        import torch
        import torchvision.transforms.functional as TVF
        import torch.nn.functional as TF

        self.device = device
        self.process_res = process_res
        self.use_confidence_gating = use_confidence_gating
        self.use_occlusion_masking = use_occlusion_masking
        self.use_dynamic_masking = use_dynamic_masking
        self.use_long_pairs = use_long_pairs
        self.long_pair_gap = long_pair_gap
        self.long_pair_stride = long_pair_stride
        self.long_pair_max_flow = long_pair_max_flow
        self.long_pair_geo_weight = long_pair_geo_weight
        self.min_weight = min_weight
        self.motion_floor_px = motion_floor_px
        self.motion_penalty_weight = motion_penalty_weight
        self.torch = torch
        self.TVF = TVF
        self.TF = TF

        t0 = time.time()

        from depth_anything_3.api import DepthAnything3
        print(f"    Loading DA3: {model_dir}")
        self._da3 = DepthAnything3.from_pretrained(model_dir)
        self._da3.to(device)
        self._da3.eval()

        print(f"    Loading WAFT: {waft_cfg}")
        self._flow = load_waft(waft_cfg, waft_ckpt, torch.device(device))

        print(f"    Loading DINO: {dino_model}")
        self._dino = DinoFeatureExtractor(model_name=dino_model, device=device)

        print(f"    All models loaded in {time.time() - t0:.1f}s")

    # -------------------------------------------------------------------
    # Batched DINO
    # -------------------------------------------------------------------

    def _dino_extract_batch(self, imgs):
        """DINO features for a batch of images.

        Args:
            imgs: (N, C, H, W) tensor on device, float [0,1].

        Returns:
            feats: (N, ph, pw, D), ph, pw.
        """
        dino = self._dino
        ps = dino.patch_size
        _, _, H, W = imgs.shape
        h = max(ps, (H // ps) * ps)
        w = max(ps, (W // ps) * ps)
        ph, pw = h // ps, w // ps

        imgs_resized = self.TVF.resize(imgs, [h, w], antialias=True)
        x = (imgs_resized - dino.mean.unsqueeze(0)) / dino.std.unsqueeze(0)

        with self.torch.no_grad():
            out = dino.model(pixel_values=x)
        patches = out.last_hidden_state[:, dino._num_prefix_tokens:, :]
        return patches.reshape(-1, ph, pw, patches.shape[-1]), ph, pw

    # -------------------------------------------------------------------
    # Batched WAFT
    # -------------------------------------------------------------------

    def _waft_flow_batch(self, imgs1, imgs2):
        """WAFT flow for a batch of pairs.

        Args:
            imgs1, imgs2: (P, C, H, W) float [0,1] on device.

        Returns:
            flows: (P, 2, H, W) on device.
        """
        with self.torch.no_grad():
            output = self._flow.calc_flow(imgs1 * 255.0, imgs2 * 255.0)
        return output["flow"][-1]

    # -------------------------------------------------------------------
    # Score a video — everything on GPU
    # -------------------------------------------------------------------

    def score_video(self, png_frames: list[bytes], fps: float,
                    export_maps: bool = False) -> dict:
        torch = self.torch
        TF = self.TF
        device = self.device
        t0 = time.time()

        # 1. Decode PNGs → numpy (CPU only step)
        frames_rgb = []
        for i, buf in enumerate(png_frames):
            arr = np.frombuffer(buf, dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError(f"Failed to decode frame {i}")
            frames_rgb.append(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

        N = len(frames_rgb)
        if N < 2:
            return {"mean_R": -1.0, "error": "Need at least 2 frames"}
        P = N - 1
        t_decode = time.time()

        # 2. DA3 (takes numpy arrays directly)
        with torch.no_grad():
            pred = self._da3.inference(
                frames_rgb, export_dir=None,
                process_res_method="upper_bound_resize",
                process_res=self.process_res,
            )
        # Move DA3 outputs to GPU tensors immediately
        depths_geo = torch.from_numpy(pred.depth).float().to(device)        # (N, H_geo, W_geo)
        intrinsics_np = pred.intrinsics                                      # (N, 3, 3) numpy
        extrinsics_np = pred.extrinsics                                      # (N, 3, 4) numpy
        conf_geo = torch.from_numpy(pred.conf).float().to(device) if self.use_confidence_gating else None

        H_geo, W_geo = depths_geo.shape[1], depths_geo.shape[2]
        H_proc, W_proc = (H_geo // 8) * 8, (W_geo // 8) * 8
        t_da3 = time.time()

        # 3. Move ALL data to GPU and pre-compute

        # 3a. Resize all frames to GPU (N, 3, H_proc, W_proc)
        frame_list = []
        for img in frames_rgb:
            t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            t = self.TVF.resize(t, [H_proc, W_proc], antialias=True)
            frame_list.append(t)
        all_frames = torch.stack(frame_list).to(device)

        # 3b. Resize depths on GPU via interpolate
        depths_proc = TF.interpolate(
            depths_geo.unsqueeze(1),  # (N, 1, H_geo, W_geo)
            size=(H_proc, W_proc), mode="bilinear", align_corners=False,
        )[:, 0]  # (N, H_proc, W_proc)

        # 3c. Resize confidence on GPU
        if self.use_confidence_gating:
            confs_proc = TF.interpolate(
                conf_geo.unsqueeze(1),
                size=(H_proc, W_proc), mode="bilinear", align_corners=False,
            )[:, 0]

        # 3d. Scale intrinsics on GPU
        sx, sy = W_proc / W_geo, H_proc / H_geo
        Ks = torch.from_numpy(intrinsics_np.copy().astype(np.float32)).to(device)  # (N, 3, 3)
        Ks[:, 0, :] *= sx
        Ks[:, 1, :] *= sy

        # 3e. Relative poses (all pairs, on GPU)
        R_rels, t_rels = compute_relative_poses_batch(extrinsics_np, device)

        # 3f. Rigid flow for all pairs (GPU)
        flow_rigid = depth_pose_to_flow_batch(
            depths_proc[:-1], Ks[:-1], Ks[1:], R_rels, t_rels, device,
        )  # (P, 2, H, W)

        # 3g. Depth warp for all pairs (GPU)
        depth_warped = warp_depth_batch(
            depths_proc[:-1], Ks[:-1], Ks[1:], R_rels, t_rels, device,
        )  # (P, H, W)

        t_precomp = time.time()

        # 4. Batched WAFT flow
        imgs_src = all_frames[:-1]
        imgs_tgt = all_frames[1:]
        flow_pred = self._waft_flow_batch(imgs_src, imgs_tgt)  # (P, 2, H, W)
        t_flow = time.time()

        # 5. Batched DINO on all original frames
        dino_feats, ph, pw = self._dino_extract_batch(all_frames)  # (N, ph, pw, D)
        t_dino = time.time()

        # 6. Batched flow-warp + DINO on warped images.  The forward flow
        # (src→tgt, on the source grid) backward-warps the *target* onto the
        # source grid: warped(x) = tgt(x + flow(x)) ≈ src(x).
        warped_imgs = warp_image_batch(imgs_tgt, flow_pred, device)  # (P, 3, H, W)
        dino_warped, _, _ = self._dino_extract_batch(warped_imgs)    # (P, ph, pw, D)

        # Flow validity mask (batched)
        ones_batch = torch.ones(P, 1, H_proc, W_proc, device=device)
        flow_valid_px = warp_image_batch(ones_batch, flow_pred, device)
        flow_valid_patches = TF.interpolate(
            flow_valid_px, size=(ph, pw), mode="bilinear", align_corners=False,
        )[:, 0]  # (P, ph, pw)
        flow_warp_ok = (flow_valid_patches > 0.5).float()

        # 6b. Occlusion mask from forward-backward flow consistency
        # (Sundaram et al.): x is visible in both frames iff
        # |f(x) + b(x + f(x))|² < 0.01·(|f(x)|² + |b(x+f(x))|²) + 0.5
        noc_mask = None
        if self.use_occlusion_masking:
            flow_bwd = self._waft_flow_batch(imgs_tgt, imgs_src)     # (P, 2, H, W)
            flow_bwd_at_src = warp_image_batch(flow_bwd, flow_pred, device)
            fb_sq = ((flow_pred + flow_bwd_at_src) ** 2).sum(dim=1)  # (P, H, W)
            mag_sq = (flow_pred ** 2).sum(dim=1) + (flow_bwd_at_src ** 2).sum(dim=1)
            noc_mask = (fb_sq < 0.01 * mag_sq + 0.5).float()

        # 6c. Dynamic-content mask from the flow-vs-rigid residual: coherent
        # disagreement blobs are moving objects; excuse them from the (rigid)
        # geo term. Bounded by dyn_floor inside compute_pair_rewards.
        dyn_mask = None
        if self.use_dynamic_masking:
            diff = flow_pred - flow_rigid
            epe_pre = torch.sqrt((diff ** 2).sum(dim=1))
            mag_pre = (torch.sqrt((flow_pred ** 2).sum(dim=1))
                       + torch.sqrt((flow_rigid ** 2).sum(dim=1)) + 5)
            dyn_mask = compute_dynamic_mask(epe_pre / mag_pre, noc_mask=noc_mask)
        t_dino_warp = time.time()

        # 7. Compute all rewards — fully vectorised on GPU
        conf_pair = (torch.minimum(confs_proc[:-1], confs_proc[1:])
                     if self.use_confidence_gating else None)
        reward_out = compute_pair_rewards(
            flow_pred=flow_pred,
            flow_rigid=flow_rigid,
            depth_tgt=depths_proc[1:],
            depth_warped=depth_warped,
            feats_src=dino_feats[:-1],
            feats_warped=dino_warped,
            flow_warp_ok=flow_warp_ok,
            conf_pair=conf_pair,
            noc_mask=noc_mask,
            dyn_mask=dyn_mask,
            return_maps=export_maps,
        )
        r_combined = reward_out["r_combined"]
        r_geo = reward_out["r_geo"]
        r_dino = reward_out["r_dino"]
        rigid_ratios = reward_out["rigid_ratios"]
        gating_coverages = reward_out["gating_coverages"]

        # 7b. Long-range pairs (t, t + gap) — depth consistency + DINO drift,
        # warped by the DA3 rigid flow (WAFT is unreliable at large
        # baselines; passing it as flow_pred also zeroes the EPE term).
        # These catch slow drift that adjacent pairs underprice.
        long_out = None
        srcs: list[int] = []
        if self.use_long_pairs and N > self.long_pair_gap:
            srcs = list(range(0, N - self.long_pair_gap, self.long_pair_stride))
            tgts = [s + self.long_pair_gap for s in srcs]
            R_long, t_long = compute_relative_poses_pairs(
                extrinsics_np, srcs, tgts, device)
            flow_rigid_long = depth_pose_to_flow_batch(
                depths_proc[srcs], Ks[srcs], Ks[tgts], R_long, t_long, device)
            depth_warped_long = warp_depth_batch(
                depths_proc[srcs], Ks[srcs], Ks[tgts], R_long, t_long, device)
            warped_long = warp_image_batch(all_frames[tgts], flow_rigid_long, device)
            dino_warped_long, _, _ = self._dino_extract_batch(warped_long)
            ones_long = torch.ones(len(srcs), 1, H_proc, W_proc, device=device)
            valid_long = TF.interpolate(
                warp_image_batch(ones_long, flow_rigid_long, device),
                size=(ph, pw), mode="bilinear", align_corners=False,
            )[:, 0]
            # DA3 warp misalignment grows with flow magnitude, so long-range
            # feature drift is only measurable where the warp is trustworthy:
            # restrict the DINO term to low-flow patches.  Pairs with no such
            # patches get a neutral DINO term below (no evidence != drift).
            flow_mag_long = torch.sqrt((flow_rigid_long ** 2).sum(dim=1))
            low_patches = TF.interpolate(
                (flow_mag_long < self.long_pair_max_flow).float().unsqueeze(1),
                size=(ph, pw), mode="bilinear", align_corners=False,
            )[:, 0]
            # No forward-backward flow at long baselines — mask occlusions
            # geometrically instead (source pixels landing behind the target
            # surface), so real camera motion is not re-penalised.
            noc_long = depth_occlusion_mask(
                depths_proc[srcs], depths_proc[tgts], Ks[srcs],
                R_long, t_long, flow_rigid_long, device)
            long_out = compute_pair_rewards(
                flow_pred=flow_rigid_long,
                flow_rigid=flow_rigid_long,
                depth_tgt=depths_proc[tgts],
                depth_warped=depth_warped_long,
                feats_src=dino_feats[srcs],
                feats_warped=dino_warped_long,
                flow_warp_ok=((valid_long > 0.5) & (low_patches > 0.5)).float(),
                conf_pair=(torch.minimum(confs_proc[srcs], confs_proc[tgts])
                           if self.use_confidence_gating else None),
                noc_mask=noc_long,
                return_maps=export_maps,
            )
            # Neutral DINO term for pairs with no trustworthy patches
            r_dino_long = torch.where(
                long_out["dino_counts"] >= 1.0,
                long_out["r_dino"],
                torch.zeros_like(long_out["r_dino"]),
            )
            # Long pairs are drift detectors: the geo term is noisy at large
            # baselines (DA3 estimate drift), so it gets a reduced weight.
            lg = self.long_pair_geo_weight
            r_long = lg * long_out["r_geo"] + (1.0 - lg) * r_dino_long

        # 7c. Aggregate: mean over all pairs, min over adjacent pairs only
        # (a local glitch is an adjacent-pair event; letting the min latch
        # onto a hard long-baseline pair would re-penalise fast motion).
        r_all = (torch.cat([r_combined, r_long])
                 if long_out is not None else r_combined)
        score = ((1.0 - self.min_weight) * r_all.mean()
                 + self.min_weight * r_combined.min())

        # Optional motion floor: hinge penalty when the mean predicted flow
        # falls below motion_floor_px — removes "freeze" as a winning
        # strategy without rewarding excessive motion.
        mean_flow_px = float(torch.sqrt((flow_pred ** 2).sum(dim=1)).mean())
        if self.motion_floor_px > 0:
            score = score - self.motion_penalty_weight * max(
                0.0, 1.0 - mean_flow_px / self.motion_floor_px)
        t_rewards = time.time()

        # 8. Aggregate (move to CPU for serialisation)
        r_combined_np = r_combined.cpu().numpy()
        r_geo_np = r_geo.cpu().numpy()
        r_dino_np = r_dino.cpu().numpy()
        rigid_np = rigid_ratios.cpu().numpy()
        gating_np = gating_coverages.cpu().numpy()

        pair_results = []
        for i in range(P):
            pair_results.append({
                "R": float(r_combined_np[i]),
                "r_geo": float(r_geo_np[i]),
                "r_dino": float(r_dino_np[i]),
                "rigid_ratio": float(rigid_np[i]),
                "gating_coverage": float(gating_np[i]),
            })

        long_pair_results = []
        if long_out is not None:
            r_long_np = r_long.cpu().numpy()
            rg_long_np = long_out["r_geo"].cpu().numpy()
            rd_long_np = r_dino_long.cpu().numpy()
            cov_long_np = (long_out["dino_counts"] / (ph * pw)).cpu().numpy()
            for i, s in enumerate(srcs):
                long_pair_results.append({
                    "src": s,
                    "tgt": s + self.long_pair_gap,
                    "R": float(r_long_np[i]),
                    "r_geo": float(rg_long_np[i]),
                    "r_dino": float(rd_long_np[i]),
                    "dino_coverage": float(cov_long_np[i]),
                })

        t_end = time.time()
        maps_out = None
        if export_maps:
            m = reward_out["maps"]
            to_np = lambda t: t.detach().float().cpu().numpy()
            maps_out = {k: to_np(v) for k, v in m.items()}
            maps_out["dyn_mask"] = to_np(dyn_mask) if dyn_mask is not None else None
            maps_out["noc_mask"] = to_np(noc_mask) if noc_mask is not None else None
            maps_out["flow_valid_patches"] = to_np(flow_valid_patches)
            maps_out["conf"] = (to_np(confs_proc) if self.use_confidence_gating else None)
            maps_out["frames"] = to_np(all_frames)
            if long_out is not None:
                maps_out["long_pair_srcs"] = np.asarray(srcs)
                maps_out["long_r_geo"] = to_np(long_out["r_geo"])
                maps_out["long_r_dino"] = to_np(r_dino_long)
                for k, v in long_out.get("maps", {}).items():
                    maps_out[f"long_{k}"] = to_np(v)
        return {
            "score": float(score),
            "mean_R": float(r_combined_np.mean()),
            "min_R": float(r_combined_np.min()),
            "max_R": float(r_combined_np.max()),
            "std_R": float(r_combined_np.std()),
            "mean_r_geo": float(r_geo_np.mean()),
            "mean_r_dino": float(r_dino_np.mean()),
            "mean_R_long": (float(np.mean([p["R"] for p in long_pair_results]))
                            if long_pair_results else None),
            "mean_r_geo_long": (float(np.mean([p["r_geo"] for p in long_pair_results]))
                                if long_pair_results else None),
            "mean_r_dino_long": (float(np.mean([p["r_dino"] for p in long_pair_results]))
                                 if long_pair_results else None),
            "mean_noc_coverage": float(noc_mask.mean()) if noc_mask is not None else 1.0,
            "mean_dyn_frac": float(reward_out["dyn_fracs"].mean().cpu()),
            "mean_flow_px": mean_flow_px,
            "num_pairs": P,
            "num_long_pairs": len(long_pair_results),
            "pairs": pair_results,
            "long_pairs": long_pair_results,
            "maps": maps_out,
            "elapsed": t_end - t0,
            "timing": {
                "decode": t_decode - t0,
                "da3": t_da3 - t_decode,
                "precompute_gpu": t_precomp - t_da3,
                "waft_batch": t_flow - t_precomp,
                "dino_batch": t_dino - t_flow,
                "dino_warp": t_dino_warp - t_dino,
                "rewards_gpu": t_rewards - t_dino_warp,
            },
        }


# ===========================================================================
# Worker loop + FastAPI
# ===========================================================================

_worker: FastRewardWorker | None = None


def _worker_loop(gpu_id: int, task_queue: Queue, result_queue: Queue,
                 init_kwargs: dict):
    global _worker
    if init_kwargs["device"] == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    print(f"[Worker {gpu_id}] Init on GPU {gpu_id}...")
    _worker = FastRewardWorker(**init_kwargs)
    print(f"[Worker {gpu_id}] Ready")

    while True:
        try:
            task = task_queue.get()
            if task is None:
                break
            task_id, png_frames, fps = task
            try:
                result = _worker.score_video(png_frames, fps)
                result_queue.put((task_id, result, None))
            except Exception:
                result_queue.put((task_id, None, traceback.format_exc()))
        except Exception:
            pass


def make_app(args):
    from fastapi import FastAPI, Request, Response

    app = FastAPI(title="GeoFlow Reward Server (DA3+WAFT)")

    init_kwargs = dict(
        device=args.device,
        model_dir=args.model_dir,
        process_res=args.process_res,
        waft_cfg=args.waft_cfg,
        waft_ckpt=args.waft_ckpt,
        dino_model=args.dino_model,
        use_confidence_gating=args.use_confidence_gating,
        use_occlusion_masking=args.use_occlusion_masking,
        use_dynamic_masking=args.use_dynamic_masking,
        use_long_pairs=not args.no_long_pairs,
        long_pair_gap=args.long_pair_gap,
        long_pair_stride=args.long_pair_stride,
        long_pair_max_flow=args.long_pair_max_flow,
        long_pair_geo_weight=args.long_pair_geo_weight,
        min_weight=args.min_weight,
        motion_floor_px=args.motion_floor_px,
        motion_penalty_weight=args.motion_penalty_weight,
    )

    workers, task_queues = [], []
    result_queue = Queue()

    for i in range(args.num_workers):
        tq = Queue(maxsize=1)
        task_queues.append(tq)
        p = Process(target=_worker_loop,
                    args=(i, tq, result_queue, init_kwargs), daemon=True)
        p.start()
        workers.append(p)
        print(f"[Server] Worker {i} (PID {p.pid}) → GPU:{i}")

    _next_worker = [0]
    _pending_futures: dict[str, asyncio.Future] = {}
    _loop = None

    async def _result_dispatcher():
        while True:
            try:
                task_id, result, error = await _loop.run_in_executor(
                    None, lambda: result_queue.get(timeout=1.0))
            except queue.Empty:
                continue
            except Exception:
                await asyncio.sleep(0.1)
                continue
            fut = _pending_futures.pop(task_id, None)
            if fut is not None and not fut.done():
                fut.set_result((result, error))

    @app.on_event("startup")
    async def startup():
        nonlocal _loop
        _loop = asyncio.get_event_loop()
        asyncio.create_task(_result_dispatcher())

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "workers_alive": sum(1 for w in workers if w.is_alive()),
            "workers_total": args.num_workers,
        }

    @app.post("/score")
    async def score(request: Request):
        body = await request.body()
        data = pickle.loads(body)
        videos = data["videos"]
        fps = data.get("fps", args.fps)
        t0 = time.time()

        futures = []
        for idx, video_frames in enumerate(videos):
            task_id = f"{time.time_ns()}_{idx}"
            fut = _loop.create_future()
            _pending_futures[task_id] = fut
            futures.append(fut)
            worker_idx = _next_worker[0] % args.num_workers
            _next_worker[0] += 1
            task_queues[worker_idx].put((task_id, video_frames, fps))

        raw_results = await asyncio.gather(*futures)
        results, errors = [], []
        for result, error in raw_results:
            if error:
                errors.append(error)
                results.append({"score": -1.0, "mean_R": -1.0})
            else:
                errors.append(None)
                results.append(result)

        elapsed = time.time() - t0
        scores = [r.get("score", r["mean_R"]) for r in results]
        print(f"[Server] {len(videos)} video(s) in {elapsed:.1f}s: "
              f"R={[f'{s:.4f}' for s in scores]}")

        return Response(
            content=pickle.dumps({"scores": scores, "details": results,
                                  "errors": errors, "elapsed": elapsed}),
            media_type="application/octet-stream",
        )

    @app.on_event("shutdown")
    async def shutdown():
        for tq in task_queues:
            tq.put(None)
        for w in workers:
            w.join(timeout=5)

    return app


def main():
    parser = argparse.ArgumentParser(
        description="GeoFlow geometric reward server (DA3+WAFT, batched)")
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--model-dir", default="depth-anything/DA3-LARGE-1.1")
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument("--waft-cfg",
                        default=os.path.join(WAFT_DIR, "config", "a1", "tar-c-t.json"))
    parser.add_argument("--waft-ckpt",
                        default=os.path.join(_REPO_ROOT, "checkpoints", "waft", "tar-c-t.pth"))
    parser.add_argument("--dino-model", default="facebook/dinov2-base")
    parser.add_argument("--use-confidence-gating", action="store_true")
    parser.add_argument("--use-occlusion-masking", action="store_true")
    parser.add_argument("--use-dynamic-masking", action="store_true",
                        help="Excuse coherent flow-vs-rigid disagreement blobs "
                             "(moving objects) from the geo term")
    parser.add_argument("--no-long-pairs", action="store_true",
                        help="Disable long-range (t, t+gap) drift pairs")
    parser.add_argument("--long-pair-gap", type=int, default=8)
    parser.add_argument("--long-pair-stride", type=int, default=4)
    parser.add_argument("--long-pair-max-flow", type=float, default=4.0,
                        help="Long-pair DINO is scored only on patches with "
                             "rigid flow below this many pixels")
    parser.add_argument("--long-pair-geo-weight", type=float, default=0.25,
                        help="Weight of the (noisy at long baselines) depth "
                             "term inside long pairs; the rest goes to DINO")
    parser.add_argument("--min-weight", type=float, default=0.3,
                        help="Weight of the worst adjacent pair in the score")
    parser.add_argument("--motion-floor-px", type=float, default=0.0,
                        help="Hinge penalty when mean flow falls below this "
                             "(0 disables). Calibrate from base-model rollouts.")
    parser.add_argument("--motion-penalty-weight", type=float, default=0.5)

    args = parser.parse_args()
    print(f"[Server] GeoFlow reward server — {args.num_workers} workers (DA3+WAFT, all-GPU)")

    import uvicorn
    app = make_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info",
                timeout_keep_alive=600, limit_concurrency=200)


if __name__ == "__main__":
    main()
