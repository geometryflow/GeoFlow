# FROZEN: GeoFlow reward formulation v3.0

Frozen 2026-07-30 at git tag `formulation-v3.0`. This document is the
exact recipe; it may be SUPERSEDED by later formulations but must never
be edited. Evidence for every claim: `docs/reward_v3/evidence/` and
`REWARD_V3_V1_RERUN_RESULTS.md`. Status: benchmark-proven on
blenderproc_dataset_v1 (development split); NOT integrated into training
(production runs the v2 reward in `geoflow/reward_server.py`).

## Frame protocol

Frames sampled at indices (0, 20, 39, 40, 60, 79) of an 80-frame clip;
pairs (0->40, 20->60, 39->79); per-pair statistics aggregated by MEDIAN
over the three pairs. Long-horizon terms use the late pair (39->79),
k=40.

## Model checkpoints

- Geometry (background): MonST3R + dynamic-aware global alignment, 100
  iterations, six-frame complete graph, shared focal, self-estimated
  motion masks, no SAM2 refinement; SEA-RAFT ckpt
  Tartan-C-T-TSKH-spring540x960-M.
- Correspondence (background): UFM-Base (infinity1096/UFM-Base).
- Flow (object terms): torchvision RAFT-Large, weights C_T_SKHT_K_V2,
  full resolution 832x480, direct (non-chained) at k=40.
- Depth/lift (static term): Depth-Anything-3 Large 1.1,
  upper_bound_resize at 504, six protocol frames.
- Routing masks: GMOS-S (Pi3 pi3_model.safetensors + SAM2.1 Hiera-L +
  gmos_s.pth), probability output, stride 2, threshold 0.5, mask taken
  at frame 39.

## Term 1: background / static-route consistency

GeCo scoring on MonST3R geometry with per-pair robust calibration.
Validity chain (unchanged GeCo): covisibility > 0.5; VGGT-style
confidence mask (percentile 20, min 0.2); rigid-reprojection validity;
depth validity; wrong-occlusion readmission unless positive relative
depth residual > 0.02. Routing removes correspondences whose source OR
UFM endpoint is dynamic (GMOS mask).
Calibration (fitted on static support only, stride-4 grid):
1. static_pnp: cv2 EPnP + RANSAC (reprojection 2.0 px, 1000 iters,
   confidence 0.999, max 5000 deterministic evenly-spaced points),
   require >= 100 inliers AND >= 20% inlier fraction, LM refine;
   fallback to the original MonST3R pose on failure (recorded).
2. depth_scale: one multiplicative target-depth scale,
   exp(median(log Z_projected - log D_target_sampled)) on static
   projected samples (target-static at projection, in-bounds, z>0),
   clamped to [0.5, 2.0], min support 50.
Score: normalized depth-reprojection error statistics (mean + centered)
over routed validity, median over pairs. Variant of record:
static_pnp_depth_scale.

## Term 2: moving-object deformation (production masks)

Region: GMOS-S mask at frame 39 (prob >= 0.5), 5x5-eroded.
Signal: strain_map (v3_term.py; log-singular-value strain of the flow
Jacobian, avg-pool smooth=5) of direct RAFT flow 39->79.
Score: p90 of strain inside the region; region invalid below 50 px.

## Term 3: static-route deformation (maskless)

Signal: batched windowed 3D Procrustes residual (v3_term.py; step=8,
win=5, stride=2, trim=0.7, >= 8 valid samples per window) of
DA3-lifted endpoints under RAFT correspondence 39->79; lift validity =
positive depth both ends, nearest-sampled, depth-gradient edge < 0.05.
Region: whole frame MINUS the GMOS mask dilated by 81 px (the frozen
leakage band; below ~41 px the moving-object halo leaks 6-27x the
deformation margin).
Score: p95 (primary) and p98 of finite window residuals; >= 20 windows.

## Usage constraint (non-negotiable)

Terms 2 and 3 carry motion/articulation taxes far larger than their
deformation margins (11-27x measured; articulation 6.1x). They are
valid ONLY for motion-matched, within-group comparison (the GRPO group
setting), never as absolute penalties, and training must retain an
explicit motion incentive (v2 motion floor).

## Proven capabilities at freeze (dev split, blenderproc_dataset_v1)

- Term 1: rigid nuisance ~0.0005 absolute (11-23x below the v0-era
  values), 100% PnP success, drift ~3e-5 after calibration.
- Term 2: moving_bend > motion-matched rigid control 23/25 down to 1 px,
  identical under GMOS-S and oracle masks.
- Term 3: in-place bend > clean 20/25 (p95) / 21/25 (p98) down to 1 px,
  no mask; cross-content comparable at the 81 px band.

## Known limits at freeze

- Articulated objects: term 2 penalizes correct joint motion 6.1x more
  than it detects part corruption; term 3 windows straddle joints and
  are often undefined on thin parts (articulation dataset, first-use).
  A piecewise-rigid successor is required for articulation.
- Severity monotonicity noisy (sign detection strong, rank weak).
- Latency unmeasured end-to-end (deferred by decision 2026-07-30);
  component estimates total ~10-15 s/video.
- No real-video human validation yet (F7 outstanding).
