# GeoFlow reward: current method state

Last updated: 2026-07-30. FROZEN SNAPSHOT: git tag `formulation-v3.0`
+ exact recipe in `docs/reward_v3/FORMULATION_V3_FROZEN.md`
+ receipts in `docs/reward_v3/evidence/`. Detailed evidence lives in `docs/reward_v3/`
(the whole campaign: plans, Codex reviews, results); the v2-era project
handoff is `docs/HANDOFF.md`. The most load-bearing single document is
`docs/reward_v3/REWARD_V3_V1_RERUN_RESULTS.md` (the upright-benchmark
rerun that most of the numbers below come from).

## Purpose

A geometric-consistency reward for GRPO training of video generation
models (Wan 2.1). It must punish geometric inconsistency (background
drift, object deformation/morphing) WITHOUT rewarding reduced motion —
the anti-motion trap is the empirically dominant failure mode (an
epipolar-trained checkpoint collapsed motion; human-eval rounds showed
the old reward acted as a motion meter).

## Architecture (three components + routing)

1. **Clip routing.** GMOS-S (Pi3+SAM2 motion segmenter) partitions each
   clip: moving-object regions vs the static route. Verified on the v1
   benchmark: 30/30 detection of moving objects; it does NOT fire on
   in-place deformation (by design — that case is handled masklessly,
   see 4).
2. **Background/static-route consistency term.** GeCo scoring protocol
   (UFM correspondences, occlusion/confidence validity, depth-reprojection
   structure error) on MonST3R-100 global geometry, with a per-pair
   robust calibration: static-correspondence PnP (EPnP+RANSAC+LM) plus
   one clamped log-median target-depth scale. On upright data: rigid
   nuisance ~0.0005 absolute, moving drift ~3e-5 after calibration,
   100% PnP success, 0.01 s/pair calibration cost.
3. **Moving-deformation term.** RAFT-Large direct long-horizon flow
   (k=40) -> strain map p90 inside the GMOS-S region. Detects
   deformation on a moving object vs a motion-matched rigid control
   23/25 down to 1 px projected severity — identical with GMOS-S masks
   and oracle masks.
4. **Static-deformation term (maskless).** Windowed 3D Procrustes
   residual (DA3-Large lift + RAFT correspondence) over the whole static
   route; the score is the TAIL of the window distribution (p95/p98).
   In-place deformation is caught with no localization at all: 20-21/25
   down to 1 px.

## Non-negotiable usage constraint

All deformation channels carry a large motion tax (11-27x the
deformation margins; static-tail leakage around excluded moving objects
is 10-100x). They are valid ONLY for motion-matched / within-group
comparison — the GRPO group setting — never as absolute penalties.
Training must keep an explicit motion incentive (v2 motion-floor
plumbing exists in `geoflow/reward_server.py`).

## Why the numbers are believable now (and old ones were not)

The original benchmark (v0) was rendered 180-degrees ROTATED (negative
fx/fy), textureless, open-void, at 16 spp without denoising. On the
fixed v1 (upright, closed textured room, 62-degree FOV, 128 spp +
denoiser; GT re-verified exact): RAFT k=40 EPE 2.44 -> 0.30 px, DA3
depth error 1.1% -> 0.27%, MonST3R nuisance down 11-23x. EVERY
estimator-era conclusion from v0 was retired and re-derived; three
prior "negatives" (moving-deformation detection, maskless tails,
calibration harm) reversed on v1.

## Current status of the shipped reward

Production training still runs the validated v2 reward
(`geoflow/reward_server.py`: DA3+WAFT+DINO, occlusion/dynamic masking,
long pairs, min-blend — human-eval validated). The v3 components above
are benchmark-proven but NOT integrated.

## Open items before v3 integration

1. F6 latency: DEFERRED by decision (Jan, 2026-07-30) — integrate first,
   optimize later. Synchronized end-to-end budget for the full v3 stack
   (MonST3R ~6 s/clip is the elephant; budget is ~1 s added per video).
2. Static-tail leakage band: RESOLVED (2026-07-30) — dilating the GMOS
   exclusion to ~81 px eliminates the leak (rigid-clean drops from
   7-27x the deformation margin to ~0.2-0.5x = noise) while the full
   maskless ladder is preserved (4/5 per severity at p95). The static
   tail is therefore comparable across clips with different moving
   content at radius >= 81 px.
3. Severity monotonicity: sign detection is strong; rank correlation
   with severity is noisy (matters only if the reward must prefer
   "less deformed" over "deformed vs not").
4. F7 blinded real-video localization set (~20+20 clips, Jan labels):
   the only human-ground-truth link; unchanged and still required.
5. Composition: turn the three terms into one scalar with predeclared
   weights and a canary GRPO run with motion metering.

## Key scripts

- Generation: `tools/blenderproc/dataset/generate_dataset.py`
  (`--scene-version 2` = fixed renderer), verification
  `scripts/reward_v3/verify_scene_v2.py`.
- Background term: `scripts/reward_v3/geometry_background_calibration_eval.py`
  (+ `_report.py`); backbone caches via `geometry_backbone_bake.py`.
- Object terms: `scripts/reward_v3/object_region_strain.py`,
  `object_region_procrustes.py` (MASK_SOURCE=oracle|gmos),
  `static_route_tail.py` (maskless).
- Clip inspection: `scripts/reward_v3/clip_browser.py` (serve on :8791).
- Env overrides for dataset/caches: BP_DATASET, BP_GEOMETRY_ROOT,
  BP_CAL_ROOT.
