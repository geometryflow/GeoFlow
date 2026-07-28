# Reward v3 BlenderProc Evaluation Report (Steps 2-5)

Date: 2026-07-28. Config: current reward (occ+dyn+long on, motion floor off),
dev split only, 560 scorings (140 seqs x strides 1/2/4/8) + 65-sequence
oracle ablation (A: DA3+WAFT, B: GT-geo+WAFT, C: DA3+GT-flow, D: all-GT).
Conventions verified exactly (clean scene EPE = 0.000): camera_poses =
cam2world/OpenGL; forward_flow standard.

## Q1: Does the current scalar reward rank deformation severity?
NO. Deformation-minus-matched-control score gaps are within ±0.005 at every
severity (1-16 px) and every stride; ~half are positive. Stride effects on
controls alone (-0.098 -> -0.13) are 6x larger than any deformation effect.

## Q2: Do local maps contain a signal hidden by mean aggregation?
PARTIALLY, but not usably at the training operating point:
- inside-target epe_norm rises monotonically with severity x stride
  (bend 16px: 0.035@s1 -> 0.130@s8; moving_bend: 0.067 -> 0.282), the
  temporal-integration signature (per-pair increment = severity/frames
  ~ 0.2 px @ s1).
- BUT localization vs background is NEGATIVE for static families at s1-s2
  (scene borders/texture noise dominate), only turns positive at s8/16px,
  never at 4px, and never for wall_bend. A spatial tail on these maps
  would harvest background noise, not deformation (3A gate fails).

## Q3: Does dynamic masking erase moving_bend?
- At s1-s2 (training operating point): NO — erasure <= 1%; the flow-vs-rigid
  residual never reaches the 0.25 blob threshold.
- At s8: YES — 30-49% of the target is erased. Any long-horizon residual
  variant must exempt or restructure the dyn mask.

## Q4: Which estimator is the limiting component?
NEITHER — the formulation is. Oracle findings:
- GT depth/pose (B,D) improves the inside epe gap only ~2x (to +0.017 @16px),
  still ~100x below scalar visibility after spatial dilution (target = 0.6-1.4%
  of image).
- GT flow makes the DINO term BLINDER (C,D): full flow explains the
  deformation, so appearance-under-flow is near-perfect inside deforming
  regions. Structural: deformation is flow-explainable.
- The depth term is structurally insensitive to lateral deformation of
  smooth surfaces under GT depth (gaps +0.001); its apparent response under
  DA3 is estimator artifact.
- Scalar mean_R gaps are ZERO under all four variants including all-GT.

## Q5: Which single next mechanism is justified?
Decision rule case 3 (neither estimated nor oracle residual maps usably
distinguish deformation at shipping severities): proceed to **Phase 4,
fixed-track shape preservation**, which integrates the FULL trajectory
displacement (16 px total instead of 0.2 px/frame increments) and normalizes
per-point instead of against scene-wide estimator noise. Prerequisite per
the execution plan: the D4RT substrate sensitivity gate on this benchmark
(stop if 8 px deformation under stride-4 camera motion is not exposed).

Runtime for planning: full dev sweep ~9 min on 8 GPUs (~7 GB/worker);
oracle sweep ~2 min.
