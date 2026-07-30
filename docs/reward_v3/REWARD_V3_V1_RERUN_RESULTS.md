# Upright v1 rerun: MonST3R background calibration table

Date: 2026-07-30. Dataset: blenderproc_dataset_v1 (scene v2 generator:
upright, closed textured room, 128spp+denoiser; 8 scenes, same
split structure as v0; GT verified exact). Same frozen protocol, eval
code, and gates as the v0 run (env-overridden paths only).

## Headline

Every variant still fails the frozen gate — but for the OPPOSITE reason,
and the result closes the whole-frame question for good.

Absolute numbers (structure cue, medians):

| | v0 raw | v1 raw | change |
| --- | ---: | ---: | ---: |
| rigid nuisance | 0.0060 / 0.0104 | 0.00054 / 0.00046 | 11-23x lower |
| moving drift | 0.0019 / 0.0023 | 0.00010 / 0.00008 | ~20x lower |
| static deformation margin | 0.0060 / 0.0076 | 0.00012 / 0.00016 | ~50x lower |

(100 / 300 variants.) PnP inliers 56% -> 99.96%; fitted depth scales
0.96 -> 1.0003; per-scene rigid penalty spread [-0.001, 0.016] ->
[0.00003, 0.0008].

## Interpretation

1. On upright, textured, low-noise data the MonST3R+UFM geometry becomes
   uniformly excellent: nuisance drops by an order of magnitude and the
   per-scene spread nearly vanishes. Dataset pathology — not estimator
   capability — dominated every v0-era estimator conclusion. v0-derived
   verdicts (backbone ratios, noise floors, calibration effects) are
   retired; they measured the dataset.
2. The static-bend margin collapsed even faster (~50x) than the
   nuisance, so the margin-normalized ratios LOOK worse (4-7x). This
   confirms the earlier diagnosis exactly: the whole-frame background
   margin always was contamination signal. With good geometry the
   background is genuinely invariant to the object's deformation — as it
   should be — so a whole-frame background score cannot carry the
   deformation ladder EVEN IN PRINCIPLE. That framing is now formally
   dead, independent of estimator quality.
3. What remains true and useful: the calibrated background term is now a
   very low-nuisance consistency check (absolute rigid penalty ~0.0005,
   moving drift ~0.00003-0.0001 after pnp+scale, PnP 100% success at
   0.01 s/pair), i.e. the "background consistency with minimal motion
   tax" component wanted for GRPO relative use.
4. The deformation ladder must be scored OBJECT-LOCALLY. Next
   measurement: object-region structure score on v1 (static-probe ladder
   + the moving_bend-vs-rigid relative test that was at/below chance on
   v0) — with flow EPE now ~0.3 px and depth error ~0.3%, severity 1-2
   increments are above the estimator noise floor for the first time.

## Artifacts

- artifacts/reward_v3/geometry_background_calibration_v1/
  background_calibration_report.{json,md} + per-sequence rows
- artifacts/reward_v3/geometry_backbones_v1/ (MonST3R caches, 110 seqs)
- artifacts/reward_v3/blenderproc_dataset_v1/ (96 sequences, manifest)

## Object-region measurements on v1 (2026-07-30, oracle masks)

GeCo structure cue inside the object region: NaN on moving objects (its
camera-rigid occlusion logic excludes moving pixels by construction) and
survivorship-biased on large static deformation — wrong instrument for
the object term; the deformation formulation must be flow-based.

RAFT strain p90 (k=40, translation-invariant) inside the eroded oracle
mask — the decisive test that was AT/BELOW CHANCE on v0:

- MIXED motion-matched relative test (moving_bend vs rigid_translate,
  same scene): 5/5, 4/5, 5/5, 4/5, 5/5 correct at 1/2/4/8/16 px —
  23/25, detection down to 1 px nominal severity. First positive
  deformation-detection result under production-style estimators.
- Motion tax remains huge in absolute terms (rigid-clean = +0.132 =
  27x the 4 px increment): the object term is only usable in
  motion-matched/paired comparisons (the GRPO group setting) or with the
  dynamic-region formulation's motion normalization — never as an
  absolute penalty (anti-motion hazard).
- STATIC in-place ladder is NOT carried by p90 strain (rho ~0; only
  16 px separates 5/5): smooth low-magnitude in-place deformation
  produces tiny flow gradients. Known-good candidate for this rung from
  the GT formulation study: local 3D Procrustes residual — next
  measurement, on v1 with DA3 lift (depth err now 0.3%).

Scripts: scripts/reward_v3/object_region_{eval,strain}.py; rows under
artifacts/reward_v3/object_region_v1/.

## Procrustes object-region rung (2026-07-30)

Local 3D Procrustes p90 (DA3 lift + RAFT, k=40) inside the eroded oracle
mask, v1:
- STATIC in-place ladder (bend - clean): positive 4/5, 5/5, 4/5, 4/5,
  5/5 at 1/2/4/8/16 px (22/25), positive median margins at EVERY
  severity including 1 px. The rung strain missed is carried.
- MIXED moving case: at chance (2-3/5) — noisy on moving objects; that
  case is strain's (23/25).
- Motion tax ~11x the static margin: paired/motion-matched use only.

OBJECT-TERM CONCLUSION: two complementary channels, both proven at 1 px
under production estimators on upright data with oracle masks:
strain -> moving deformation; Procrustes -> static in-place deformation.
Remaining gates before any integration: severity monotonicity (sign
detection is strong, rho is noisy), mask source (GMOS-S vs oracle), F6
latency, and the real-video F7 set.

## Non-GT masks: GMOS-S on v1 (2026-07-30)

GMOS-S (Pi3+SAM2, prob>=0.5, stride 2) run on the 60 dev sequences;
object-term probes rerun with GMOS masks at frame 39.

- MOVING case: GMOS-S finds the object in 30/30 moving sequences, and
  the strain relative test is IDENTICAL to oracle: 5/5, 4/5, 5/5, 4/5,
  5/5 (23/25) down to 1 px. The moving-deformation path is production-
  viable end to end (GMOS-S region -> RAFT strain, motion-matched use).
- STATIC in-place case: GMOS-S fires on 0/30 static sequences (bend and
  clean alike) — a motion segmenter does not see in-place deformation.
  The Procrustes rung is MASK-BLOCKED, not score-blocked: its 22/25
  oracle result stands, but production needs a non-motion region source
  (appearance proposals / SAM2 regions, or tail statistics over the
  routed static region). That is the single remaining open problem of
  the object term.
Scripts: MASK_SOURCE=gmos in object_region_{strain,procrustes}.py;
masks under artifacts/reward_v3/motion_masks_v1/.

## Maskless static-route tail (2026-07-30) — Jan's framing, confirmed

"If the object does not move it IS the static route" — measured:
windowed Procrustes over the full static route (GMOS-excluded where it
fires, otherwise maskless), tail statistics, v1:

- STATIC in-place ladder WITHOUT ANY MASK: bend beats clean 20/25 (p95),
  21/25 (p98) down to 1 px severity. The v0 maskless-tails negative is
  REVERSED on clean upright data: no localization needed for in-place
  deformation; the tail of the static-route window distribution carries
  the rung.
- Remaining wrinkle: videos CONTAINING a moving object leak into the
  static-route tail even after GMOS exclusion + 15 px dilation
  (rigid-clean = +0.015 at p98, 10-100x the bend margins; moving_bend
  background matches rigid, i.e. pure leakage not deformation). So the
  static-route tail is comparable across videos with MATCHED moving
  content (the GRPO group case), or needs a wider exclusion band /
  boundary-window rejection before cross-content use.

Object term status: moving path production-ready (GMOS+strain, 23/25);
static path production-ready under matched-content comparison
(maskless tail, 20-21/25); localization no longer required anywhere.
Script: scripts/reward_v3/static_route_tail.py.

## Leakage-band sweep (2026-07-30): static tail fixed at radius ~81 px

Exclusion-radius sweep around GMOS regions (15/41/81/121 px), static-route
Procrustes tail on v1: rigid-clean leak falls 7.4x -> 2.0x -> 0.5x -> 1.0x
of the bend@4px margin at p95 (26.5x -> 0.2x at p98). At r=81-121 the leak
is at noise level with the full maskless ladder intact (4/5 per severity at
p95; 3-5/5 at p98). Adopted: dilate GMOS exclusion by >= 81 px for the
static-tail term; cross-content comparability restored.
Script: static_route_tail.py (sweep mode, tailsweep_shard*.jsonl).
