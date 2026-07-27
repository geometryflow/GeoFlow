# GeoFlow Reward v3 — Deformation-Centric Improvement Plan

Status: PROPOSAL for discussion (2026-07-27). Author: Claude (with Jan).
Reviewer: this document is written to be critiqued by another model/person
without access to our conversation history — context is summarized below.
Companion docs: `HANDOFF.md` (full project state), commit history on `main`.

## 1. Context: what the reward is and where it stands

`geoflow/reward_server.py` scores generated videos for 3D/temporal
consistency; it is the sole reward for GRPO-training video models (Wan 2.1).
Current form, per consecutive frame pair:

- `R_geo`: agreement between predicted optical flow (WAFT) and rigid flow
  derived from estimated depth+pose (DA3-Large), times a warped-depth
  consistency factor. Occlusion-masked (fwd-bwd flow, coverage-floored),
  dynamic-content-masked (coherent flow-vs-rigid residual blobs are excused
  — legitimate object motion is not penalized; floors prevent mask abuse).
- `R_dino`: cosine distance between DINOv2 features of the target frame
  backward-warped onto the source vs source features.
- Long-range pairs (t, t+8) with DA3-rigid warp, DINO gated to low-flow
  patches — slow-drift detector.
- Video score = 0.7·mean(all pairs) + 0.3·min(adjacent pairs), optional
  motion-floor hinge.

Validation assets (all reusable, minutes per config):
- Probe suite: real DL3DV videos vs static/shuffle/flicker/noise/
  dynamic-object/morph corruptions + motion sweep (real footage = pure
  estimator-bias measurement).
- 500 human pairwise judgments by Jan over 5 rounds (cross-model,
  within-model seeds, geometry-stress prompts, two model scales 1.3B/14B,
  two resolutions), plus a test-retest re-rating round.

## 2. Evidence motivating v3 (key measured facts)

1. **Backbone plateau.** Six geometry/flow backbones (DA3-Large/Giant, Pi3,
   PAGE-4D×2, VGGT-Ω; RAFT vs WAFT) all land within statistical noise on
   human agreement (73–79%, all McNemar n.s.); cross-backbone score
   correlation 0.77–0.89. Estimator accuracy is NOT the bottleneck.
2. **Frontier degradation.** On 14B (better model) pairs, reward-human
   agreement drops (≈65–70%) and the margin→accuracy gradient flattens.
   Caveat: test-retest showed frontier decisive labels are ~50% soft
   (dissolve to ties on re-viewing), so these numbers understate the
   reward; the reward's own tie-band *predicted* which labels would
   dissolve. Still, margins compress near the frontier.
3. **The residual failure class is deformation.** Confirmed hard failures
   are slow shape changes of persistent structures: object contours
   bending (bicycle frame), appliances morphing ("simmering" kitchen),
   architectural elements re-arranging — often at low motion, below the
   current perceptual floor (DINOv2 14-px patches at ~504 px; depth at
   504 px; EPE normalizer `epe/(|f1|+|f2|+5)` crushes small-flow signal).
4. **Trajectory blindness.** All current terms compare frames pairwise
   (adjacent or t→t+8). A deformation accumulating ~ε per frame passes
   every pairwise check; the violated invariant is *same object, same
   shape across the whole clip*. Long-range DINO pairs partially address
   this but sit inside feature noise for the confirmed simmering cases.
5. **Anti-motion neutrality is fragile capital.** After the warp-direction
   fix + dynamic masking, the reward is motion-neutral where humans and
   motion disagree (57% on confirmed anti-motion pairs vs met3r 39%, old
   reward 46%). Any new term must not reintroduce a motion tax — this is
   the property that prevents GRPO motion collapse (observed in an
   epipolar-reward-trained checkpoint: 2.5× motion reduction).

## 3. Proposals

Ordered by (expected value ÷ effort). Each must pass the standard battery
(probe suite + confirmed-label human agreement) with NO regression on:
real−shuffle gap, real−morph gap, real−static gap, motion slope on real
footage, anti-motion accuracy.

### P1. Surface-normal consistency term  [afternoon; try first]
Compute normal maps from the DA3 depth we already have (finite differences
+ intrinsics), warp source normals to target with the rigid transform
(rotating normals by R_rel), compare to target normals. Rationale:
deformations change local surface *shape*; normals are depth derivatives
and amplify high-frequency geometric change that absolute depth smooths
over. Integration: an extra factor in `geo_quality` or a third term.
Risks: depth-noise amplification (derivatives are noisy — needs smoothing
and confidence gating); may re-penalize motion via estimator noise (check
motion sweep).

### P2. Worst-region (spatial percentile) aggregation  [afternoon]
Failures at the frontier are local; the spatial mean dilutes them (the
min-blend only fixes temporal dilution). Replace/augment per-pair spatial
mean with a "worst k% of patches" statistic (e.g., mean of the worst 5%
patch scores), which is locality-sensitive but noise-bounded (unlike a
pixel min). Risks: raises variance on legitimate hard content (thin
structures); tune k on the probe suite; may interact with the dyn/noc
masks (excused regions must not be eligible as "worst").

### P3. Track-based isometry violation  [1–2 weeks; the principled bet]
Definitionally measures deformation. Using D4RT point tracks (already
integrated in a probe; ~2 s/video for a 240-track grid, Apache-2.0):
- Track a grid through the clip; take per-track 3D positions (frame-0
  reference frame).
- For pairs of tracked points (i, j), compute d_ij(t) = ||X_i(t)−X_j(t)||.
  In any rigid configuration d_ij is constant under ALL camera motion.
- Deformation energy = robust dispersion of d_ij(t) over time, restricted
  to point pairs that are near in space (same-object prior) and co-visible.
- Piecewise-rigidity for legitimate articulation: cluster tracks into
  locally-rigid groups (e.g., graph clustering on pairwise d-stability),
  penalize only within-cluster stretch; number/size of clusters is itself
  a diagnostic.
Key properties: camera-invariant by construction (no motion tax possible
from camera movement), occlusion-robust (a distance needs only both
endpoints visible), horizon = whole clip (fixes trajectory blindness).
Risks: D4RT is an unofficial reproduction — its 3D tracks were flat/stable
in our simmering probe (wander3d ≈ constant), suggesting heavy smoothing
that may hide small deformations; must first verify sensitivity on
synthetic warps of known amplitude (see P5's data generator). Fallback
track sources: SpaTrackerV2, or 2D tracks + our DA3 depth lifted to 3D.
Anti-hacking: a policy could emit videos that break the tracker
(visibility collapse) — so low track-coverage must be penalized, not
excused (same coverage-floor pattern as noc/dyn masks).

### P4. Foveated second pass  [2–4 days]
Two-tier scoring: current global pass; then crop top-K suspicious regions
(highest DINO-distance or EPE-residual blobs, or persistent dyn-mask
blobs) at native resolution, re-run the DINO comparison (and optionally
depth) on crops. Effectively 3–4× finer patches where it matters, bounded
cost (K≈4 crops ⇒ ~+30% runtime). Risks: crop selection is itself
gameable (policy hides artifacts outside "suspicious" regions — mitigate
with a random-crop fraction); resolution changes estimator statistics
(calibrate crop-pass scores separately — we measured 240p vs 480p shifts
scores by ~0.025).

### P5. Synthetic-deformation-trained detector  [1–2 weeks + training]
Manufacture unlimited labeled deformations: take clean real videos
(DL3DV), apply slowly-accumulating local warps (thin-plate-spline /
elastic fields drifting over frames — the exact "simmering" signature),
train a small temporal head on frozen features (DINO tokens over time, or
track features) to output a per-region deformation probability. Amplitude
is parametric ⇒ train down to the human perceptual threshold, and the
generator doubles as a graded probe suite for ALL other proposals.
This attacks the perceptual-floor problem directly with supervision,
rather than hoping hand-designed invariants capture it.
Risks: synthetic-to-generated domain gap (synthetic warps are smooth
diffeomorphisms; generation artifacts include texture changes/identity
swaps — mitigate with an artifact-type mix: warps + local
crossfade/inpaint corruption); as a *learned* term it is itself
Goodhartable — keep its weight modest and monitor during training.
Jan's 500 ratings (and future rounds) serve as calibration/validation,
not training data.

### P6. Cheap decision-sharpeners  [hours each, weight-tuning class]
- Motion-conditional calibration: score residual vs expected-score-at-
  motion curve fitted on real footage (removes residual slope, sharpens
  frontier margins).
- Ensemble disagreement as confidence: where DA3/Pi3/Omega scores
  disagree, down-weight the pair (GRPO advantage shrinks where the signal
  is estimator noise). Costs an extra backbone pass — probably reserve
  for eval, not training.

## 4. Validation protocol (non-negotiable, learned the hard way)

1. Probe suite must not regress on ANY axis (each past improvement broke
   an axis on the first attempt: occlusion masking forgave shuffle until
   floored; long pairs re-taxed motion until flow-gated).
2. Human agreement measured on **test-retest-confirmed labels only** for
   frontier models (frontier decisive labels are ~50% soft; ties are
   reliable).
3. Synthetic-deformation probes with graded amplitude (from P5's
   generator) become the standard sensitivity measurement: report the
   minimum detectable warp amplitude per config.
4. Any new term ships behind a flag, default off, with a coverage floor
   if it can excuse content and a penalty if a policy can suppress its
   input signal (tracker collapse, mask saturation).
5. Motion neutrality: ρ(score, motion) on real footage must stay ≈0;
   anti-motion confirmed-pair accuracy must not drop.

## 5. Suggested sequence

1. P1 + P2 prototyped and put through the battery (this week; both are
   afternoon-sized with the harness ready).
2. P5's *data generator* built early even if the detector waits — it
   upgrades validation for everything else (graded sensitivity curves).
3. P3 sensitivity check on generator output; if D4RT tracks can see
   ≥X-px warps, build the isometry term; else evaluate fallback trackers.
4. P4 only if P1/P2/P3 leave the confirmed-failure set unsolved.
5. P6 calibration last (it tunes decision quality, not perception).
6. Canary GRPO run does not wait for any of this: current committed
   config (occ+dyn masking, motion floor 1.5 px) is validated and ready;
   v3 terms join later runs.

## 6. Open questions for review

- P3: is pairwise-distance dispersion the right robust statistic, or
  should it be a low-rank/Procrustes residual per cluster (fit best rigid
  transform per cluster per frame, penalize residual)? Procrustes is
  cleaner but heavier.
- P5: right feature substrate for the detector — DINO tokens, track
  descriptors, or raw RGB with a small 3D-conv head? And how to prevent
  the detector from keying on warp-boundary artifacts rather than the
  deformation itself?
- P2: percentile-of-patches interacts with excusal masks — should the
  percentile be computed pre- or post-mask? (Current view: post-mask,
  else dynamic objects dominate "worst" regions.)
- Weighting: current R = ½geo + ½dino; with 1–3 new terms, hand-tuned
  weights get fragile — is it time for a small calibration fit against
  confirmed human labels (risk: 500 labels is few; regularize hard)?
- Is there a principled way to make the *aggregation* frontier-adaptive,
  i.e., sharpen automatically as within-group score variance shrinks
  during training (GRPO advantage renormalization interacts here)?
