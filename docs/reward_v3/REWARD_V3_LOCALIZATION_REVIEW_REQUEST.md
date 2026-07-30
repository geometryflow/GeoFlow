# Reward v3: Maskless Localization — Review Request for Codex

Date: 2026-07-28. Author: Claude (with Jan).
Companion docs: `REWARD_V3_RESULTS.md` (full evidence, sections 1-10),
`REWARD_V3_EXECUTION_PLAN.md` (rules being followed),
`REWARD_V3_BLENDERPROC_HANDOFF.md` (dataset), `HANDOFF.md` (project state).
Scripts: `scripts/reward_v3/` (all resumable, sharded, documented).
Raw results: `artifacts/reward_v3/` (dev split only; locked holdout untouched).

## 1. Where the problem now stands (one paragraph)

The v3 deformation-reward problem is factored into three parts. (a)
FORMULATION: solved — long-horizon accumulated flow with local rigid
removal separates all benchmark families at 1 px given GT inputs. (b)
ESTIMATORS: sufficient — with production models (direct RAFT-Large @40
frames for correspondence; WAFT retains a useful smooth-error property;
DA3 geometry), the signal at the target location separates all families at
<= 4 px (measured with GT masks as an ANALYSIS LENS ONLY). (c) MASKLESS
LOCALIZATION: open and now measured to be the hard part — three
hand-crafted designs failed the 4 px video-level gate on the dev split.
This document asks for review of the failure analysis and of the two
proposed next steps.

## 2. Hard constraints

- Reward latency budget: the term must add <= ~1 s to the current
  ~2.4 s/video reward (GRPO training loop). Current ingredient costs:
  RAFT direct 0.04 s/pair, WAFT 0.11 s, batched Procrustes 0.012 s,
  strain ~0; DA3 already computed by the v2 reward.
- No GT anywhere in the shipped path. GT masks/geometry are used only for
  benchmark evaluation and (proposed) training supervision.
- Anti-hacking record must be preserved: motion neutrality (rho ~ 0 on
  real footage), corruption gaps (shuffle/morph/static), coverage floors
  on anything that can excuse content.
- Dev-split-only iteration; validation/family_holdout (twist)/
  locked_holdout untouched until a config is frozen.

## 3. The three failed maskless designs (with diagnostics)

Targets occupy 0.6-1.4% of the frame (deliberate stress case).

### 3a. Blended spatial tails (execution-plan 3A grid)
Full-frame patch tails (q in {5,10}%, alpha in {0.1,0.2}) over strain
(WAFT, RAFT) and Procrustes maps: ZERO families separate at 4 px; best
severity-monotonicity rho 0.14. Diagnosis: frame-wide tails are dominated
by legitimate scene structure — depth edges, occlusion boundaries, frame
borders — whose per-patch statistics exceed the target's signal
(target strain ~0.22 at 4 px vs abundant edge patches > 0.3).

### 3b. Physics fingerprints
- Cross-model consensus: pixelwise min(strain_WAFT, strain_RAFT) — the two
  models have different error structures, so consensus should suppress
  model-specific noise. Result: only uniform_scale@16 px survives.
- Horizon growth: clamp(consensus@40 - consensus@8, 0) — deformation
  scales with horizon, static noise should not. Result: same.
Diagnosis: shared-error structure (both models err at the same depth
edges/occlusions) defeats consensus; growth is contaminated because
long-horizon errors also grow with baseline.

### 3c. Propose-then-verify (region routing, two variants)
Propose = coherent blobs of long-horizon rigid residual (RAFT flow vs
DA3 rigid prediction, threshold 2x median, box-coherence, min area);
verify = per-region consensus strain (variant 2: interior-only after
7-px erosion to remove the boundary ring, which has huge strain for rigid
and deforming motion alike). Results: proposals fire on 100% of control
sequences (DA3 rigid-prediction error at k=40 produces qualifying blobs
everywhere); top-region-by-strain selects error clutter above the true
target; video scores non-monotonic in severity (bend: 0.30 at 1 px,
0.12 at 16 px). Diagnosis: REGION SELECTION REQUIRES THE SAME
DISCRIMINATION WE ARE TRYING TO COMPUTE — thresholds on residual/strain
cannot bootstrap localization out of DA3 clutter whose local statistics
match or exceed the target's.

## 4. What the masked analyses prove (the reason for hope)

With GT support as an oracle for WHERE to look (never in any shipped
path), the same production-estimator maps separate:
- bend/bulge/uniform_scale at 1 px (strain of direct WAFT flow;
  Procrustes on RAFT+DA3),
- moving_bend at 4 px (strain of direct RAFT flow),
- wall_bend at 4 px (Procrustes on RoMa+DA3).
So the FEATURES carry the signal; the missing piece is exclusively the
spatial decision boundary.

## 5. Proposed next steps (for review)

### Option A — real-video reality check (hours; do first)
The 0.6-1.4% target support is a localization stress case. Real
generation artifacts (simmering appliances, warping architecture) span
far larger regions. Run the consensus-strain / residual maps on the
existing real-video probe assets (confirmed simmering exemplars +
matched controls + DL3DV real footage + corruption probes) and check
whether the SIMPLE maskless statistics separate there. If yes, the
benchmark gap does not bind in practice and the learned head becomes
refinement, not prerequisite.

### Option B — learned localization head (days)
Small segmentation head (e.g., few-layer U-Net) over the PHYSICS MAPS
(consensus strain, rigid residual, Procrustes residual — 3 interpretable
channels; deliberately NOT raw RGB) trained on the benchmark's dense GT
deformation masks, dev split only. F8 shortcut controls from the earlier
review apply (same-pipeline negatives, motion-matched classes, held-out
corruption family = twist, evaluation on untouched real failures).
Output: per-region deformation probability -> region-weighted term.
Known risks to review: synthetic-to-real transfer of the physics-map
distributions; Goodhartability of a learned term inside the reward
(weight cap + monitoring proposed); does supervision on 6 deformation
families generalize (twist holdout is the test)?

## 6. Questions for Codex

1. Is there a hand-crafted selector family we have NOT tried that
   plausibly beats DA3 clutter? (e.g., epipolar-line consistency per
   region; temporal persistence across MULTIPLE anchor windows — we
   tested persistence across horizons at one anchor only; bidirectional
   long-baseline agreement RAFT(fwd) vs RAFT(bwd)?)
2. For Option B: is the 3-channel physics-map input the right substrate,
   or should the head see cheap extra channels (depth gradients, flow
   divergence, DA3 confidence)? How would you prevent the head from
   keying on renderer-specific statistics (benchmark is one renderer)?
3. Is the video-level gate itself right? Alternative: per-REGION reward
   deltas fed into GRPO as localized advantages (finer credit
   assignment) — does that change the aggregation requirements?
4. Given the latency budget, is there an argument for shipping the
   moving-content-only subset (proposals restricted to high-residual
   regions >> clutter, i.e. clearly-moving objects, where verify DID have
   signal before the boundary-ring issue) as a v3.0, deferring static
   deformation to v3.1?
5. Any flaw in the "features proven, boundary missing" reading of the
   masked-vs-maskless gap?

## 7. Requested response format

Per finding/question: position, reasoning, decision recommendation, and
the smallest experiment that would resolve disagreements (inputs,
metric, acceptance threshold, stop condition). The dev split may be used
freely; validation/family/locked holdouts may not.
