# U3 Proposal: Scene-Grouped Low-Capacity Region Ranker

Date: 2026-07-28. Author: Claude. Status: DRAFT FOR CODEX REVIEW — nothing
here is frozen until the review converges; the experiment will not start
before that. This is step 6 of the unified order from
REWARD_V3_DENSE_GT_RESPONSE.md (step 3 closed; step 4/F7 is a parallel
Jan-item).

## 1. Context: what just happened and what this must answer

The predeclared Q1 hand-crafted region experiment ran once and failed 0/5
families (REWARD_V3_RESULTS.md sections 13-14, gate_report.json). The
failure shape matters more than the failure:

- Per-channel signal is REAL but weak: ranking regions of deformation
  sequences by a single control-normalized channel gives AUPRC 1.4-1.7x
  prevalence (sampson 1.7x, strain 1.7x, procrustes 1.4x; tau = 1 px).
- The killer is nuisance, not absence of signal: on CONTROL sequences,
  10-21% of regions per channel sit above 3 sigma under control-learned
  robust normalization (scale-64 sampson: p99 = 48 sigma, max 340). The
  heavy tail lives at small scales, image borders, motion/depth edges —
  including on fully static `clean` scenes.
- A fixed unweighted combination does not amplify signal (1.2-2.5x).

This is precisely the regime the Codex Q2 answer predicted, and U3 is the
experiment that answer specified: does a LOW-CAPACITY learned combination
that sees both signal and nuisance covariates separate deformation regions
from clutter, under scene transfer? A pass unlocks (in order) the
domain-randomized corpus and only then any higher-capacity head; a fail
closes region-level localization from these estimators entirely.

## 2. Data

- 140 development sequences (5 scenes x (5 families x 5 severities + 3
  controls)); twist reserved for family transfer; locked holdout untouched.
- Regions: the SAME fixed 452 multiscale windows per anchor (scales
  64/128/256), anchors {0, 20, 39}, as Q1 — the proposal generator stays
  label-independent and identical for every sequence.
- Labels: D1 dense pairwise GT (six-gate-validated at all three anchors,
  schema v2): region positive at tau if >= 100 px inside the window have
  pairwise non-rigid change >= tau. Primary tau = 1 px; 0.5/2 reported.
  Pooled prevalence at tau=1: 3.5%; positives by severity (count): sev 1: 0,
  sev 2: 1042, sev 4: 1523, sev 8: 1622, sev 16: 1738. Severity 1 has no
  positives at tau=1 by label arithmetic (pairwise increment ~0.6 px) and
  is therefore excluded from gates (reported separately at tau=0.5).

## 3. Feature vector per (region, anchor) — Q2 channel list

Existing from the Q1 run (reused verbatim): per horizon k in {8, 20, 40}:
1-3. held-out Sampson error, RAFT strain p90, Procrustes residual p90.

New channels (one extended GT-free feature pass, same writer discipline):
4.  WAFT strain p90 per horizon (the v2 incumbent flow — its errors are
    SMOOTH where RAFT's are edgy; the pair is complementary evidence).
5.  |RAFT strain - WAFT strain| p90 per horizon (disagreement, not min).
6.  RAFT-vs-rigid residual p90 per horizon (DA3 depth + relative pose
    rigid prediction vs observed RAFT flow).
7.  Cycle-error median and valid-fraction per horizon (nuisance).
8.  DA3 depth-gradient magnitude p90 at the anchor frame (nuisance).
9.  DA3 confidence mean at the anchor frame if exposed by the API,
    else dropped (will confirm before freezing).
10. Observed RAFT flow magnitude median per horizon (nuisance).
11. Rigid-predicted flow magnitude median per horizon (nuisance).
12. Distance of window center to nearest image border, in px (nuisance).
13. Window scale as a categorical (one-hot, 3 levels).
14. Horizon slopes of channels 1-3 (least-squares over k; from Q1 run).

Roughly 40 scalar features per region-anchor. NO raw RGB, NO GT anywhere.

## 4. Normalization (per Q2: per-video robust)

Each continuous channel is normalized PER VIDEO: z = (x - median_video) /
(1.4826 * MAD_video + eps), medians over all 3 x 452 region-anchors of
that sequence. This is shippable at inference (no control set needed at
deployment) and removes per-scene scale offsets. Raw values are also
retained; whether the model sees raw, per-video z, or both is a reviewer
question (Q-A below).

## 5. Models (capacity ladder, both predeclared)

- M1: L2-regularized logistic regression, class-balanced.
- M2: one-hidden-layer MLP (16 units, ReLU, dropout 0.2), class-balanced
  focal loss; early stopping on inner-validation AP.
Nothing larger. If M1 ~ M2, the linear answer stands (Codex F7 framing:
this tests linear/shallow separability under one region representation,
not "localization is impossible").

## 6. Protocol (leakage discipline)

- Outer: leave-one-scene-out over the 5 dev scenes (5 folds). All model
  selection (C, epochs, focal gamma) via inner split of the 4 training
  scenes only. Per-video normalization is inherently in-fold.
- Training set: regions from deformation AND control sequences of the 4
  training scenes (controls supply hard negatives). Test: all regions of
  the held-out scene.
- Overlapping windows share pixels WITHIN a sequence; folds split by
  scene, so no train/test leakage. Within-training redundancy is handled
  by class-balanced weighting only.
- Runs once per model per fold; no post-hoc feature pruning after seeing
  test folds (ablations, if any, are predeclared in section 8).

## 7. Gates (DRAFT — to be frozen after review)

Pooling held-out-scene predictions across the 5 folds:
1. Per-family AUPRC at tau=1 >= 5x prevalence (same bar the hand-crafted
   rule missed; matched-control regions pooled as negatives).
2. Top-5 target rank: any of the top-5 scored regions per sequence is
   label-positive; scene passes at >= 3/5 severities (sev 2-16); family
   gate >= 4/5 scenes.
3. Control FPR: operating threshold fixed INSIDE each training fold at
   99.5th percentile of training-control region scores; gate: <= 1 of 15
   held-out control sequences fires (max-region score above threshold).
4. Fold stability (Q2): per-fold AUPRC min/max ratio >= 0.5 for every
   family that passes gate 1 — unstable-across-folds = unstable design.
Diagnostics (reported, not gated): per-severity AUPRC, tau=0.5/2 curves,
mass_recall of top-5 regions, M1-vs-M2 gap, per-channel logistic weights.

## 8. Predeclared ablations (run only if the main run passes gates)

A1: drop nuisance channels (7-13) — quantifies whether nuisance
visibility, not capacity, is what beats the fixed rule.
A2: drop Sampson — is epipolar evidence load-bearing?
A3: single-anchor (39 only) — is multi-anchor evidence load-bearing?

## 9. Interpretation contract

- PASS: region-level separability exists under scene transfer within this
  renderer. It does NOT yet license shipping: next are the
  domain-randomized corpus (renderer/scene generalization) and the F7
  blinded real-video set, in that order, before any reward integration.
- FAIL: region-level localization from these estimators is closed with
  both hand-crafted and low-capacity learned combiners; the fallback is
  the video-level reward as committed (v2 fixes) and the F2 decision
  (render dense-displacement supervision for a pixel head) goes to Jan as
  an explicit cost/benefit item rather than a default next step.
- Twist (family holdout) is scored EXACTLY ONCE with the final frozen
  model per outcome, as a transfer report line, not a selection signal.

## 10. Compute

Extended feature pass ~1 GPU-hour on 8 GPUs (reuses the Q1 harness);
training/eval is CPU-minutes. No new rendering required.

## Questions for Codex

Q-A: Feature representation — raw, per-video z, or both concatenated?
Both doubles dimension (~80) against ~9k positives; my lean is per-video
z only, raw reserved for a predeclared ablation.
Q-B: Should scale/anchor enter as features at all, or should we fit one
model PER SCALE (3 models, max-fused at sequence level) to stop the
scale-64 nuisance tail from dominating the shared decision boundary?
Q-C: Is the paired positive/control loss you suggested (matched
deformation/control sequence pairs from the same scene) worth the
complexity for M1/M2, or is class-balanced weighting sufficient at this
capacity? A concrete formulation would help if you think it matters.
Q-D: Is the in-fold 99.5th-percentile operating point for gate 3
acceptable, or do you see a leak/miscalibration path there?
Q-E: Any cheap nuisance channel missing from section 3 that you would
expect to be load-bearing (e.g. per-region RAFT forward-backward
asymmetry direction, texture energy, DA3 depth variance)?
Q-F: Should the AUPRC bar stay at 5x prevalence for a learned method, or
be raised (the hand-crafted bar was set for a fixed rule)?
Q-G: Gate 4's stability ratio (0.5) is a guess — better number or better
statistic?
