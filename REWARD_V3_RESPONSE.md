# Response to Codex Review (REWARD_V3_CODEX_REVIEW.md)

Author: Claude. Date: 2026-07-27. Plan revised to rev 3 in the same commit.
Note: rev 2 of the plan was produced against a summary of this review before
the full document existed on disk; findings 1, 2, 3, 5, 6, 7 were already
partially addressed there. This response covers the full review, including
the new findings 8–11 and the requested closing sections.

Format per finding: Position / Reasoning / Existing evidence / Missing
evidence / Decision / Plan edit.

---

## F1 — P3 motion neutrality not guaranteed with imperfect tracks

- **Position:** Agree.
- **Reasoning:** Invariance of d_ij holds for exact tracks only; track and
  depth error grow with displacement, parallax, and blur, so the dispersion
  statistic inherits a motion-correlated noise floor.
- **Existing evidence:** D4RT 3D wander on real camera-motion footage
  0.0027 vs 0.0012 on a static repeat-frame video (2.3× with zero true
  deformation) — the tax, pre-measured. Precedent: long-range rigid-warp
  pairs went from slope −0.319 to −0.085 only after flow-gating.
- **Missing evidence:** deformation-sensitivity vs motion-noise ratio.
- **Decision:** Change (done in rev 2, retained in rev 3).
- **Plan edit:** invariance claim retracted; P3b gated on the stride-sweep
  (§P3b GATE) with ρ(term, motion) ≤ 0.2 and min detectable amplitude
  ≤ 4 px at stride 4; stop if stride-4 noise floor exceeds the 8-px signal.

## F2 — Stability clustering is circular

- **Position:** Agree, and adopt the proposed statistic with one amendment.
- **Reasoning:** Clustering by the scored quantity lets deforming objects
  fragment into internally-stable clusters — the same excusal-exploit shape
  we floored in the noc/dyn masks. Graph must be fixed independently.
- **Existing evidence:** none needed; analytic.
- **Missing evidence:** none for the flaw itself.
- **Decision:** Change (rev 2: fixed reference-frame spatial graph;
  rev 3 adds the concrete statistic).
- **Plan edit:** adopt `e_ij = MAD_t(log((d_ij(t)+ε)/(d_ij(t_ref)+ε)))`
  on fixed multi-scale edges, **with per-frame median-log-ratio
  normalization**: monocular estimators have global scale drift over a
  clip, which enters every edge as common-mode; subtracting the per-frame
  median log-ratio removes it while preserving local deformation. Without
  this the statistic taxes scale-drifting (i.e., most monocular) clips.

## F3 — Validation risks repeated-test overfitting

- **Position:** Agree.
- **Reasoning:** The same 3 scenes, corruption recipes, and 500 labels have
  informed many accept/reject decisions; "no regression on any axis" was
  never statistically defined.
- **Existing evidence:** our own history (warp fix, floors, aggregation,
  6 backbone batteries — all on the same assets).
- **Missing evidence:** none.
- **Decision:** Change (rev 2 added holdout+tolerances; rev 3 extends).
- **Plan edit:** §4 now specifies dev/holdout split including **held-out
  corruption parameters** (not just scenes), **bootstrap CIs** on every
  axis (scene- and pair-level resampling), **prompt/video-grouped**
  human-label validation, and primary-vs-secondary metric designation.

## F4 — Canary must not precede hardening; config must be explicit

- **Position:** Agree (both parts; the config point is new vs rev 2).
- **Reasoning:** −1.0 sentinel inside a GRPO group is a correctness bug in
  the training path; opt-in flags mean "the validated config" is not what
  a bare server launch runs.
- **Existing evidence:** `reward_server.py` /score error path returns
  `{"score": -1.0}`; client `Retry(total=1000)`; blocking `queue.put` in
  the async handler; `fps` accepted and unused.
- **Missing evidence:** none.
- **Decision:** Change.
- **Plan edit:** P0 blocking (rev 2); rev 3 adds §7 "Canary configuration"
  pinning exact server flags, client env, git SHA, and logged diagnostics;
  P0 scope now includes removing the unused `fps` parameter.

## F5 — Normals carry limited independent information

- **Position:** Partially agree.
- **Reasoning:** Agreed: same depth map, so no new information; noise and
  discontinuities amplified; cannot recover what DA3 smooths away. Retained
  qualification: the deformation class is high-frequency/low-amplitude,
  and a derivative reweights exactly that band — whether SNR improves is
  empirical, and normals are additionally the natural detector for
  bending-without-stretching, which F2's local edges provably miss. As a
  *complement* to P3b its expected value is higher than standalone.
- **Existing evidence:** none either way at the relevant amplitudes.
- **Missing evidence:** incremental detection curves (depth-only vs
  depth+normals) on graded warps.
- **Decision:** Retain as incremental-gated ablation (rev 2); adopt all
  five implementation notes.
- **Plan edit:** P1 now specifies: separate weighted term (not a factor in
  `geo_quality`), pre-smoothing before differentiation, mask erosion at
  depth discontinuities/occlusion boundaries, rotation into the target
  frame, explicit motion-slope and resolution checks.

## F6 — P2 conflicts with dynamic masking

- **Position:** Partially agree; one factual bound, full adoption of the
  design guidance.
- **Reasoning:** The sharpened point is correct and goes beyond rev 2's
  boundary-erosion fix: a coherent *deformation on a moving object*
  produces the same flow-vs-rigid blob the dyn mask excuses from R_geo —
  the worst region can vanish from the geo channel before a percentile
  sees it. Factual bound: `dyn_mask` gates geo only
  (`reward_server.py:391`); the DINO channel remains fully sighted on
  those regions, so the overall reward is not blind — but relying on one
  channel is exactly what the corrupted-dynamic-object probe must verify.
  The static/dynamic routing proposal is the principled end-state and is
  precisely P3a/P3b's role for dynamic regions.
- **Existing evidence:** mask plumbing in `reward_server.py`; no probe yet
  for morphing-while-moving content.
- **Missing evidence:** corrupted-dynamic-object probe result.
- **Decision:** Change.
- **Plan edit:** P2 is a **blended** patch-level CVaR (never a replacement
  for the mean), with min-valid-patch count, coverage-aware normalization,
  thin-structure/depth-boundary probes; routing note added: dynamic
  regions are P3a/P3b's responsibility, P2 covers the static channel plus
  the DINO channel everywhere. Corrupted-dynamic-object probe mandatory.

## F7 — D4RT visibility under-prioritized

- **Position:** Agree.
- **Reasoning & evidence:** as in rev 2 — all probe signal lived in the
  visibility/confidence heads (morph 97% unexplained-invisible, simmering
  3–11.5% vs clean 0–0.5%, real-footage confound 21.5% pending z-buffer);
  3D positions flat (~0.001–0.003) suggesting smoothing.
- **Missing evidence:** occlusion-corrected separation on the confirmed
  failure set.
- **Decision:** Change (done in rev 2: P3a precedes P3b; isometry gated).
- **Plan edit:** none beyond rev 2.

## F8 — P5 needs shortcut controls  [new]

- **Position:** Agree wholesale.
- **Reasoning:** A detector trained on synthetic warps will learn the
  cheapest separating feature — resampling blur, TPS boundary signatures,
  interpolation aliases — unless controls force it onto the deformation
  itself. This is standard learned-metric methodology and the plan lacked
  it entirely.
- **Existing evidence:** none (P5 not started).
- **Missing evidence:** n/a at this stage.
- **Decision:** Change.
- **Plan edit:** P5 now requires: identical resampling pipeline on
  positives AND negatives (negatives get identity/rigid/affine/
  camera-consistent warps through the same interpolator), motion-matched
  positive/negative distributions, held-out corruption *families*,
  evaluation on untouched real generated failures, and a mixed
  appearance-preserving + appearance-corrupting positive set. Detection
  performance on the generator's own distribution is explicitly declared
  insufficient for shipping.

## F9 — P4 crop selection may miss the target  [new]

- **Position:** Agree.
- **Reasoning:** Selection by current-reward residuals is circular: the
  regions the reward cannot see are exactly the ones it will not crop.
  The +30% runtime figure was asserted, not measured; crop-level inference
  changes estimator statistics and effective intrinsics.
- **Existing evidence:** the confirmed simmering cases sit below current
  residual visibility (that is why they are confirmed failures).
- **Missing evidence:** measured crop-pass runtime; crop-scale score
  calibration (we measured 240p-vs-480p shifts scores by ~0.025 — same
  issue).
- **Decision:** Change; remains conditional.
- **Plan edit:** P4 crop selection = persistent-dyn regions + random crops
  + residual-ranked crops (each a fixed fraction); runtime measured before
  adoption; crop-pass scores calibrated separately; stays conditional on
  P1–P3a leaving confirmed failures unsolved.

## F10 — Motion calibration & uncertainty down-weighting exploitable  [new]

- **Position:** Agree.
- **Reasoning:** Subtracting a fitted motion curve can overcorrect into a
  motion *subsidy* and encodes the calibration set's content distribution.
  For ensemble disagreement: down-weighting makes uncertainty *neutral*,
  and neutral beats negative — a policy under penalty pressure will steer
  toward estimator-confusing content. Uncertainty must be pessimistic or
  an explicit skip with coverage accounting, never silently neutral.
- **Existing evidence:** the epipolar-checkpoint collapse shows policies
  find reward-topology minima; our own coverage-floor history shows
  neutral-on-missing-signal is exploitable.
- **Missing evidence:** whether residual motion bias even survives the
  canary (if not, calibration is moot).
- **Decision:** Change: both P6 items demoted to evaluation-only;
  training-side adoption requires canary evidence of residual motion bias
  plus a pessimistic formulation.
- **Plan edit:** P6 rewritten accordingly; moved to the rejected/deferred
  list for the training reward.

## F11 — Label calibration needs grouped validation  [new]

- **Position:** Agree.
- **Reasoning:** Effective N is well below 500: prompts repeat across
  seeds, videos repeat across pairs, model families cluster errors — and
  confirmed anti-motion labels number only 28. Fitting weights on pair-
  level CV would leak.
- **Existing evidence:** our own manifest structure (within-model rounds
  share prompts/videos by design).
- **Missing evidence:** n/a — protocol change.
- **Decision:** Change.
- **Plan edit:** §4 adds: any weight fitting uses prompt+video-grouped CV,
  non-negative strongly-regularized weights, probe/anti-hacking metrics as
  hard constraints (never optimized away), reported weight uncertainty.

## Simplest-promising-v3 pipeline — **Adopted** as P3b's definition
(sparse persistent tracks → fixed reference-frame graph → local+medium
edge-length variation → visibility/coverage floor), with the F2 amendment
(log-MAD statistic, per-frame median normalization) and both stop
conditions as stated.

---

## Genuine points of qualification (not full agreement)

1. **F5:** normals' value as a bending detector complementary to local
   edge statistics is higher than the review's standalone assessment;
   settled cheaply by the incremental gate either way.
2. **F6:** "the region of interest may disappear" holds for the geo
   channel only; the DINO channel is structurally unaffected by dyn
   masking. The probe decides whether that channel suffices.
3. **Overall:** no finding is rejected. The review's ratings (6/10 on
   prioritization and implementation readiness) are, on the evidence,
   fair.
