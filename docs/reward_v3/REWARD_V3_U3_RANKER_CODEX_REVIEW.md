# U3 Region Ranker Proposal: Codex Review

Date: 2026-07-28

Reviewed:

- `REWARD_V3_U3_RANKER_PROPOSAL.md`
- `REWARD_V3_DENSE_GT_RESPONSE.md`
- `REWARD_V3_RESULTS.md` sections 12-14
- D1 and Q1 implementations and development artifacts

No validation, family-holdout, or locked-holdout content was inspected.

## Verdict

The low-capacity scene-grouped audit is a reasonable next experiment, but the
draft should not be frozen yet.

The proposal correctly uses label-independent regions, pairwise dense GT,
outer scene folds, and a limited model family. Five issues need correction:

1. The full feature set exceeds the stated reward latency budget before it is
   trained.
2. The control operating threshold is calibrated per region but applied to a
   per-clip maximum.
3. The gates can pass through high-severity pooling without proving the
   required 4 px behavior.
4. Overlapping windows and severity-dependent positive counts need
   sequence/cell-balanced weighting.
5. Pooled scores from separately trained outer-fold models are not guaranteed
   to share a calibration.

My rating is **6/10 as drafted** and **8/10 after the corrections below**.

## Blocking Findings

### F1. The proposed primary feature set is not within the shipping budget

**Position:** Freeze a latency-bounded feature configuration before running
U3.

**Reasoning:** The hard constraint remains at most about one second of
incremental reward latency. The existing Q1 pass, without the proposed WAFT
extension, has a median recorded elapsed time of about 4.2 seconds per video,
including about 1.7 seconds for DA3. That leaves roughly 2.5 seconds for the
current region features in the research implementation.

The proposed calls also exceed the budget by their nominal model costs:

- 3 anchors x 3 horizons x forward/backward RAFT = 18 RAFT calls;
- 3 anchors x 3 horizons = 9 additional WAFT calls;
- nominal flow cost alone is approximately
  `18 * 0.04 + 9 * 0.11 = 1.71` seconds;
- Sampson fits, Procrustes, aggregation, and the ranker remain.

DA3 reuse does not remove this incremental flow cost. Python optimization can
reduce the region-loop overhead, but it cannot make the model calls free.

A classifier that passes only with an unshippable feature set does not answer
whether a usable reward term exists.

**Decision recommendation:** Treat latency-only pruning as preprocessing, not
label-driven feature selection. Benchmark candidate anchor/horizon schedules
with synchronized timing, choose the largest schedule whose p95 incremental
latency leaves room below one second, and freeze that schedule before joining
labels.

Possible schedules to benchmark without labels include:

- two anchors x horizons 8/40;
- three anchors x horizon 40;
- one anchor x horizons 8/20/40;
- WAFT strain at horizon 40 only, with RAFT supplying other horizons.

Do not choose among them using localization results.

**Acceptance:**

- integrated v2-plus-feature extraction;
- CUDA-event timing with warmup;
- 20 representative videos and at least 50 measured calls;
- p95 incremental latency at most 0.9 seconds, leaving margin for ranking;
- peak memory compatible with the current worker.

If the full feature set is intentionally a non-shipping teacher experiment,
state that explicitly and predeclare the cheap student/distillation gate. It
must not directly unlock reward integration.

### F2. The control threshold is calibrated at the wrong statistical unit

**Position:** Gate 3 is invalid as written.

**Reasoning:** The 99.5th percentile is taken over training-control region
scores, while the test event is whether the maximum region in a clip exceeds
that threshold. Each clip contains:

```text
3 anchors x 452 regions = 1,356 region scores
```

Even under independence, a per-region 0.5% exceedance rate gives:

```text
P(any clip exceedance) = 1 - 0.995^1356 ~= 0.999
```

The near-certain clip false-positive rate is a multiple-comparisons
consequence, not evidence of leakage.

**Decision recommendation:** Calibrate and test at the clip level:

1. Compute the maximum valid region score for every training control clip.
2. Set the fold threshold from those clip maxima.
3. Apply it to held-out clip maxima.

With only 12 training controls per outer fold, a 99.5th percentile is not
estimable. For this operational benchmark, use the maximum training-control
clip score plus a fixed numerical epsilon and require **0/15** held-out
controls across all folds. One held-out false positive is 6.7%, already above
the nominal 5% gate.

This remains an operational benchmark result, not a population FPR estimate.
A larger domain-randomized control corpus is required for calibrated 5% FPR.

Also report positive-clip detection at the same fold threshold, especially at
4 px. A threshold that suppresses every clip is not useful.

### F3. The current labels are scale-dependent and too permissive for large windows

**Position:** Keep the D1 field, but strengthen the region relevance
definition before U3.

**Reasoning:** A region is currently positive when at least 100 pixels exceed
the displacement threshold, regardless of region area:

| Scale | Area | Required positive fraction |
| ---: | ---: | ---: |
| 64 | 4,096 | 2.44% |
| 128 | 16,384 | 0.61% |
| 256 | 65,536 | 0.15% |

A 256 px window can therefore cover a large part of the frame, barely overlap
the target, and count as successful localization.

The development labels show this effect. At nominal severity 2 and tau 1 px,
median positive-pixel density in positive 256 px regions is only about:

- 0.29% for uniform scale;
- 0.36% for bulge;
- 0.70%-0.92% for bend/moving/wall.

This conflicts with the earlier requirement that a top region show both
deformation-mass capture and useful density.

**Decision recommendation:** Define binary region relevance with both mass and
purity. For example:

```text
positive_count >= 100
AND positive_fraction >= predeclared minimum
AND displacement_mass_recall >= predeclared minimum
```

Choose these constants from D1 label geometry only, before inspecting U3
features or predictions. Keep continuous `mass_recall` and `mass_density` in
the report.

Alternatively, train with continuous region relevance and retain a separately
defined binary label only for AP. Do not let a broad 256 px window satisfy
top-five localization through 100 pixels of overlap.

### F4. The primary gate must explicitly require 4 px performance

**Position:** Pooled severity AUPRC and "3 severities hit" are insufficient.

**Reasoning:** Positive counts increase strongly with severity, so pooled AP
and class-balanced training are dominated by 8 and 16 px examples. The
top-five rule can also pass through any three severity levels without making
4 px the explicit required cell.

The text says "at least 3/5 severities (sev 2-16)," but `sev 2-16` contains
four levels: 2, 4, 8, and 16 px. Severity 1 has no tau-1 positives and cannot
participate in that gate.

**Decision recommendation:** Make 4 px primary:

- per-family 4 px AP/lift under every outer scene fold;
- top-five hit at 4 px in at least 4/5 scenes;
- positive-clip detection at 4 px under the control-calibrated threshold;
- monotonic or nondecreasing diagnostics over 2, 4, 8, and 16 px.

Pooled-severity AP can remain a secondary summary. Severity 1 at tau 0.5 is a
diagnostic.

### F5. Region-level class balancing does not handle clustered duplication

**Position:** Add sequence, severity, family, and scale balancing.

**Reasoning:** The approximately 190,000 region rows are not independent.
Windows overlap heavily, three anchors come from the same clip, and all five
severities share one procedural scene. The independent unit for scene transfer
is closer to five scenes than to the number of regions.

Higher severities also create more positive windows:

```text
severity 2:  1,042 positives
severity 4:  1,523 positives
severity 8:  1,622 positives
severity 16: 1,738 positives
```

Ordinary class weighting therefore gives high-severity clips more influence
inside the positive class.

**Decision recommendation:** Give every sequence equal total training weight.
Within each deformation sequence, allocate fixed positive and negative mass;
within controls, allocate fixed negative mass. Balance family/severity cells
and prevent one scale from dominating through its window count.

Equivalent deterministic sampling is acceptable:

- fixed maximum positive and negative regions per sequence/anchor/scale;
- seeded sampling recorded in the run configuration;
- hard-negative selection, if used, performed inside training folds only.

Use scene-clustered bootstrap intervals for diagnostics. Do not report
region-level standard errors as though windows were independent.

### F6. Pooled outer-fold scores may not be comparable

**Position:** Do not gate on one AP computed by concatenating raw scores from
five separately trained models.

**Reasoning:** Each outer fold can select different regularization,
early-stopping epoch, focal gamma, and potentially M1 versus M2. Logistic and
MLP scores can have different scales across folds. AUPRC is rank-based, but
concatenating folds ranks examples from one model against examples from
another.

**Decision recommendation:** Compute AP and prevalence lift independently in
each held-out scene, then macro-aggregate fold metrics. Use the outer folds as
the stability test:

- median fold lift at 4 px at least 5;
- at least 4/5 fold lifts at least 3;
- no fold below chance lift 1;
- top-five 4 px hit in at least 4/5 folds.

Pooled AP may be reported only after fold-local score calibration, and should
remain diagnostic.

### F7. Preprocessing and missing-value behavior are underspecified

**Position:** Resolve every optional channel and transform before freezing.

**Reasoning:** The proposed features contain NaNs when Sampson or Procrustes
cannot be decided. Neither logistic regression nor the MLP can consume NaNs
directly. Missingness is likely informative because failures cluster at
texture-poor, occluded, and geometrically degenerate regions.

The current per-video normalization also pools all scales even though scale 64
has a different nuisance distribution from scale 256. Very small MADs produce
the observed 48-340 sigma values.

DA3 confidence is available as `pred.conf`; it does not need to remain
conditional in the design.

**Decision recommendation:**

- normalize each continuous signal per `(video, scale, channel)` over anchors
  and regions;
- clip or signed-log extreme normalized values at a predeclared bound;
- impute missing values using training-fold statistics only;
- add a missingness indicator for every fallible channel;
- leave bounded/deterministic covariates such as valid fraction, border
  distance, and scale one-hot in their natural representation;
- apply final feature standardization using training-fold data only.

Record every transform in the config hash.

### F8. The model-selection and holdout path needs one final definition

**Position:** U3 must produce one outer prediction per sample from one
predeclared selection pipeline.

**Reasoning:** "Run M1 and M2" does not state whether either model can pass the
route, whether M1 is primary, or how the final model is chosen. A single inner
split among four scenes is also unstable.

If U3 passes, the proposal says the model will change again through a
domain-randomized corpus. Scoring `twist` before that change would spend the
family holdout on a non-final model.

**Decision recommendation:**

- use inner leave-one-scene-out CV over the four outer-training scenes;
- select model family and hyperparameters by a predeclared inner objective;
- produce exactly one selected-model prediction on the outer scene;
- require the selected model family to be stable across folds, or report the
  pipeline as unstable;
- after a pass, build the domain-randomized corpus and refit;
- freeze the final model before running validation, then family holdout, then
  locked holdout.

Do not inspect `twist` during this development-only substrate test.

### F9. A U3 failure has a narrower interpretation

**Position:** Correct the failure contract.

**Reasoning:** Failure would close the tested fixed-window representation under
the latency-bounded channels and M1/M2 capacity on this development renderer.
It would not prove all region-level localization from these estimators
impossible. It would also not create a new decision to render dense labels:
D1 dense pairwise labels already exist.

**Decision recommendation:** On failure, stop reward integration and larger
model work by default. Preserve the result as a negative for this
representation. Any new route requires a materially new hypothesis and an
explicit cost/benefit decision.

## Answers

### Q-A. Raw, per-video z, or both?

Use robust per-video z as the primary representation, normalized separately by
scale and clipped. Preserve raw values in artifacts.

The target occupies a small enough part of the frame that median/MAD
normalization should retain its local signal, while z-only keeps M1's effective
capacity lower. Raw-plus-z doubles correlated dimensions when there are only
five independent scene environments.

Predeclare raw-plus-z as an ablation only after the primary run passes. If a
clip-wide signal is later shown to be necessary, use signed-log raw values
standardized inside training folds rather than unconstrained raw magnitudes.

### Q-B. Scale/anchor features or separate models?

Use one shared model.

- Normalize signals separately per scale.
- Include scale one-hot.
- Do not max-fuse three separately trained scale models; that adds another
  multiple-comparisons problem to the clip maximum.
- M2 can learn scale interactions.
- For M1, add only predeclared scale interactions if scale-normalized residual
  diagnostics show that one shared slope is inadequate inside training folds.

Do not include anchor identity as a feature. Anchor 0/20/39 is specific to this
procedural 80-frame trajectory and is unlikely to transfer. Treat anchors as
repeated observations and balance them within each sequence.

### Q-C. Is paired positive/control loss worth it?

Yes. The matched-control construction is one of the benchmark's strongest
assets and directly targets scene-specific nuisance.

For every positive deformation region, use the region with the same scene,
anchor, scale, and `(x, y)` coordinates from its matched control:

```text
clean             for bend/bulge/uniform_scale
rigid_translate   for moving_bend
wall_clean        for wall_bend
```

Combine weighted classification and pair ranking:

```text
L = L_weighted_BCE
    + lambda * mean(softplus(margin - (score_def - score_control)))
    + regularization
```

The control feature is needed only during training. Inference still scores one
video.

Use `lambda=1` and `margin=0` as fixed defaults or tune them inside inner scene
CV. Keep the sequence/cell weights from F5 in both terms.

For M1, implement the linear scorer in the same small Torch training harness so
the pairwise term is identical between M1 and M2. Report BCE-only as a
post-pass ablation rather than creating two primary objectives.

### Q-D. Is the in-fold 99.5th-percentile operating point acceptable?

No. It is a region quantile applied to a clip maximum and therefore guarantees
large clip FPR.

Use fold-training **control clip maxima**. With 12 controls, use their maximum
plus a fixed epsilon for this benchmark and require 0/15 outer-control clips to
fire. Defer an actual 5% quantile to the larger control corpus.

### Q-E. Which cheap nuisance channels are missing?

Add channels that diagnose estimator degeneracy directly:

- Sampson RANSAC inlier fraction;
- fit and held-out correspondence counts;
- spatial coverage/conditioning of Sampson points;
- Procrustes finite-window fraction;
- local 3D covariance condition or planarity;
- cycle-error p90 in addition to median;
- depth-valid fraction and depth range/variance;
- grayscale texture/structure-tensor energy;
- missingness indicators for every fallible statistic.

Texture energy is derived from RGB, but it is a scalar correspondence-quality
covariate rather than an image-semantic input. Given the measured
texture-poor-window tail, it is justified. If the no-RGB rule is absolute,
replace it with flow-model feature variance or another predeclared
correspondence-confidence proxy.

Avoid adding many generic appearance channels. The purpose is to explain known
failure modes, not give the model enough information to identify the renderer
or target object.

### Q-F. Should the learned AUPRC bar be higher than 5x prevalence?

Keep the 5x lift requirement, but pair it with an absolute AP floor and the
4 px clip-level gates.

Recommended gate at 4 px:

- median outer-fold AP lift at least 5;
- absolute median AP at least 0.20;
- at least 4/5 folds with lift at least 3;
- no fold below chance;
- top-five and control-threshold gates also pass.

Raising the multiplier merely because the method is learned is unnecessary.
Scene transfer, clip FPR, and the later renderer/real-video tests are the
stronger safeguards.

### Q-G. Better stability statistic?

Replace the min/max ratio.

The ratio is unstable when one AP is small, and fold prevalence varies.
Use prevalence-normalized AP lift per outer scene:

- median lift;
- number of folds above lift 3;
- worst-fold check against chance;
- interquartile range of log lift as a diagnostic.

Top-five success at 4 px in 4/5 scenes is already the most interpretable
stability gate.

## Revised Freeze Checklist

Before the feature pass:

1. Benchmark and freeze a p95-latency-compliant anchor/horizon/model schedule.
2. Resolve DA3 confidence as present.
3. Freeze all nuisance channels, missing indicators, and transforms.
4. Define scale-aware region relevance from D1 geometry only.
5. Freeze sequence/family/severity/scale weighting.
6. Freeze nested scene-CV and the M1/M2 selection rule.
7. Freeze paired-loss constants or their inner-CV grid.

Primary development gates:

1. 4 px median outer-fold AP lift at least 5 and AP at least 0.20.
2. At least 4/5 outer folds have AP lift at least 3; none below chance.
3. Top-five localization hit at 4 px in at least 4/5 scenes per family.
4. Positive-clip detection at the fold threshold at 4 px in at least 4/5
   scenes per family.
5. Fold threshold calibrated on training-control clip maxima.
6. Zero of 15 held-out development control clips fires.
7. All five families pass with one selected pipeline.
8. Synchronized p95 incremental latency remains below one second.

Diagnostics:

- 2/8/16 px curves;
- tau 0.5/1/2;
- deformation-mass recall and density;
- selected model/hyperparameters per fold;
- M1 and M2 fixed-model results;
- feature missingness and weight stability;
- scene-clustered uncertainty.

## Final Recommendation

Proceed with U3 after revising and freezing the items above. The proposal's
core question is sound, but a pass must mean that one low-capacity,
latency-compliant, scene-transfer pipeline detects 4 px deformation while
remaining quiet on complete control clips.

Do not run the family holdout after this substrate audit if a passing model
will subsequently be retrained on a domain-randomized corpus. Save validation,
twist, and locked scenes for the final frozen model.

