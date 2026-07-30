# U3 Region Ranker: Development Result

Date: 2026-07-29

## Decision

**U3 fails the frozen shipping protocol. Do not integrate Reward v3 and do
not run GRPO from this result.**

This is a narrow failure of absolute clip scoring under the tested
fixed-window representation, feature schedule, and low-capacity nested-LOSO
pipeline. It is simultaneously a strong positive result for local ranking:
the representation identifies deforming regions much better than the Q1
handcrafted score.

Validation, family holdout, and locked holdout were not scored.

## Frozen Run

- Development sequences: 140/140.
- Region rows: 63,280.
- Regions per sequence: 452 at scales 64/128/256.
- GT-free model inputs: 30 after missingness and deterministic covariates.
- Dense labels: D1 observable non-rigid displacement, primary tau 1 px.
- Outer protocol: five leave-one-scene-out folds.
- Inner protocol: leave-one-scene-out selection over each outer training set.
- Selected model: 16-unit MLP, dropout 0.2, L2 `1e-4` in all five folds.
- Incremental feature latency: p95 `0.553 s`, which passes the `0.9 s` gate.
- Ranker run time: `30.9 s`.

Machine-readable artifacts:

- `artifacts/reward_v3/u3_ranker/ranker_61b323b8971c.json`
- `artifacts/reward_v3/u3_ranker/ranker_61b323b8971c_outer_predictions.npz`
- `artifacts/reward_v3/u3_timing_final2/timing_a39/timing_report.json`

## Primary 4 px Results

| Family | Median AP | Median AP lift | Top-5 scenes | Clip detections | Family gate |
| --- | ---: | ---: | ---: | ---: | --- |
| bend | 0.523 | 22.49x | 5/5 | 4/5 | PASS |
| bulge | 0.720 | 65.07x | 5/5 | 4/5 | PASS |
| moving_bend | 0.419 | 19.91x | 5/5 | 0/5 | FAIL |
| uniform_scale | 0.732 | 28.79x | 5/5 | 5/5 | PASS |
| wall_bend | 0.249 | 10.73x | 5/5 | 1/5 | FAIL |

Every family passed every fold-local AP, AP-lift, and top-five localization
gate. No family had a scene below chance lift.

The global operating-point gate failed: 4/15 held-out development control
clips exceeded the threshold learned from training-control clip maxima. The
false positives were:

- scene 001000: `clean` and `wall_clean`;
- scene 001003: `rigid_translate` and `wall_clean`.

The conservative threshold also suppressed moving and wall deformation clips.
This is why strong region AP does not rescue the shipping verdict.

## Interpretation

The main uncertainty from Q1 is resolved: useful local deformation evidence
exists in these channels, and a shallow nonlinear combination can separate
relevant regions from most nuisance regions across unseen synthetic scenes.
The result is stable enough that increasing model capacity is not the
priority.

The remaining problem is the statistical unit. U3 trains mostly region-level
classification and pairwise ranking, then asks the maximum score in a clip to
behave as an absolutely calibrated video event. A single nuisance peak can
dominate that maximum. Per-video robust normalization further makes the score
naturally relative within a clip rather than absolute across clips. Dynamic
and wall cases expose this mismatch most strongly.

This run does not justify changing the threshold, choosing a top-k value
afterward, or adding features and rerunning under the U3 name.

## Recommended Reconsideration

The next hypothesis should change the supervision and aggregation unit:

1. Keep the demonstrated local ranker role as an attention/proposal signal.
2. Train the decision at clip level with matched control clips and an explicit
   control loss.
3. Replace a raw region maximum with a predeclared robust aggregation, such as
   a top-k mean or soft top-k, so isolated estimator failures cannot define the
   reward.
4. Retain region relevance as an auxiliary localization loss rather than
   treating region logits themselves as the final reward.
5. Expand the development control corpus before estimating an operating
   threshold; 12 training controls per fold cannot establish a dependable
   tail threshold.

Call this a new experiment rather than a U3 repair. Its acceptance criteria
must be frozen before fitting. If that clip-supervised route also fails,
move to a materially different representation based on temporal object
tracks and object-local rigid fits. That is more complex, so it should follow
the simpler supervision-unit test rather than precede it.

## Verification

`55` repository tests pass, including `17` tests covering the U3 label,
normalization, fold transform, balanced sampling, weights, and clip-threshold
helpers. `git diff --check` passes.
