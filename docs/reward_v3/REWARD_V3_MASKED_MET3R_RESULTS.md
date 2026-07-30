# Reward v3: masked MEt3R static routing

Date: 2026-07-29

## Decision

Do not promote masked MEt3R into the training reward. Keep stock MEt3R as the
mandatory static comparison baseline.

The experiment confirms that GMOS-S can route MEt3R's spatial score map as
accurately as rendered object support. It also shows that output masking does
not make MEt3R motion-neutral: moving-object content changes MASt3R's globally
inferred pointmaps and projected features outside the masked object.

## Frozen experiment

The 35-video development rigid slice contains five matched scenes with
`clean`, `rigid_translate`, and `moving_bend` at 1, 2, 4, 8, and 16 px.

The scorer is stock MASt3R-MEt3R with DINO/FeatUp cosine dissimilarity:

- input size `288x512`;
- rendered frames `0,8,...,72`;
- nine adjacent pairs;
- MEt3R overlap mask retained;
- pair scores averaged over the video.

Three routes were evaluated:

1. `none`: stock MEt3R overlap;
2. `rendered`: exclude the union of source and target rendered object masks;
3. `gmos_s`: exclude the union of source and target GMOS-S masks at the fixed
   `0.5` threshold.

The routed pair statistic is:

```text
mean(score_map[overlap AND NOT(source_dynamic OR target_dynamic)])
```

No dilation, threshold tuning, calibration, or learned aggregation was used.
The original RGB, JPEG quality 90, and 0.75x resize/restore variants were
evaluated.

## Result

### Original input

| Route | Median abs. rigid penalty | Median moving drift | Drift at 4 px | Moving detection at 4 px | Severity rho |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 0.0009619 | 0.0001357 | 0.0001676 | 100% | 0.70 |
| rendered | 0.0008688 | 0.0001227 | 0.0001460 | 100% | 0.40 |
| GMOS-S | 0.0008804 | 0.0001247 | 0.0001477 | 100% | 0.50 |

GMOS-S is effectively identical to the rendered-mask ceiling. Median retained
MEt3R overlap is `99.40%`, compared with `99.39%` for rendered support.

Masking reduces the rigid penalty by only `8.5%`. The remaining GMOS-routed
rigid penalty is about six times the 4 px moving-background drift. This is the
wrong operating point for a static branch: legitimate rigid object motion
changes the background score more than the target inconsistency margin.

### Input robustness

| Input | Route | Rigid penalty | Moving detection at 4 px | Preference agreement |
| --- | --- | ---: | ---: | ---: |
| JPEG 90 | GMOS-S | 0.0012236 | 60% | 76% |
| Resize/restore | GMOS-S | 0.0008751 | 40% | 52% |

Spatial masking does not fix the previously measured preprocessing
sensitivity.

## Interpretation

This is not a GMOS-S failure. GMOS-S and rendered masks produce nearly the
same scores and aggregate metrics.

The score map is computed after MASt3R jointly infers pair geometry and MEt3R
projects global feature point clouds. Removing object pixels from the final
mean cannot undo motion-induced changes already propagated into the
background pointmaps, overlap, and projected features.

The result also explains why matched-control MEt3R accuracy can look strong:
its moving-deformation signal remains visible, but the clean-to-rigid nuisance
shift is larger. Matched controls cancel that shift; a standalone GRPO reward
does not.

## Consequence

The simple routed reward remains:

```text
dynamic support → GMOS-S + direct RAFT strain
static support  → no new auxiliary term
```

Do not add score calibration, mask dilation, or another MEt3R backend based on
this development result. A MEt3R-derived training term still requires
motion-neutralization before global geometry inference or a model whose
static-region representation is local enough that excluded object motion
cannot alter it.

The subsequent pre-inference neutral-fill pilot also failed. With perfect
rendered support it increased the scene-001000 rigid penalty from `0.001675`
to `0.005134` and reversed the 4 px deformation margin. That stopped result is
recorded in `REWARD_V3_PREMASKED_MET3R_RESULTS.md`.

## Artifacts

- `scripts/reward_v3/met3r_masked_static_eval.py`
- `scripts/reward_v3/met3r_masked_static_report.py`
- `artifacts/reward_v3/met3r_masked_static/report.json`
- `artifacts/reward_v3/met3r_masked_static/report.md`
- `tests/test_met3r_masked_static.py`
