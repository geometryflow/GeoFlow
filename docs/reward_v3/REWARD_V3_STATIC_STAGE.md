# Reward v3 static-world stage

Date frozen: 2026-07-29

## Scope

This stage asks one question:

> When the world is static apart from an invalid geometric change, can one
> transparent geometric score distinguish that change from camera motion?

Development families are `bend`, `bulge`, `uniform_scale`, and `wall_bend`.
Their controls are `clean` and `wall_clean`. `rigid_translate`,
`moving_bend`, articulated content, and natural non-rigid motion are outside
this stage. `twist` remains the family holdout.

The development split may be inspected. Validation is run once after the
candidate and thresholds are frozen. Family and locked holdouts remain closed.

## Fixed formulation

For each late pair at horizons 8, 20, and 40:

1. estimate dense source-to-target correspondence;
2. lift corresponding pixels with endpoint depth into the two camera frames;
3. reject forward-backward failures, image exits, and depth boundaries;
4. robustly fit one global 3D similarity transform using three rounds of an
   80% trimmed Umeyama fit;
5. reproject the aligned source points into the target image;
6. subtract a per-video noise floor of median plus three robust standard
   deviations;
7. average residuals in 16 px patches and average the worst 2% valid patches.

The initial primary development statistic is the excess residual at horizon
40. Horizons 8 and 20 are diagnostics. After the direct-RAFT stop result, a
separate temporal candidate uses the median of three fixed 20-frame windows:
19--39, 39--59, and 59--79. This changes only temporal sampling and
aggregation. Similarity rather than rigid alignment is used because monocular
depth can change scale between frames. The score has no learned deformation
model, semantic classes, family routing, or GT mask.

## Degradation ladder

The same formulation is evaluated without changing constants:

1. `gt`: exact depth and exact correspondence;
2. `raft_gt_depth`: exact depth and estimated direct correspondence;
3. `roma_gt_depth`: exact depth and a stronger direct matcher, run as a new
   correspondence candidate if RAFT fails without changing the geometry;
4. `roma_da3`: estimated depth and the surviving direct matcher.

A failure at one level prevents interpreting later levels as a formulation
result.

RoMa correspondence uses its native certainty with a fixed `0.01` floor in
both directions, plus the same 1.5 px cycle check. This matcher substitution
was added after the RAFT stop result; it is a separate candidate rather than a
change to the geometric score or its aggregation.

## Development gates

Evaluation is leave-one-scene-out over the five development scenes. For each
held scene and family, the absolute threshold is the maximum corresponding
control score from the other four scenes plus `1e-6`.

Every family must satisfy:

- 4 px deformation exceeds its matched held-scene control in at least 4/5
  scenes;
- 4 px deformation exceeds the training-control threshold in at least 4/5
  scenes;
- median within-scene Spearman correlation over severities 1/2/4/8/16 is at
  least 0.80.

Neither `clean` nor `wall_clean` may exceed its leave-one-scene-out control
threshold. All gates are primary.

## Stop rules

- GT failure rejects the formulation.
- GT success plus `raft_gt_depth` failure identifies correspondence as the
  bottleneck.
- `raft_gt_depth` success plus `raft_da3` failure identifies depth as the
  bottleneck.
- Development success permits one validation run. It does not permit reward
  integration, locked-holdout access, or GRPO.

## Commands

```bash
CUDA_VISIBLE_DEVICES=0 .venv-romo/bin/python \
  scripts/reward_v3/static_scene_eval.py --source gt

python scripts/reward_v3/static_stage_report.py --source gt

CUDA_VISIBLE_DEVICES=0 .venv-romo/bin/python \
  scripts/reward_v3/static_scene_eval.py --source raft_gt_depth \
  --temporal-median
```
