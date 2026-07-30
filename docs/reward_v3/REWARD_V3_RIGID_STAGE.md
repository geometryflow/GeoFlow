# Reward v3: rigid-motion stage

> Update: the MonST3R self-motion-mask ablation is complete. See
> `REWARD_V3_MONST3R_MASK_RESULTS.md`. Its masks have useful long-horizon
> recall, but replacing rendered support drops the established 4 px
> RAFT-strain result from 100% to 40% and reverses severity ordering.

Date: 2026-07-29
Status: development result; validation unopened

## Question

Can MEt3R detect deformation of a moving object without treating the object's
legitimate rigid translation as geometric inconsistency?

The development benchmark compares:

- `clean`: static object and moving camera;
- `rigid_translate`: the same scene with legitimate rigid object motion;
- `moving_bend`: matched rigid motion plus 1, 4, or 16 px deformation.

The two required measurements are moving-deformation ranking against
`rigid_translate` and the anomaly gap from `clean` to `rigid_translate`.

## Result

| Method | Moving deformation | At 4 px | Severity rho | Median rigid penalty | Median abs. rigid penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current reward, stride 2 | 66.7% | 80.0% | 0.50 | 0.0006995 | 0.0040877 |
| MEt3R with MASt3R | 80.0% | 100.0% | 1.00 | 0.0009690 | 0.0009690 |
| MEt3R with RAFT | 80.0% | 100.0% | 1.00 | 0.0018479 | 0.0018479 |
| MEt3R with MonST3R | 86.7% | 100.0% | 1.00 | 0.0022736 | 0.0022736 |
| MASt3R anomaly - RAFT anomaly | 66.7% | 80.0% | -0.50 | -0.0007363 | 0.0007363 |
| MASt3R anomaly - 0.5 RAFT anomaly | 80.0% | 80.0% | 1.00 | 0.0001164 | 0.0004681 |

Stock MASt3R-MEt3R is the strongest detector on these matched pairs, but its
median penalty for legitimate rigid motion is roughly seven times its median
moving-deformation margin. It is therefore not a motion-neutral standalone
reward.

RAFT is useful as a nuisance measurement rather than as the reward backend.
It follows moving content, but its feature-warp error still rises strongly
under legitimate object translation. Direct RAFT-MEt3R does not solve rigid
motion.

MonST3R inside the unchanged MEt3R scalar behaves similarly. It improves
moving-deformation detection slightly, but receives the largest legitimate
rigid-motion penalty. This is a formulation mismatch: MonST3R predicts the
object at its time-specific 3D position, while MEt3R still compares projected
features in one static coordinate frame.

The one-to-one backend difference and scale-free ratios fail. A single
development-only linear calibration gives a flow coefficient of `0.4974`;
rounding it to `0.5` reduces median absolute rigid penalty by about 52% versus
stock MASt3R-MEt3R and keeps perfect median severity ordering. Its 4 px
detection falls from 100% to 80%, so this is a useful candidate rather than a
finished reward.

## Dynamic Pointmap Ceiling

The pointmaps were therefore evaluated with the correct rigid-object
formulation:

1. use GT flow and instance support to isolate backend quality;
2. associate target-object points over each 8-frame pair;
3. fit one trimmed SE(3) transform to the object;
4. score the p90 3D residual normalized by object radius.

| Backend | Moving deformation | At 4 px | Severity rho | Median rigid penalty |
| --- | ---: | ---: | ---: | ---: |
| Rendered GT | 80.0% | 100.0% | 1.00 | 0.019942 |
| MASt3R pointmaps | 26.7% | 20.0% | -0.50 | 0.602346 |
| MonST3R pointmaps | 60.0% | 60.0% | 1.00 | 0.546341 |

This confirms the backend hypothesis. With legitimate object motion removed
by SE(3), MonST3R cuts the rigid penalty by about 9%, triples 4 px detection,
and recovers perfect median severity ordering relative to MASt3R. It remains
far from the rendered-GT ceiling, especially at subtle severity.

The ceiling is label-dependent and cannot be shipped: it uses GT object masks
and GT correspondences. The next engineering problem is replacing those two
inputs, not changing the pointmap residual.

MonST3R is licensed CC BY-NC-SA 4.0. Any use beyond research must resolve that
license constraint.

## Decision

Keep stock MEt3R as a scalar comparison baseline. Advance MonST3R pointmaps
with per-object SE(3) residual as the rigid-stage geometry candidate. The next
fixed ablation should replace GT flow first while retaining GT object support;
then replace the object support. Do not open validation or integrate into
GRPO yet.

## Reproduction

```bash
tools/monst3r/setup.sh
python scripts/reward_v3/met3r_rigid_eval.py --backend raft
python scripts/reward_v3/met3r_rigid_eval.py --backend monst3r
python scripts/reward_v3/met3r_rigid_report.py
python scripts/reward_v3/pointmap_rigid_eval.py --backend gt
python scripts/reward_v3/pointmap_rigid_eval.py --backend mast3r
python scripts/reward_v3/pointmap_rigid_eval.py --backend monst3r
python scripts/reward_v3/pointmap_rigid_report.py
```

Artifacts:

- `artifacts/reward_v3/met3r_rigid/met3r_raft_development.*`
- `artifacts/reward_v3/met3r_rigid/met3r_monst3r_development.*`
- `artifacts/reward_v3/met3r_rigid/met3r_rigid_development_report.json`
- `artifacts/reward_v3/met3r_rigid/pointmap_rigid_development_report.json`
