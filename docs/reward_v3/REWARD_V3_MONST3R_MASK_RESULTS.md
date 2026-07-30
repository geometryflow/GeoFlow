# Reward v3: MonST3R dynamic-mask ablation

Date: 2026-07-29

## Decision

MonST3R's inferred motion mask is a useful proposal signal, but it is not
accurate or temporally stable enough to replace known object support in the
rigid-motion reward. Do not integrate this candidate into GRPO.

The correct moving-object verifier remains Claude's direct RAFT-strain
formulation conditioned on object support. The current production gap is
support estimation.

## What was tested

The official MonST3R self-mask construction was reproduced:

1. infer pairwise MonST3R geometry and camera motion;
2. estimate observed bidirectional flow with RAFT-Large;
3. compute flow explained by a static scene and camera motion;
4. min-max normalize the flow disagreement and threshold at the official
   value `0.35`;
5. feed the inferred support into the existing deformation verifier.

The frozen moving-object pairs were `(0,40)`, `(20,60)`, and `(39,79)`.
Only the development split was scored.

## Mask quality

Across the three 40-frame pairs:

- median precision: `41.8%`;
- median recall: `75.1%`;
- median IoU: `32.8%`;
- aggregate precision: `39.1%`;
- aggregate recall: `59.8%`;
- moving pairs with any target overlap: `91.7%`.

The mask therefore usually touches the moving object, but includes enough
unrelated high-residual geometry to corrupt a masked physical statistic.

Eight-frame masks were substantially worse: median precision, recall, and
IoU were all zero. Long temporal baselines are required for this small,
slowly moving synthetic object.

## Exact Claude-verifier result

The relevant moving-object verifier is direct RAFT strain, not local
Procrustes. The score is mean strain inside support.

### Three-pair median

| Support | Moving deformation | At 4 px | Severity rho | Rigid penalty |
| --- | ---: | ---: | ---: | ---: |
| Rendered object support | 80.0% | 100.0% | 1.00 | 0.222736 |
| MonST3R support | 60.0% | 40.0% | -0.50 | 0.299964 |

### Single frozen pair `(39,79)`

| Support | Moving deformation | At 4 px | Severity rho | Rigid penalty |
| --- | ---: | ---: | ---: | ---: |
| Rendered object support | 93.3% | 100.0% | 0.50 | 0.342450 |
| MonST3R support | 66.7% | 60.0% | -0.50 | 0.448246 |

The known-support branch reproduces Claude's core result: all 4 px
`moving_bend` sequences beat their matched `rigid_translate` controls.
Replacing only support with MonST3R masks loses that result and reverses
severity ordering.

### Motion-neutrality correction

RAFT strain is empirically discriminative under matched controls, but it is
not mathematically neutral to rigid 3D motion under perspective projection.
With rendered support, the median `rigid_translate` score is `0.222736`,
while the median moving-deformation margin is only `0.043838`.

Thus Claude established useful ranking given masks, not a zero-cost rigid
motion invariant. Mask contamination can easily exceed the deformation
margin. A true object-local SE(3) residual remains the correct invariant
formulation, but its learned geometry backend is not accurate enough yet.

## Procrustes clarification

Claude's local DA3/RAFT Procrustes map is not the successful verifier for
`moving_bend`. Under rendered support it detects only `20%` overall and
`0%` at 4 px in this matched run. Its established role is static and smooth
wall deformation. The moving-object result comes from RAFT strain.

The object-level SE(3) formulation remains mathematically preferable, but
current learned pointmaps have too much residual error: at a 40-frame
baseline, even rendered masks and rendered correspondences detect only
`40%` of the 4 px cases.

## Interpretation

MonST3R is doing the right conceptual job: it estimates pixels whose motion
cannot be explained by camera motion and static geometry. The present mask
is a high-recall proposal rather than an object support estimate.

Two issues remain separate:

1. false-positive geometry and depth boundaries contaminate the support;
2. the selected region changes across time, destroying severity ranking.

The next simple ablation, if dynamic work continues, is to refine and track
the long-baseline MonST3R proposal with one video mask propagator, then rerun
the unchanged RAFT-strain verifier. MonST3R already ships an optional SAM2
refinement path, so that should be tested before inventing another mask
model.

## Artifacts

- `scripts/reward_v3/monst3r_motion.py`
- `scripts/reward_v3/monst3r_masked_strain_eval.py`
- `scripts/reward_v3/monst3r_masked_strain_report.py`
- `scripts/reward_v3/monst3r_masked_procrustes_eval.py`
- `scripts/reward_v3/monst3r_masked_rigid_eval.py`
- `artifacts/reward_v3/met3r_rigid/monst3r_masked_strain_report.json`
- `artifacts/reward_v3/met3r_rigid/monst3r_masked_procrustes_report.json`
- `artifacts/reward_v3/met3r_rigid/monst3r_masked_rigid_development_report.json`
