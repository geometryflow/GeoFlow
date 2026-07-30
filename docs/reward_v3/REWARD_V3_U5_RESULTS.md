# U5 Constrained Physical Mixture Results

Date: 2026-07-29

## Decision

**U5 fails the complete development signal gate. Do not integrate it and do
not run GRPO.**

The constrained mixture solves three static-object deformation families
cleanly, but it does not separate deformation from independently moving rigid
objects and it does not verify smooth wall deformation. Control transfer also
fails.

Validation, family holdout, and locked holdout remain unscored.

## Frozen Result

| Family | Positive margins | Threshold detections | Verified top-1 | Median severity rho | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| bend | 5/5 | 4/5 | 5/5 | 1.00 | PASS |
| bulge | 5/5 | 5/5 | 5/5 | 1.00 | PASS |
| moving_bend | 2/5 | 3/5 | 5/5 | 0.90 | FAIL |
| uniform_scale | 5/5 | 5/5 | 5/5 | 1.00 | PASS |
| wall_bend | 3/5 | 1/5 | 1/5 | -0.50 | FAIL |

Five of 15 held development controls fired:

- `rigid_translate` in scenes 001000, 001001, 001002, and 001004;
- `wall_clean` in scene 001000.

Artifact:

- `artifacts/reward_v3/u3_ranker/physical_mixture_b87b6496b69c.json`

The full run, including 20 cross-fitted U3 localizer fits and five mixture
fits, took 17.3 seconds on one H100.

## What Improved

The change in supervision unit worked for bend, bulge, and uniform scale:

- every 4 px deformation beat its matched clean control;
- severity ordering was essentially perfect in every scene;
- the mixture selected a D1-relevant proposal in every primary cell;
- bend missed the conservative absolute threshold in only one scene.

This is substantially stronger than U3 logits, U4-A, or the fixed U4-B
physical OR. A nuisance-conditioned monotone physical mixture is therefore a
valid mechanism for static-object deformation in this renderer.

## What Did Not Improve

### Independently moving rigid objects

The held `rigid_translate` control exceeded the fold threshold in four of
five scenes. Moving-bend localization was correct in all five scenes, but its
physical score beat rigid translation in only two.

This is not a localization failure. The current region measurements still
contain perspective motion, correspondence error, and DA3 geometry error that
look like deformation. A family-blind linear gate cannot manufacture the
missing object-local rigid reference.

### Smooth wall deformation

The selected wall proposal was D1-relevant in only one scene and severity
correlation was negative. Wall deformation is broad and low-strain; the
fixed-window localizer and p90 summaries continue to prefer boundaries or
other nuisance regions.

This is both a spatial-representation and verifier problem. More clip-level
loss cannot repair a proposal set whose highest physical region is usually
outside the deformation field.

### Channel behavior

The learned gate usually concentrated on RAFT strain for bend, bulge, uniform
scale, and wall. Moving cases alternated between RAFT Procrustes, RoMa
Procrustes, and RAFT strain. The additional channel flexibility did not find
a stable motion-neutral rule across scenes.

## Overall Evidence

| Question | Answer |
| --- | --- |
| Do the estimators contain local deformation signal? | Yes |
| Can a shallow model localize fixed-window deformation? | Yes |
| Can clip-level supervision recover static deformation severity? | Yes |
| Is the score neutral to rigid object motion? | No |
| Does it handle smooth wall deformation? | No |
| Is one fixed universal physical verifier established? | No |
| Is the full path within the 0.9 s budget? | Unlikely; not retimed after signal failure |

## Recommended Reconsideration

Stop extending the current fixed-window mixture. Another aggregation or
slightly larger gate would optimize around the same missing information.

There are now two honest directions:

1. **Object-centric geometry.** Track or segment each moving object, fit an
   object-local rigid transform, and score only the residual deformation.
   This directly addresses `rigid_translate` versus `moving_bend`, but it is a
   materially more complex and likely slower reward.
2. **Artifact-level learned reward.** Use actual generator clips and blinded
   human/playground ratings to train a clip-level preference model. Retain the
   physical channels as interpretable inputs or auxiliary constraints, but
   stop requiring synthetic geometry alone to define the final scalar.

A static-only deformation term is technically possible from U5, but it is not
a safe default: the reward cannot know in advance that a generated object is
supposed to remain static, and it currently penalizes legitimate rigid
motion.

The choice should be made before another experiment. If mathematical
motion-neutrality is mandatory, choose object-centric geometry. If practical
agreement with perceived generation failures is the goal, the rated
real/generator-clip route is simpler and better aligned.

## Verification

`63` repository tests pass. They include cross-stage schema checks,
fold-local calibration, proposal isolation, convex channel weights, and
explicit nondecreasing response to every physical residual.
`git diff --check` passes.
