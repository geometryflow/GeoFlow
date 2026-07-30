# Reward v3 RoMo Ablation Handoff

Date: 2026-07-28

## Decision

RoMo should not replace the Reward v3 geometric verifier or become a direct
reward term.

It is potentially useful as a maskless, high-recall proposal generator when
run on a deliberately longer temporal baseline. The proposal must still be
classified by a local rigidity/deformation verifier. This distinction is
required because RoMo correctly marks rigidly translating objects as dynamic,
and its masks include substantial high-parallax room boundaries.

The default all-80-frame invocation is unsuitable for this dataset. At 4 px
total perturbation, all six tested sequences produced empty dynamic masks.

## What Was Implemented

- `tools/romo/setup.sh`: pinned RoMo/SAM2 environment and checkpoints.
- `tools/romo/run_dev_smoke.sh`: bounded development-split smoke run.
- `scripts/reward_v3/romo_ablation.py`: split-safe runner and dense-GT
  evaluator.
- `tests/test_romo_ablation.py`: mask semantics, metrics, split guard,
  selection, frame staging, completion, and summary tests.
- `tools/romo/README.md`: setup and run instructions.

The adapter:

- rejects `locked_holdout` unless explicitly overridden;
- inverts RoMo's COLMAP mask convention (`255=static`, `0=dynamic`);
- evaluates at the existing D1 pair and exact frame-39 dense GT;
- separates support overlap from active non-rigid displacement at
  `0.5/1/2 px`;
- records commands, elapsed time, input frame IDs, and hashed configurations;
- refuses to reuse partial output;
- supports `--frame-step N` while retaining frames 39 and 79.

## Revisions And Environment

- RoMo commit: `86af30b55bc159a80847adb155fb0d70b5b57a53`
- SAM2 commit: `c2ec8e14a185632b0a5d8b161928ceb50197eddc`
- Python: `3.10`
- PyTorch: `2.6.0+cu126`
- GPU: NVIDIA H100 80 GB
- Driver: `560.35.05`
- Host CUDA compiler: `12.6`

Upstream documents PyTorch 2.5/CUDA 11.8. That build cannot compile SAM2's
extension against this host's CUDA 12.6 compiler, so the setup uses the
matching PyTorch 2.6/CUDA 12.6 wheel. RoMo and SAM2 source revisions remain
pinned.

## Experiment A: Released Sampling

Configuration:

- development scene `scene-001000`;
- all 80 rendered frames;
- one RoMo refinement iteration;
- refined SAM mask;
- families: `clean`, `rigid_translate`, `bend`, `moving_bend`,
  `wall_clean`, `wall_bend`;
- deformation severity: 4 px.

Result: every sequence predicted zero dynamic pixels. This includes the rigid
translation control, so the failure is upstream of deformation
classification.

Report:

`artifacts/reward_v3/romo_ablation/evaluation_sam_refined_5bf06b2a1d5d.json`

## Experiment B: Longer Temporal Baseline

Configuration:

- development scenes `scene-001000` through `scene-001002`;
- `--frame-step 8`;
- exact staged frames:
  `0,8,16,24,32,39,40,48,56,64,72,79`;
- one RoMo refinement iteration;
- refined SAM mask.

Median results across three scenes:

| Family | Severity | Active recall at 1 px | Support precision | Dynamic area |
| --- | ---: | ---: | ---: | ---: |
| clean | 0 | 0.000 | 0.000 | 0.000 |
| rigid_translate | 0 | N/A | 0.089 | 0.065 |
| bend | 4 | 0.000 | 0.000 | 0.000 |
| bend | 8 | 0.819 | 0.067 | 0.059 |
| bend | 16 | 1.000 | 0.206 | 0.027 |
| moving_bend | 4 | 1.000 | 0.088 | 0.066 |
| moving_bend | 8 | 1.000 | 0.084 | 0.069 |
| moving_bend | 16 | 1.000 | 0.091 | 0.064 |
| wall_bend | 16 | 0.000 | 0.000 | 0.000 |

Ranges that matter:

- `bend@8`: active recall `0.615-0.866`;
- `bend@16`: active recall `1.000` in all three scenes;
- `moving_bend@4/8/16`: active recall `1.000` in all nine cases;
- `wall_bend@16`: active recall `0.000, 0.226, 0.000`.

`moving_bend` is easy because gross object motion supplies the proposal
signal. The identical support recall on `rigid_translate` proves that these
masks do not determine whether motion is rigid or deforming.

Reports:

- Object/control sweep:
  `artifacts/reward_v3/romo_ablation/evaluation_sam_refined_step8_a6f12fe731d3.json`
- Wall deformation:
  `artifacts/reward_v3/romo_ablation/evaluation_sam_refined_step8_09946225b2d2.json`
- Corresponding unrefined reports:
  `evaluation_unrefined_step8_15cdecf40883.json` and
  `evaluation_unrefined_step8_287d4c0e11f3.json`

## Runtime

- Full 80-frame sequence alone: `314.3 s`.
- Five concurrent full-sequence jobs: `427.8-450.1 s` each.
- Twelve-frame stride-8 jobs: approximately `63-73 s` each.
- Typical GPU memory: approximately `6.2-8.0 GB`.

RoMo also uses roughly 12-14 CPU cores per process. Multiple GPU jobs contend
on CPU, so H100 count does not translate linearly into throughput.

The local environment occupies approximately `6.7 GB`; pinned source and
checkpoints occupy approximately `1.2 GB`.

## Interpretation

1. RoMo is sensitive to adjacent-frame motion, while D1 evaluates a 40-frame
   displacement. Temporal baseline selection is therefore part of the method,
   not a deployment detail.
2. It can propose compact independently moving objects, including deforming
   objects, once motion is large enough.
3. It cannot distinguish rigid object motion from deformation. The existing
   local geometric verifier remains necessary.
4. It produces coarse false positives on high-parallax room boundaries.
   Proposal precision in the successful object cases is only `0.067-0.206`.
5. Structural `wall_bend` remains a failure mode even at 16 px.
6. SAM refinement improves boundaries modestly but does not change the
   qualitative decision.

## Recommended Next Step

Keep the current known-support dense-GT reward as the oracle path. For a
maskless path, test a small multi-baseline proposal module:

1. run motion proposals at selected temporal gaps;
2. reject image-border/high-parallax connected components;
3. pass proposals to the existing local rigid-vs-deforming verifier;
4. measure proposal recall separately from final deformation ranking.

Do not run GRPO and do not alter the reward formula based on this pilot.
First compare RoMo against a much simpler epipolar-residual or flow-residual
proposal on the same frozen development cases. RoMo is worthwhile only if it
adds recall after runtime and boundary false positives are considered.

## Reproduction

```bash
tools/romo/setup.sh

.venv-romo/bin/python -m pytest \
  tests/test_romo_ablation.py tests/test_bp_eval_lib.py -q

CUDA_VISIBLE_DEVICES=0 .venv-romo/bin/python \
  scripts/reward_v3/romo_ablation.py run \
  --split development \
  --scene-ids scene-001000,scene-001001,scene-001002 \
  --families bend,moving_bend \
  --severities 4,8,16 \
  --frame-step 8 \
  --num-iters 1

.venv-romo/bin/python scripts/reward_v3/romo_ablation.py evaluate \
  --split development \
  --scene-ids scene-001000,scene-001001,scene-001002 \
  --families clean,rigid_translate,bend,moving_bend \
  --severities 4,8,16 \
  --frame-step 8
```

Successful outputs are reused only when `run.json` reports success and all
expected refined masks exist.

## Claude Audit Checklist

1. Verify `load_romo_dynamic_mask` inverts the upstream COLMAP convention.
2. Verify `guard_split` protects `locked_holdout`.
3. Verify frame 39 is retained by stride staging and is evaluated against the
   D1 `a39_b79` dense pair.
4. Verify `rigid_translate` is treated as proposal-positive and
   deformation-negative.
5. Verify support precision and active-deformation recall are not conflated.
6. Inspect a successful mask, for example:
   `official_step8/scene-001000__moving_bend-16p00px/masks_sam/000039.png.png`.
7. Confirm no locked-holdout sequence appears in any run configuration.

