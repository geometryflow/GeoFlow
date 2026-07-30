# U4 Proposal-to-Verifier Composition Results

Date: 2026-07-29

## Decision

The proposed composition does **not** yet produce a usable scalar reward.
Do not integrate it and do not run GRPO.

The U3 localizer remains a positive result. The failed component is the
assumption that the existing physical channels form one universal verifier
once given coarse predicted windows.

Development only was evaluated. Validation, family holdout, and locked
holdout remain unscored.

## U4-A: Cached RAFT Verifier

U4-A used frozen U3 top-five windows followed by raw RAFT strain and
RAFT-plus-DA3 Procrustes. Classifier logits selected windows and did not enter
the physical score.

| Family | Positive matched margins | Threshold detections | Verified top-1 | Median severity rho |
| --- | ---: | ---: | ---: | ---: |
| bend | 3/5 | 0/5 | 4/5 | 0.40 |
| bulge | 4/5 | 1/5 | 3/5 | 0.40 |
| moving_bend | 2/5 | 1/5 | 5/5 | 0.50 |
| uniform_scale | 4/5 | 0/5 | 5/5 | 0.00 |
| wall_bend | 4/5 | 0/5 | 1/5 | -0.20 |

One of 15 held controls fired. Verdict: **FAIL**.

Artifact:
`artifacts/reward_v3/u3_ranker/composition_396fdba33417.json`

## U4-B: Full Earlier Verifier

U4-B added the channels omitted by the cached proxy:

- direct WAFT strain;
- direct RAFT strain;
- RAFT-plus-DA3 Procrustes;
- RoMa-plus-DA3 Procrustes.

The fixed family-agnostic verifier was the maximum control-normalized physical
alarm over channels, then the maximum over the five U3 proposals.

| Family | Positive matched margins | Threshold detections | Verified top-1 | Median severity rho |
| --- | ---: | ---: | ---: | ---: |
| bend | 3/5 | 0/5 | 4/5 | 0.40 |
| bulge | 4/5 | 1/5 | 3/5 | 0.40 |
| moving_bend | 2/5 | 1/5 | 5/5 | 0.70 |
| uniform_scale | 4/5 | 0/5 | 5/5 | 0.00 |
| wall_bend | 3/5 | 0/5 | 1/5 | -0.20 |

One of 15 held controls fired. Verdict: **FAIL**.

Artifacts:

- `artifacts/reward_v3/u3_ranker/composition_full_d1adedb85b31.json`
- `artifacts/reward_v3/u4_verifier/`

The supplemental feature pass completed 140/140 sequences with 100% finite
coverage. Its controlled first sequence took `0.883 s` incrementally before
adding U3's `0.553 s` p95 path. A full controlled latency run was not performed
after the signal gates failed.

## What Was Misunderstood

The earlier statement that the physical verifier works "given the location"
was too broad. The recorded conditional-detectability matrix used:

1. exact GT object support rather than coarse predicted windows; and
2. the best channel selected separately after knowing each deformation family.

It was an oracle coverage matrix, not one deployable scorer.

U3 does localize strongly, but it predicts overlapping square windows. At
4 px, selected-window deformation density ranges from a few percent to about
42%. A region p90 verifier can therefore be dominated by background,
boundaries, or correspondence failures even when the window satisfies the
localization label.

The fixed channel OR introduces another failure: one noisy channel can win.
In U4-B, RAFT strain won 20/25 primary verified regions, while RoMa Procrustes
won only one. Adding all oracle-winning channels therefore did not reproduce
the oracle matrix.

## Diagnostic, Not A New Gate

After the frozen failure, channels were inspected separately at the
ranker-top-one window:

- WAFT strain had positive matched margins in 5/5 scenes for bend, bulge, and
  uniform scale;
- RoMa Procrustes had positive margins in 4/5 moving-bend scenes;
- no top-one channel solved wall bend;
- using maximum-over-five RAFT strain gave positive wall margins in 5/5
  scenes, but this selection was discovered after the result and did not
  produce threshold detections.

This confirms that physical signal remains, but channel routing and absolute
control calibration are unsolved.

## Recommended Reconsideration

Do not add another hand-selected aggregation. The smallest coherent next
hypothesis is a clip-supervised physical mixture:

1. preserve U3 region proposals;
2. expose the four physical verifier channels plus nuisance validity for each
   proposal;
3. fit one low-capacity, family-blind mixture using matched-control clip loss
   and severity ordering;
4. constrain it to monotone/nonnegative dependence on physical residuals;
5. train and gate at the clip level under nested scene folds.

That test asks the model to learn which physical measurement is trustworthy
in a region while keeping residual magnitude direction fixed. It is a change
in supervision unit, not a larger localization model.

If that route is considered too learned for a reward, the honest alternative
is to stop at U3 as an analysis localizer. The current fixed verifier does not
support a universal production reward.

## Verification

`60` repository tests pass. Feature schemas, sequence alignment,
control-only fold calibration, proposal isolation, missingness, and
configuration-safe artifacts are covered. `git diff --check` passes.
