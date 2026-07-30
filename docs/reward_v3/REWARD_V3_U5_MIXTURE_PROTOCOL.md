# U5 Frozen Protocol: Clip-Supervised Physical Mixture

Date frozen: 2026-07-29, before fitting or inspecting any U5 prediction.
Scope: development split only.

## Question

Can one family-blind, low-capacity gate learn which established physical
measurement is trustworthy inside U3 proposals while preserving monotonic
dependence on physical inconsistency?

This tests the smallest coherent response to U4. It does not change the
localizer, add RGB, or allow an unconstrained learned reward.

## Proposals

- Five windows per clip.
- For an outer held scene, use its saved frozen U3 outer model.
- For every outer-training scene, refit the already selected U3
  `mlp_l2_0.0001` pipeline on the other three outer-training scenes and
  generate cross-fitted proposals.
- No U5 training clip is proposed by a localizer trained on that clip's scene.
- U3 logits select windows only and do not enter the U5 scalar.

## Inputs

Physical residuals per proposal:

1. direct WAFT strain p90;
2. direct RAFT strain p90;
3. RAFT-plus-DA3 Procrustes p90;
4. RoMa-plus-DA3 Procrustes p90.

Each physical channel is median/MAD normalized per scale from the 12 outer
training-control clips and clipped to `[-10, 10]`.

The gate sees the U3 nuisance and deterministic covariates after an
outer-training-fold-only transform. It does not see the two U3 physical
channels `strain_p90` or `proc_p90`. Physical-channel missingness indicators
may enter the gate.

## Model

A single linear gate maps nuisance covariates to four channel logits:

```text
w_region = softmax(A * nuisance_region + b)
e_channel = softplus(clipped_physical_z)
V_region = sum_c w_region,c * e_region,c
V_clip = smooth_max_beta=4(V_region over five proposals)
```

The channel weights are nonnegative and sum to one. Because the gate cannot
see physical residual magnitudes, `V_region` is nondecreasing in every
physical channel for fixed nuisance inputs.

The only other learned scalar is a BCE offset used during training. It does
not enter the reported physical clip score.

## Training

One fixed model per outer fold:

- full-batch Adam;
- 500 epochs;
- learning rate `0.02`;
- L2 `1e-3` on the gate weight matrix;
- deterministic fold seed.

Loss coefficients are all one:

```text
balanced clip BCE
+ matched-control softplus ranking
+ adjacent-severity softplus ranking
+ L2
```

Clip BCE and matched-control ranking use controls as negatives and
deformations at nominal severities 4/8/16 as positives. Severity ranking uses
all adjacent levels in `1 < 2 < 4 < 8 < 16` within each scene/family.

There are no model candidates or hyperparameter selection.

## Evaluation

The physical clip score excludes the BCE offset. For each fold, the operating
threshold is the maximum cross-fitted training-control clip score plus
`1e-6`.

Primary 4 px per-family gates:

1. positive matched-control margin in at least 4/5 scenes;
2. threshold detection in at least 4/5 scenes;
3. the highest-scoring proposal is D1-label-relevant in at least 4/5 scenes;
4. median within-scene severity Spearman correlation at least 0.5.

Global gates:

1. zero of 15 held development controls fires;
2. every family passes;
3. integrated incremental p95 at most 0.9 seconds.

Signal and latency are reported separately. A signal failure stops without a
new latency run.

## Stop Rule

No architecture, loss, severity subset, proposal count, channel list, or gate
may change after U5 predictions are inspected. Failure closes this
fixed-window, low-capacity learned-routing route on the current renderer.
Do not run GRPO.
