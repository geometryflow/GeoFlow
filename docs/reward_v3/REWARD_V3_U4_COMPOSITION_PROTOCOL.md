# U4 Frozen Protocol: Learned Proposals, Geometric Verification

Date frozen: 2026-07-29, before inspecting any composed verifier score.
Scope: development split only. Validation, family holdout, and locked holdout
remain sealed.

## Question

Does the successful U3 localizer provide enough spatial routing for the
existing physical deformation signals to produce a useful video score?

U3 classifier logits are proposal scores only. They are never added to,
multiplied into, or thresholded as the final inconsistency score.

## Proposal Stage

- Reuse each frozen U3 outer-fold model and fold transform.
- Score every window in a clip.
- Select exactly the five highest-ranked windows.
- Do not threshold probabilities, tune proposal count, suppress overlaps, or
  use labels during proposal generation.

Five proposals are fixed because top-five localization was a predeclared U3
metric, before U3 predictions were inspected.

## Verification Stage

Use the raw, GT-free long-baseline measurements already produced by the
feature pass:

1. RAFT-flow strain p90;
2. local 3D Procrustes residual p90 from RAFT correspondences and DA3 lifts.

For each outer fold and each channel/scale, estimate median and MAD from all
windows of the 12 training-control clips. Convert a raw residual `x` to:

```text
z = (x - median_control) / (1.4826 * MAD_control + 1e-6)
```

The physical verifier score for a proposal is:

```text
V_region = max(z_strain, z_procrustes)
```

The clip inconsistency is:

```text
V_clip = max(V_region over the five U3 proposals)
```

This is a fixed OR over two physical deformation alarms. Missing channels are
ignored; a proposal is invalid only if both are missing. The U3 score has no
role after selecting the five windows.

For each outer fold, the operating threshold is the maximum `V_clip` among
the 12 training controls plus `1e-6`.

## Evaluation

Primary severity is nominal 4 px. For each family and held scene, compare the
deformation clip with its motion-matched control:

```text
clean             for bend/bulge/uniform_scale
rigid_translate   for moving_bend
wall_clean        for wall_bend
```

Per-family gates:

1. positive matched-control margin in at least 4/5 scenes;
2. 4 px deformation exceeds the fold control threshold in at least 4/5
   scenes;
3. the physically highest-scoring proposal is label-relevant in at least 4/5
   scenes;
4. median within-scene Spearman correlation over severities 1/2/4/8/16 is at
   least 0.5.

Global gates:

1. zero of 15 held-out development controls exceeds its fold threshold;
2. one fixed composition passes every family;
3. U3 feature latency remains at most 0.9 seconds p95.

Region labels are diagnostics only and never affect proposals, calibration,
or scores.

## Interpretation

A pass justifies implementing the same proposal/inclusion behavior on the
spatial maps inside the reward worker, followed by validation and real-video
checks. It does not authorize GRPO.

A failure means top-five localization is insufficient for this particular
raw two-channel verifier and max aggregation. Preserve the result and inspect
whether the verifier, rather than localization, is the failing stage before
changing model capacity.
