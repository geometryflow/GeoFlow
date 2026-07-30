# U3 Frozen Protocol: Latency-Bounded Region Ranker

Date frozen: 2026-07-29, before U3 nuisance-feature extraction or training.
Scope: development split only. Validation, family holdout, and locked holdout
remain sealed.

## Question

Can one low-capacity, latency-bounded model combine local geometric signal and
estimator-nuisance covariates to rank genuinely deforming regions above scene
clutter under leave-one-scene-out transfer?

A failure closes only this fixed-window representation, feature schedule, and
capacity class. It does not prove that all localization is impossible.

## Shipping Schedule

- Fixed windows: the existing 452 windows at scales 64/128/256.
- Anchor: 39.
- Horizon: 40 only.
- Correspondence model: direct forward/backward RAFT-Large.
- DA3 depth, pose, and confidence are reused from the current reward.
- No WAFT extension, RoMa, SAM, RoMo, RGB embeddings, or anchor identity.

The initial two-anchor schedule (`0,39`) measured `1.439 s` incremental on its
first exact smoke sequence and therefore failed the latency gate before
training. Per the predeclared fallback, the final schedule is anchor 39 only
and requires two RAFT calls per video. It must be timed on 30 development
videos (60 measured RAFT calls) before training. The shipping gate is p95
incremental wall time <= 0.9 seconds after DA3, with CUDA synchronization.
No localization result was used to choose this schedule.

The exact one-anchor implementation with per-window Sampson RANSAC measured
`0.988 s` p95 over 32 post-warmup videos/64 RAFT calls and failed the gate.
Sampson is therefore omitted from the final feature set: it is the only
non-batched per-window estimator (452 OpenCV RANSAC fits per video). This
pruning decision is latency-only and was made before U3 labels were joined or
any ranker was trained. The reduced extractor must pass the identical timing
protocol before training.

## Features

Geometric signals at the frozen anchor/horizon:

1. RAFT strain p90;
2. local 3D Procrustes residual p90.

One GT-free nuisance pass adds:

1. cycle-error p90;
2. cycle-valid fraction;
3. observed RAFT flow mean;
4. DA3-rigid flow mean;
5. RAFT-vs-rigid residual p90;
6. DA3 depth-gradient mean;
7. DA3 depth-valid fraction and log-depth standard deviation;
8. DA3 confidence mean;
9. grayscale structure energy mean.

An intermediate all-quantile nuisance implementation measured `0.959 s` p95
and failed. The final nuisance summaries avoid repeated per-window sorting
unless a tail statistic is directly deformation-relevant. This second
pruning is also latency-only and precedes all training.

Final timing result:

```text
32 post-warmup videos
64 measured RAFT calls
p50 0.361 s
p90 0.482 s
p95 0.553 s
max 0.646 s
peak allocated GPU memory 8.9 GiB
```

The latency gate passes. The machine-readable report is
`artifacts/reward_v3/u3_timing_final2/timing_a39/timing_report.json`.

Deterministic covariates are normalized border distance and scale one-hot.
Every fallible continuous feature receives a missingness indicator.

Continuous channels are normalized independently per `(video, scale,
channel)` using median/MAD over all windows at that scale,
then clipped to `[-10, 10]`. Missing values are imputed and all columns are
standardized from the training scenes only. Bounded fractions, border
distance, scale one-hot, and missingness remain in their natural units before
the final training-fold standardization.

## Region Labels

Labels use D1 pairwise non-rigid displacement after rigid transport at tau
`1 px`, intersected with source visibility, target visibility,
rigid-prediction visibility, and the complement of the raster-uncertain band.

A region is relevant iff all hold:

```text
active_pixel_count >= 100
active_pixel_fraction >= 0.01
active_displacement_mass_recall >= 0.10
```

These constants were selected from D1 geometry only. At nominal severity
4 px they retain at least one positive region for every family in every one
of the five development scenes.

Continuous active mass recall and density are retained for diagnostics.

## Training Rows And Weights

- Every sequence receives equal total classification weight.
- Within a deformation sequence, positive and negative rows each receive half
  the sequence mass when both exist.
- Within each class, mass is divided equally over scale groups.
- Control sequences assign all mass to negatives, balanced over anchor/scale.
- Training rows are deterministically capped at 24 positives and 24 negatives
  per `(sequence, scale)`.
- Every sampled positive is paired with the same region, anchor, and scale
  from its matched control sequence.

Loss:

```text
weighted BCE + mean(softplus(-(score_deformation - score_control)))
```

Pair coefficient is fixed at 1 and margin at 0.

## Model Selection

Candidates:

- linear scorer, L2 in `{1e-3, 1e-2}`;
- one-hidden-layer MLP, 16 ReLU units, dropout 0.2, L2 in
  `{1e-4, 1e-3}`.

Each outer fold holds out one of the five development scenes. Candidate
selection uses inner leave-one-scene-out CV over the four training scenes.
The selection objective is median 4 px AP lift over all inner
scene/family cells; ties prefer the linear model, then stronger L2. Training
uses full-batch Adam with fixed deterministic seeds. The linear model uses
160 epochs at learning rate `0.03`; the MLP uses 200 epochs at learning rate
`0.01`. L2 is applied to weight matrices only. The classification and paired
ranking losses have coefficients 1 and 1. Exactly one selected model produces
each outer-fold prediction. These optimizer constants were frozen after
feature extraction and before labels were joined or any model was fitted.

## Operating Threshold

For each outer model, compute one maximum score per training control clip.
The threshold is the maximum of those clip maxima plus `1e-6`. Test events
are also clip maxima. Region quantiles are never used as clip thresholds.

## Primary Gates

For every family at nominal severity 4 px:

1. median outer-scene AP lift >= 5;
2. median outer-scene AP >= 0.20;
3. at least 4/5 scenes have AP lift >= 3;
4. no scene has AP lift < 1;
5. top-five localization hits in at least 4/5 scenes;
6. positive clips exceed the fold control threshold in at least 4/5 scenes.

Global gates:

1. zero of 15 held-out development control clips exceeds its fold threshold;
2. one selected pipeline passes all five families;
3. synchronized p95 incremental latency remains <= 0.9 seconds.

Diagnostics only: severities 2/8/16, tau 0.5/2, mass recall/density, selected
model stability, feature missingness, and unrefined fold metrics.

## Stop/Pivot Rule

No post-result feature, threshold, label, model, or gate mutation is allowed
for this run. On failure:

1. do not integrate a v3 reward or run GRPO;
2. preserve the negative result for this representation;
3. reconsider the objective and supervision unit before approving a larger
   model. Candidate pivots must introduce a materially different hypothesis,
   such as temporal object tracks, artifact-scale real-video supervision, or
   training the generator against pairwise geometric constraints directly.
