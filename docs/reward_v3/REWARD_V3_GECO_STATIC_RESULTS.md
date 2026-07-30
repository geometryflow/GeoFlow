# Reward v3: GeCo static-scene result

Date: 2026-07-29

> Update, 2026-07-30: pixelwise GeCo routing on mixed-motion videos failed
> even with perfect rendered object masks. GeCo remains the static-only
> candidate and must be disabled for clips containing object motion. See
> `REWARD_V3_GECO_MIXED_ROUTING_RESULTS.md`.

## Decision

Use the six-frame GeCo **structure mean** as the leading experimental
auxiliary only for globally static clips. Keep the current reward as the
training default.

The mixed-scene routing test failed at the perfect-mask ceiling. Do not apply
GeCo to the nominally static background of clips containing object motion.

## Score

Sample rendered frames `0, 20, 39, 40, 60, 79`. Run VGGT once on all six
frames, then evaluate pairs `(0, 40)`, `(20, 60)`, and `(39, 79)`.

For each source pixel, VGGT depth and camera poses predict its target-frame
depth. The pair error is

```text
abs(sample(D_target, projected_pixel) - projected_depth) / D_source
```

Average this error over valid pixels and take the median of the three pair
means. Validity uses the unchanged GeCo rules:

- UFM covisibility greater than `0.5`;
- valid in-frame reprojection;
- VGGT confidence above both `0.2` and its framewise 20th percentile;
- GeCo's relative-depth occlusion rule.

The inconsistency is this nonnegative scalar; the reward is its negative.
There is no learned ranker, deformation class, target mask, or synthetic
calibration.

## Synthetic development result

The full five-severity ladder contains 110 static sequences from five scenes.

| Candidate | Matched accuracy | Accuracy at 4 px | Median severity rho |
| --- | ---: | ---: | ---: |
| Current reward, stride 2 | 40.0% | 45.0% | 0.50 |
| Epipolar | 50.0% | 50.0% | 0.50 |
| MEt3R | 75.0% | 95.0% | 0.50 |
| **GeCo six-frame structure mean** | **80.0%** | **95.0%** | **0.80** |

On the exact `1/4/16 px` subset used by the MEt3R robustness protocol, GeCo
scores `83.3%`, `95.0%`, and `1.00`, respectively.

At 4 px, bend, bulge, and uniform scale are correct in `5/5` scenes.
Wall bend is correct in `4/5`.

Pairwise VGGT inference is worse (`59%` structure-mean matched accuracy and
`70%` at 4 px). Joint sparse context is therefore part of the selected
recipe.

## Input robustness

| Input | Matched accuracy | Accuracy at 4 px | Median severity rho |
| --- | ---: | ---: | ---: |
| Original PNG | 83.3% | 95.0% | 1.00 |
| JPEG quality 90 | 55.0% | 60.0% | 0.50 |
| 0.75x resize and restore | 78.3% | 85.0% | 1.00 |

The score is substantially more stable to resampling than MEt3R, but it is
not codec-invariant. JPEG changes VGGT geometry spatially, not merely by one
global depth bias:

- subtracting the pairwise median signed depth residual did not help;
- fixed 0.75x preprocessing raised JPEG 4 px accuracy only to `70%`;
- 0.5x preprocessing destroyed the deformation signal;
- mild Gaussian blur left JPEG accuracy at `60%`;
- raw/downsample two-scale aggregation also topped out at `70%`.

Do not add any of those corrections. Score raw training tensors at one fixed
resolution and retain the JPEG result as a known limitation.

## Human transfer

The same six-frame score was run on all 1,114 videos from rating rounds 1-5.
This set is not static-only and raw agreement is known to be motion-confounded,
so this is a transfer sanity check rather than a selection target.

| Cue | Scored decisive pairs | Agreement |
| --- | ---: | ---: |
| GeCo motion mean | 251/255 | 68.1% |
| **GeCo structure mean** | **254/255** | **73.2%** |
| Centered structure mean | 254/255 | 72.0% |
| GeCo fused mean | 254/255 | 69.7% |

Structure agreement is `72.5%` after excluding duplicated rating pairs. It is
in the saturated range of the existing predictors and shows no catastrophic
real-video transfer failure. It is not evidence that GeCo should replace the
motion-neutral reward.

## Runtime

On an H100:

- warm median: `0.66-0.70 s` per clip;
- warm p90: about `1.1-1.6 s` per clip;
- initial model load: about `14 s` after checkpoints are cached;
- measured peak allocation: about `9.2 GiB`.

Only six frames and three UFM pairs are evaluated. The official all-pairs
sliding-window evaluator is unnecessary for this use.

## Mixed-scene boundary

The selected score assumes the evaluated support is static. Unmasked rigid
object translation raises it, and output masking does not solve the problem.
Perfect rendered masks leave a median rigid penalty of `0.01865`, about
`9.5x` the median static-only deformation margin. GMOS-S gives `0.01871`.

Use clip-level routing instead:

1. enable GeCo only when the complete clip is classified as globally static;
2. otherwise set the GeCo auxiliary to zero;
3. use GMOS-S plus the direct-RAFT-strain candidate on moving support;
4. retain an explicit motion-preservation term or constraint.

The clip-level classifier and dynamic real-video transfer remain pending.

## Reproduction

```bash
# Full development comparison
CUDA_VISIBLE_DEVICES=0 \
  /home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/geco_static_eval.py \
  --geometry-context six-frame

/home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/geco_static_report.py \
  --geometry-context six-frame

# Human transfer
CUDA_VISIBLE_DEVICES=0 \
  /home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/geco_rated_eval.py

/home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/geco_rated_report.py
```

Main artifacts:

- `artifacts/reward_v3/geco_static/`
- `artifacts/reward_v3/geco_static_robustness/`
- `artifacts/reward_v3/geco_static_centered/`
- `artifacts/reward_v3/geco_static_canonical/`
- `artifacts/reward_v3/geco_rated/`

Upstream sources:

- paper: <https://arxiv.org/abs/2512.22274>
- code: <https://github.com/ShixuanGu/GeCo>
- local revision: `2bb2ea9eff85c15c8d8c38d36ae96da6a8e5d646`

License note: the bundled VGGT code and weights are CC BY-NC 4.0. The GeCo
repository currently has no top-level license file. Treat this integration as
research-only unless licensing is clarified.
