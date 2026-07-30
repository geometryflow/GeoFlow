# Reward v3: VideoGPA comparison

Date: 2026-07-29

## Decision

Keep the six-frame GeCo structure mean as the experimental static-scene
auxiliary. Add VideoGPA 3DCS as a required paper baseline.

VideoGPA is stronger on full-ladder aggregate accuracy, but GeCo is stronger
at the target 4 px operating point, under benign resampling, and by a small
amount on the existing human ratings. The human difference is not
statistically decisive. Do not fuse the scores or switch the reward based on
this development set.

## What was compared

The official VideoGPA repository was pinned at
`fb86241f38c5324f76b2aedd2cade5c066a981dd`. The comparison uses its:

- ten-frame uniform MP4 sampler;
- `facebook/VGGT-1B` geometry backbone;
- pooled colored point cloud with confidence threshold zero;
- painter's-algorithm reprojection into all ten cameras;
- released `MSE + LPIPS` aggregation.

The released implementation calls the consistency metric without overriding
its `ratio=1` default. A stale docstring says the LPIPS weight is `0.1`; the
executed score and this comparison use weight `1`.

The adapter only adds dataset plumbing, resumable GPU sharding, component
diagnostics, and frozen report statistics. It does not change frame sampling,
geometry inference, rendering, or score aggregation.

## Static synthetic ladder

The full development ladder has 100 matched deformation/control comparisons
across 110 videos.

| Score | Matched accuracy | Accuracy at 4 px | Median severity rho |
| --- | ---: | ---: | ---: |
| **VideoGPA 3DCS, 10 frames** | **86.0%** | 80.0% | **0.90** |
| GeCo structure mean, 6 frames | 80.0% | **95.0%** | 0.80 |

The methods disagree on 24 of 100 comparisons: VideoGPA alone is correct on
15 and GeCo alone on 9. This difference is not decisive under paired
McNemar/binomial testing (`p=0.31`).

At 4 px, GeCo is correct on 19 of 20 comparisons and VideoGPA on 16 of 20.
All three disagreements favor GeCo.

VideoGPA family detail:

| Family | Matched accuracy | Accuracy at 4 px | Median severity rho |
| --- | ---: | ---: | ---: |
| Bend | 92.0% | 100.0% | 0.90 |
| Bulge | 88.0% | 80.0% | 0.90 |
| Uniform scale | 96.0% | 100.0% | 1.00 |
| Wall bend | 68.0% | 40.0% | 0.90 |

VideoGPA's combined result is effectively its LPIPS result: LPIPS also scores
`86% / 80% / 0.90`, while MSE scores `79% / 80% / 0.75`. Approximate rendered
coverage moves in the opposite direction for most object-deformation
families. The useful signal is therefore perceptual reconstruction error, not
a simple count of point-cloud render holes.

## Input robustness

The robustness subset has 60 matched comparisons at 1, 4, and 16 px. Each
method is compared with its own unmodified input result.

| Input | VideoGPA accuracy | VideoGPA at 4 px | GeCo accuracy | GeCo at 4 px |
| --- | ---: | ---: | ---: | ---: |
| Original | **86.7%** | 90.0% | 83.3% | **95.0%** |
| JPEG quality 90 | **71.7%** | 60.0% | 53.3% | 60.0% |
| 0.75x resize and restore | 66.7% | 55.0% | **78.3%** | **85.0%** |

VideoGPA's preference agreement with its original result is `68.3%` under
JPEG and `63.3%` under resizing. GeCo's corresponding values are `55.0%` and
`81.7%`. VideoGPA is less codec-sensitive, but a benign resize changes over a
third of its matched decisions.

The synthetic VideoGPA run follows its official MP4 path, whereas the original
GeCo synthetic run reads source PNGs. Robustness conclusions should therefore
be interpreted within each method. The human comparison below is fully
matched because both methods read the same MP4 files.

## Human-rated videos

Both methods were evaluated on all 1,114 unique videos from rating rounds 1-5.

| Score | All decisive agreement | Nonduplicate agreement |
| --- | ---: | ---: |
| VideoGPA `MSE + LPIPS` | 69.8% on 255/255 | 70.5% on 237/237 |
| VideoGPA LPIPS only | 69.4% on 255/255 | 70.0% on 237/237 |
| **GeCo structure mean** | **73.2% on 254/255** | **72.5% on 236/237** |

On the 236 nonduplicate pairs scored by both methods:

- both are correct on 136;
- GeCo alone is correct on 35;
- VideoGPA alone is correct on 30;
- both are wrong on 35.

GeCo's paired advantage is `2.1` percentage points. Its bootstrap 95%
interval is `[-4.7, +8.9]` points and the paired exact test gives `p=0.62`.
This is evidence of parity, not evidence that GeCo is universally better.
Their per-video score Spearman correlation is only `0.57`, so they do not
measure identical failure modes.

## Practical comparison

| Property | VideoGPA 3DCS | GeCo structure mean |
| --- | --- | --- |
| Core signal | RGB re-render MSE + LPIPS | Cross-view normalized depth error |
| Frames | 10 | 6 |
| Extra model beyond VGGT | VGG16 LPIPS | UFM correspondence/covisibility |
| Output | One global scalar | Dense valid geometry map plus scalar |
| 4 px sensitivity | Weaker | Stronger |
| Resize robustness | Weak | Better |
| JPEG robustness | Better | Weak |
| Human agreement | 70.5% | 72.5% |
| Warm H100 median | 0.44-0.85 s/video | 0.66-0.70 s/video |

VideoGPA is conceptually simpler and is an important baseline. GeCo remains
the better fit for the planned architecture because its signal is explicitly
geometric, spatially localizable, and naturally maskable before aggregation.
VideoGPA's global RGB reconstruction loss mixes geometry, appearance,
sampling coverage, and occlusion. That is acceptable for preference mining
among matched generations, but less clean as a masked static-region reward.

## Scope

These results cover static-scene evaluation. Neither raw score is safe for
mixed rigid-motion videos without routing:

1. infer dynamic support;
2. aggregate the static score only on static support;
3. score deformation inside dynamic support with the motion-conditioned term;
4. retain a motion-preservation constraint.

VideoGPA's paper also constructs filtered offline preference pairs and uses
DPO. That training recipe is separate from whether its raw 3DCS scalar is a
good online reward.

## Reproduction

```bash
# Full static ladder
CUDA_VISIBLE_DEVICES=0 \
  /home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/video_gpa_static_eval.py --protocol full

/home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/video_gpa_static_report.py --protocol full

# Robustness subset
CUDA_VISIBLE_DEVICES=0 \
  /home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/video_gpa_static_eval.py --protocol robustness

/home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/video_gpa_static_report.py --protocol robustness

# Human transfer
CUDA_VISIBLE_DEVICES=0 \
  /home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/video_gpa_rated_eval.py

/home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/video_gpa_rated_report.py
```

Main artifacts:

- `artifacts/reward_v3/video_gpa_static/`
- `artifacts/reward_v3/video_gpa_rated/`

Upstream sources:

- paper: <https://arxiv.org/abs/2601.23286>
- code: <https://github.com/Hongyang-Du/VideoGPA>

The VideoGPA repository currently has no top-level license file. Its bundled
VGGT dependency and weights are CC BY-NC 4.0. Treat this integration as
research-only unless licensing is clarified.
