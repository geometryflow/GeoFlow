# Reward v3 motion-mask experiments

Date: 2026-07-29

## Decision

Use **GMOS-S with its default 0.5-second temporal scale** as the primary
moving-object support candidate. Keep GeoMotion as a secondary diagnostic.
Drop Easi3R for this dataset.

This is a development-only result. Validation, family holdout, and locked
holdout data remain unopened.

## Frozen setup

- Dataset: `artifacts/reward_v3/blenderproc_dataset_v0`
- Split: `development`
- Families: `clean`, `rigid_translate`, `moving_bend`
- Videos: 35 (5 scenes, 80 frames each, 832x480, 16 fps)
- Downstream pairs: `(0,40)`, `(20,60)`, `(39,79)`
- Downstream verifier: direct Torchvision RAFT-Large strain using the exact
  `C_T_SKHT_K_V2` weights from Claude's successful verifier
- Primary thresholds: GMOS-S `0.5`; GeoMotion `0.1`

The dynamic target is the rendered target-object instance for
`rigid_translate` and `moving_bend`, and empty for `clean`.

## Mask localization

Metrics aggregate all pixels from all 80 frames. Precision, recall, and IoU
are over the 30 moving videos. Clean FP is predicted image area over the 5
clean videos.

| Candidate | Precision | Recall | IoU | Clean FP | Pair-source P/R/IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| GMOS-S, stride 2 | **99.00%** | 93.80% | 92.92% | 0.092% | 98.03 / 95.24 / 93.46% |
| GMOS-S, stride 10 | 98.97% | 96.75% | **95.79%** | **0.088%** | 99.17 / 96.02 / 95.26% |
| GeoMotion, threshold 0.1 | 71.63% | **97.42%** | 70.30% | 0.772% | 72.20 / 96.63 / 70.43% |
| GeoMotion, threshold 0.5 | 80.74% | 91.09% | 74.83% | 0.589% | 82.13 / 86.96 / 73.13% |

GMOS-S passes the predeclared localization gate without threshold tuning:
target recall is above 90%, support precision is above 60%, and clean FP is
below 1%.

GeoMotion also passes at its README's `0.1` example threshold, but its masks
contain substantially more background. The `0.5` row is an exploratory
development threshold and misses the 90% recall gate on the three downstream
source frames.

## Unchanged verifier

The score is median pairwise mean RAFT strain inside the supplied support.
Moving-deformation accuracy contains 15 matched comparisons: severities
1, 4, and 16 px in each of 5 scenes.

| Support | Moving deformation | At 4 px | Severity rho | Median margin | Rigid penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rendered support | 80.0% | 100.0% | 1.00 | 0.04381 | 0.22271 |
| GMOS-S, stride 2 | **93.3%** | 100.0% | 1.00 | 0.03993 | 0.21040 |
| GMOS-S, stride 10 | 86.7% | 100.0% | 1.00 | 0.02652 | 0.21294 |
| GeoMotion, threshold 0.1 | 86.7% | 100.0% | 1.00 | **0.06601** | 0.18336 |
| GeoMotion, threshold 0.5 | 86.7% | 100.0% | 1.00 | 0.03910 | **0.14267** |

The rendered-support row reproduces Claude's established result, including
100% at 4 px, rho 1.0, and approximately 0.223 rigid penalty. GMOS-S retains
that behavior and improves overall matched-control accuracy from 80.0% to
93.3%.

The lower GeoMotion rigid penalty should not be read as a better invariant:
its lower-purity support selects a different subset of object pixels. GMOS-S
is the safer support estimator because it recovers almost the complete object
with very little contamination.

## Easi3R rejection

Easi3R/MonST3R attention masks were run on one clean, one rigid, and one
4 px moving-deformation video:

- clean predicted area: 3.51%;
- rigid target precision/recall/IoU: 0/0/0%;
- moving-deformation target precision/recall/IoU: 0/0/0%;
- runtime: 101-141 seconds per 80-frame video.

The masks highlighted unrelated scene regions and had no overlap with the
small target object. A full 35-video run was therefore not justified.

## Runtime and revisions

Per-video inference time excludes one-time model loading:

- GMOS-S: approximately 7 seconds;
- GeoMotion: 24-29 seconds;
- Easi3R: 101-141 seconds.

Official repository revisions:

- GMOS: `99d314acec331bfa3a023042d997a32df37335ec`
- GeoMotion: `efbed8a4e1400277e6780f2bd08a5da0fea52702`
- Easi3R: `146a77d77c863ddd0bd7a559fa35f69722fc3c50`

Downloaded checkpoint SHA-256 values:

- Pi3: `33580e4702ac671558aedeab1148fd08118f7ce45bdbeb99f3e3cf340062875d`
- SAM2 Hiera-L: `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318`
- GMOS-S: `e1bda0a4f70d41ac04614bb6c143749861357bf820fe487484b59c05ee83b18c`
- GeoMotion: `f7c6f33542f3366833b1737380daad08c7e0388786d238cc88db87d6f2f04a42`

## Recommendation

The next step is a **playground-video transfer check**, not reward
redesign:

1. run default GMOS-S on the user-rated rigid and inconsistent videos;
2. inspect masks and measure temporal support stability;
3. feed those masks into the unchanged RAFT-strain term;
4. compare score ordering with the human ratings.

Do not combine GMOS-S and GeoMotion yet. Default GMOS-S already clears the
synthetic gate, is materially faster, has substantially cleaner support, and
needs only its published 0.5 threshold.

## Artifacts

- `scripts/reward_v3/motion_mask_benchmark.py`
- `scripts/reward_v3/geomotion_raw_inference.py`
- `scripts/reward_v3/easi3r_raw_inference.py`
- `scripts/reward_v3/motion_mask_strain_eval.py`
- `artifacts/reward_v3/motion_masks/gmos_s_default/mask_report.json`
- `artifacts/reward_v3/motion_masks/gmos_s_default/strain_report.json`
- `artifacts/reward_v3/motion_masks/gmos_s_stride10/mask_report.json`
- `artifacts/reward_v3/motion_masks/gmos_s_stride10/strain_report.json`
- `artifacts/reward_v3/motion_masks/geomotion_raw/mask_report.json`
- `artifacts/reward_v3/motion_masks/geomotion_raw/strain_report.json`
- `artifacts/reward_v3/motion_masks/geomotion_raw_t05/mask_report.json`
- `artifacts/reward_v3/motion_masks/geomotion_raw_t05/strain_report.json`
