# Reward v3: pre-inference masked MEt3R

Date: 2026-07-29

## Decision

Stop the pre-inference masking experiment at the rendered-support ceiling. Do
not run the full 35-video sweep and do not promote this candidate.

Replacing moving support with an identical neutral fill before MASt3R
inference makes the rigid-motion bias substantially worse. The artificial
hole is itself a global input perturbation, even though it is identical in
both endpoint images and excluded again from the output score.

## Frozen pilot

The pilot uses scene `001000`:

- matched `clean`;
- `rigid_translate`;
- `moving_bend` at 4 px.

It preserves stock MEt3R's successful operating point: nine pairs at an
eight-rendered-frame interval, `288x512` input, MASt3R geometry, DINO/FeatUp
features, and mean cosine dissimilarity.

For each pair and route:

```text
U = source_dynamic OR target_dynamic
image_source[U] = 0 in normalized RGB
image_target[U] = 0 in normalized RGB
score = mean(MEt3R_score_map[overlap AND NOT U])
```

The normalized fill value `0` is neutral gray. No dilation, inpainting,
calibration, or parameter search was used. The three routes are unmasked,
rendered support, and GMOS-S at threshold `0.5`.

## Original-input result

| Route | Clean | Rigid | Moving bend 4 px | Abs. rigid penalty | 4 px margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 0.0167449 | 0.0184196 | 0.0185586 | 0.0016748 | +0.0001390 |
| rendered | 0.0167449 | 0.0218787 | 0.0214901 | 0.0051339 | -0.0003886 |
| GMOS-S | 0.0180066 | 0.0220772 | 0.0217146 | 0.0040706 | -0.0003625 |

Perfect rendered pre-masking increases the rigid penalty by `3.1x` and
reverses the desired deformation preference. The rendered ceiling therefore
fails before GMOS mask quality is relevant.

GMOS-S false positives on the clean sequence are also enough to move the
score by `0.0012618`, about nine times the original positive 4 px margin.
This makes fill-based pre-masking unsuitable for a standalone reward even if
moving-object recall were perfect.

## Interpretation

MASt3R and DINO are not trained with missing-token masks. A constant-filled
region remains a visible set of image tokens with a sharp boundary. Their
global inference propagates that perturbation into pointmaps and features
outside the region that is excluded from the final average.

This test does not prove that a native attention mask or temporally consistent
video inpainting could never work. Those are materially different systems:

- MASt3R and DINO expose no supported inference-time spatial attention mask;
- changing their attention requires architecture work and likely retraining;
- video inpainting adds another generative model and its own geometric
  consistency failure modes.

Neither is a simple extension justified by the current reward evidence.

## Stop condition

The predeclared sequence was rendered ceiling first, then full GMOS and
corruption evaluation only if that ceiling reduced rigid drift. Because the
ceiling instead increased drift and reversed the 4 px margin, the full sweep
was intentionally not run.

## Artifacts

- `scripts/reward_v3/met3r_premasked_static_eval.py`
- `scripts/reward_v3/met3r_premasked_static_report.py`
- `artifacts/reward_v3/met3r_premasked_static_pilot/`
- `tests/test_met3r_masked_static.py`
