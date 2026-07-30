# Reward v3: GeCo mixed-scene routing result

Date: 2026-07-30

## Decision

Do not use pixelwise GMOS-S routing to apply GeCo to the background of a
mixed-motion video. Perfect rendered masks fail the frozen development gate,
and GMOS-S reproduces that ceiling almost exactly.

Use the simpler clip-level policy:

```text
globally static video  -> GeCo structure auxiliary
video with object motion -> GeCo auxiliary disabled
                            GMOS-S + direct RAFT strain candidate
```

This policy still requires a conservative clip-level static/moving decision
and playground transfer testing before training integration. Keep the current
reward as the production default and do not start GRPO from this result.

## Frozen experiment

The 35-video mixed rigid slice contains five scenes with:

- `clean`;
- `rigid_translate`;
- `moving_bend` at 1, 2, 4, 8, and 16 px.

GeCo inference is unchanged:

- rendered frames `0, 20, 39, 40, 60, 79`;
- one joint six-frame VGGT inference;
- UFM pairs `(0,40)`, `(20,60)`, and `(39,79)`;
- median of three pairwise structure means.

Only output validity changes. A GeCo source pixel is retained when it is
outside the source motion mask and its UFM match is outside the target motion
mask.

Three routes were evaluated:

1. `none`: no motion exclusion;
2. `rendered`: exact target-instance support as an analysis ceiling;
3. `gmos_s`: default GMOS-S probability at the fixed `0.5` threshold.

VGGT and UFM always see the untouched RGB frames. This isolates whether
output routing can remove the effect of moving objects after global geometry
inference.

## Predeclared gate

The routed static branch must:

- retain at least 95% of otherwise valid evidence;
- keep median absolute clean-to-rigid drift below 25% of GeCo's static-only
  deformation margin;
- keep median moving-background drift below the same 25% ratio;
- pass the equivalent check at the 4 px operating point.

The reference GeCo margins are `0.0019661` over the full static ladder and
`0.0020156` at 4 px. The corresponding nuisance limits are approximately
`0.000492` and `0.000504`. The centered diagnostic is judged against its own
`1/4/16 px` static margins, `0.0018412` overall and `0.0015569` at 4 px.

## Result

| Score and route | Abs. rigid penalty | Moving drift | Drift at 4 px | Retained valid | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Structure, none | 0.0215210 | 0.0023265 | 0.0053188 | 100.0% | - |
| Structure, rendered | 0.0186508 | 0.0022897 | 0.0053935 | 99.2% | **FAIL** |
| Structure, GMOS-S | 0.0187132 | 0.0022989 | 0.0054047 | 99.3% | **FAIL** |
| Centered, none | 0.0209629 | 0.0019441 | 0.0047321 | 100.0% | - |
| Centered, rendered | 0.0181052 | 0.0022720 | 0.0048203 | 99.2% | **FAIL** |
| Centered, GMOS-S | 0.0181678 | 0.0022799 | 0.0048316 | 99.3% | **FAIL** |

With perfect masking, the rigid penalty is about `9.5x` the median
static-deformation signal. The 4 px moving-background drift is about `2.7x`
the corresponding static 4 px margin. Every scene assigns a higher
background score to `rigid_translate` than to its matched `clean` video.

Subtracting the robust pair-wide median signed depth residual does not fix
the problem. The failure is not one global depth offset.

## Interpretation

GMOS-S is not the problem:

- rendered routing excludes a median `0.80%` of valid pixels;
- GMOS-S excludes `0.73%`;
- their median rigid penalties differ by only `0.000062`;
- their median moving drifts differ by only `0.000009`.

The moving object changes VGGT's jointly inferred cameras and depth throughout
the frame before the score map is produced. Excluding object pixels from the
final mean cannot restore the background geometry that VGGT would have
predicted without the moving object. This is the same estimator/aggregation
coupling previously observed with masked MEt3R.

Pre-inference constant fills are not a viable simple remedy: the earlier
perfect-mask MEt3R ceiling showed that artificial holes themselves perturb
global geometry and reverse deformation margins. Native token masks or video
inpainting would be different research projects, not small reward changes.

## Consequence

The evidence supports two separate operating modes, not two pixelwise terms
inside every clip:

1. For clips with no meaningful object motion, use six-frame GeCo structure
   mean as a low-weight static auxiliary.
2. For clips with object motion, disable GeCo. Use GMOS-S support with the
   direct RAFT-strain deformation candidate and retain an explicit
   motion-preservation constraint.

The dynamic candidate has passed synthetic matched ranking but still assigns
a raw penalty to legitimate perspective-induced rigid motion. Its next test
is transfer to the existing playground ratings and inspection of real-video
GMOS-S masks. Do not interpret this result as making that branch
motion-neutral.

## Reproduction

```bash
CUDA_VISIBLE_DEVICES=0 \
  /home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/geco_mixed_routing_eval.py

/home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/geco_mixed_routing_report.py
```

Artifacts:

- `scripts/reward_v3/geco_mixed_routing_eval.py`
- `scripts/reward_v3/geco_mixed_routing_report.py`
- `artifacts/reward_v3/geco_mixed_routing/`
- `tests/test_geco_mixed_routing.py`
