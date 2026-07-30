# Reward v3: static-background mask routing

Date: 2026-07-29

## Decision

The proposed static/dynamic routing is mathematically correct, and GMOS-S is
accurate enough to implement it. None of the tested production correspondence
backends is accurate and selective enough to turn Claude's static-world
formulation into a production reward.

Do not integrate the static branch or run GRPO from this result. Keep the
GMOS-S plus direct-RAFT-strain dynamic branch as the positive candidate, and
stop swapping flow and tracking backends for the current worst-tail statistic.
The remaining static problem is estimator/aggregation coupling, not masking.

## Experiment

The frozen development rigid-motion slice contains:

- five `clean` videos;
- five matched `rigid_translate` videos;
- 25 `moving_bend` videos at 1, 2, 4, 8, and 16 px.

Every video was evaluated at pairs `(0,40)`, `(20,60)`, and `(39,79)`, with
the median pair score reported. Claude's static score was unchanged: robust
global Sim(3), reprojection residual, robust noise subtraction, 16 px patches,
and the worst 2% coherent patch tail.

Three routes were compared:

1. `none`: no motion masking;
2. `rendered`: rendered object support as an analysis ceiling;
3. `gmos_s`: default GMOS-S probabilities thresholded at `0.5`.

A correspondence enters the static score only when its source pixel and its
matched target pixel are both outside the selected motion mask. No mask
dilation, threshold search, score calibration, or family routing was used.

## Result

| Correspondence | Route | Median abs. rigid penalty | Reduction | Median moving-background drift | Drift at 4 px |
| --- | --- | ---: | ---: | ---: | ---: |
| Rendered GT | none | 14.941269 | - | 1.059492 | 1.059492 |
| Rendered GT | rendered mask | 0.003091 | 99.98% | 0.002399 | 0.000564 |
| Rendered GT | GMOS-S | 0.003097 | 99.98% | 0.003081 | 0.020358 |
| RAFT + GT depth | none | 16.141284 | - | 0.654236 | 0.446793 |
| RAFT + GT depth | rendered mask | 4.751488 | 70.56% | 3.107185 | 3.149614 |
| RAFT + GT depth | GMOS-S | 4.753480 | 70.55% | 3.109764 | 4.823740 |
| RAFT + strict MFTIQ | GMOS-S | 0.139769 | 54.10% | 0.056729 | 0.111010 |
| RAFT + native MFTIQ | GMOS-S | 0.966452 | 94.10% | 0.184122 | 0.144435 |
| RoMa + GT depth | GMOS-S | 2.806015 | -15.38% | 2.437706 | 2.878258 |
| CoTracker3 + GT depth | GMOS-S | 5.586159 | -7.99% | 0.679688 | 0.861135 |
| TAPNext++ + GT depth | GMOS-S | 4.285155 | 65.64% | 0.137497 | 0.201780 |

Lower is better. The rigid penalty is the absolute difference between matched
`rigid_translate` and `clean` scores. Moving-background drift is the absolute
difference between a masked `moving_bend` score and its matched rigid control;
the static branch should be insensitive to deformation inside the excluded
object.

## Interpretation

### The routing formulation passes

With exact correspondence, GMOS-S is effectively identical to rendered
support on the rigid control. It reduces the median false rigid penalty from
`14.94` px to `0.00310` px. This confirms the intended decomposition:

```text
static support  = correspondence valid AND NOT source-motion
                                       AND NOT matched-target-motion
dynamic support = GMOS-S motion support
```

GMOS-S has some boundary leakage on deforming objects, including one 16 px
outlier, but that is not the dominant current failure.

### The estimated static backend fails

With direct RAFT correspondence, even rendered support leaves a median
`4.75` px rigid penalty and `3.11` px background drift. GMOS-S produces almost
the same result, which isolates the failure to background correspondence
confidence rather than motion-mask quality.

The spatial tail is unstable because a small number of false but cycle-valid
RAFT matches dominate the worst coherent patches. This reproduces Claude's
earlier static-stage diagnosis under the newly correct motion routing.

### Backend substitutions do not close the gap

The correspondence backend was changed without changing the geometry,
alignment, patch size, tail, pair schedule, or GMOS-S threshold.

| Backend | Median base-valid coverage | Median time/video | Outcome |
| --- | ---: | ---: | --- |
| RAFT cycle | 7.65% | 0.82 s | 4.75 px rigid penalty |
| RAFT + strict MFTIQ quality | 0.67% | 1.09 s | Low error, unsafe evidence coverage |
| RAFT + native MFTIQ occlusion | 3.78% | 1.09 s | 0.97 px rigid penalty; deformation gate fails |
| RoMa native certainty | 12.98% | 2.00 s | 2.81 px rigid penalty |
| CoTracker3 native visibility | 35.93% | 6.96 s | 5.59 px rigid penalty |
| TAPNext++ visibility and certainty | 35.74% | 4.92 s | 4.29 px rigid penalty |

The strict MFTIQ number is not a viable win: fewer than 1% of dense source
pixels survive at the median, and two videos lose one of the three temporal
pairs. The less selective native-occlusion variant is the strongest
deployable rigid result, but it fails the frozen static-deformation test:

| Family | Positive margins | Threshold detections | Median severity rho |
| --- | ---: | ---: | ---: |
| bend | 4/5 | 2/5 | -0.40 |
| bulge | 1/5 | 0/5 | 0.10 |
| uniform_scale | 3/5 | 0/5 | 0.60 |
| wall_bend | 1/5 | 1/5 | 0.70 |

There were two control-transfer events. Confidence filtering therefore trades
false rigid penalties for lost or unstable deformation evidence rather than
solving both requirements.

The prior long-baseline bakeoff also rejected WAFT and AllTracker: WAFT had
about 18.0 px EPE at 40 frames, while AllTracker had about 9.0 px EPE and
added no deformation-coverage cell beyond RAFT plus RoMa at much higher cost.
They were not repeated in this routed protocol.

## Consequence

The current evidence supports this modular state:

- **Motion support:** GMOS-S passes.
- **Dynamic deformation verifier:** direct RAFT strain inside GMOS-S passes
  the synthetic moving-object test.
- **Static mathematical statistic:** passes with exact inputs.
- **Static production backend:** fails across RAFT, MFTIQ, RoMa, CoTracker3,
  TAPNext++, and the prior WAFT/AllTracker evidence.

Do not run another generic flow/tracker substitution. The next design
discussion should change the static branch itself. The simplest defensible
options are:

1. ship only the already-passing GMOS-S plus RAFT-strain dynamic branch and
   leave the static auxiliary at zero weight;
2. replace the worst-tail static aggregation with a confidence-aware statistic
   whose effective support cannot collapse below a declared floor;
3. route candidate regions first and verify them locally, reusing GMOS-S and
   the existing strain/Procrustes maps.

Option 1 is the current recommendation. It is the smallest design supported by
the evidence and leaves a clean interface for future correspondence models.
MEt3R remains a comparison baseline, not a training-reward component, because
its static ranking is input-fragile and it has measured motion bias.

## Artifacts

- `scripts/reward_v3/static_mask_routing_eval.py`
- `scripts/reward_v3/mftiq_quality.py`
- `scripts/reward_v3/static_cotracker_routing_eval.py`
- `scripts/reward_v3/static_tapnext_routing_eval.py`
- `scripts/reward_v3/static_mask_routing_report.py`
- `artifacts/reward_v3/static_mask_routing/report.json`
- `artifacts/reward_v3/static_mask_routing/report.md`
- `artifacts/reward_v3/static_stage/raft_mftiq_gt_depth_development_report_a78274ce0fc6.md`
- `tests/test_static_mask_routing.py`

MFTIQ is research-only under CC BY-NC-SA 4.0. TAPNext++ code and checkpoint
are Apache-2.0.
