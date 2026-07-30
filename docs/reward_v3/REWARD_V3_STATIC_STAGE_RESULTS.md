# Reward v3 static-world stage: development result

Date: 2026-07-29

## Strict diagnostic result

The simple static-world formulation passes with exact inputs and fails when
exact correspondence is replaced by direct RAFT. Do not run validation,
family holdout, locked holdout, reward integration, or GRPO.

This is a positive formulation result and a negative result under the original
absolute operating-point gate. That gate is useful for locating failure, but
it is stricter than the practical objective of improving a modular reward.

## Formulation

The candidate fits one robust global 3D similarity transform to dense
correspondences, reprojects the aligned source points, subtracts a robust
per-video noise floor, pools residuals in 16 px patches, and averages the worst
2% coherent patches. It uses no deformation labels, semantic classes, family
routing, or object masks.

Two temporal versions were evaluated:

- one late 40-frame pair;
- the median of fixed 20-frame windows 19--39, 39--59, and 59--79.

## Exact-input ceiling

### One 40-frame pair

| Family | Positive margins | Threshold detections | Median severity rho |
| --- | ---: | ---: | ---: |
| bend | 5/5 | 5/5 | 1.00 |
| bulge | 5/5 | 5/5 | 1.00 |
| uniform_scale | 5/5 | 5/5 | 1.00 |
| wall_bend | 5/5 | 5/5 | 1.00 |

Control-transfer events: 0. Verdict: **PASS**.

### Median of three 20-frame windows

| Family | Positive margins | Threshold detections | Median severity rho |
| --- | ---: | ---: | ---: |
| bend | 5/5 | 5/5 | 1.00 |
| bulge | 5/5 | 5/5 | 1.00 |
| uniform_scale | 5/5 | 5/5 | 0.97 |
| wall_bend | 5/5 | 5/5 | 0.97 |

Control-transfer events: 0. Verdict: **PASS**.

The global fit does not explain deformation away, and broad wall deformation
is detectable. The mathematical static-world statistic is therefore adequate
for this benchmark.

## RAFT correspondence degradation

Depth remains exact in this cell.

### One 40-frame pair

| Family | Positive margins | Threshold detections | Median severity rho |
| --- | ---: | ---: | ---: |
| bend | 3/5 | 1/5 | -0.30 |
| bulge | 2/5 | 1/5 | -0.10 |
| uniform_scale | 1/5 | 1/5 | 0.00 |
| wall_bend | 1/5 | 1/5 | -0.10 |

Control-transfer events: 2. Verdict: **FAIL**.

Only about 7% to 10% of pixels remain cycle-valid at 40 frames in the
development controls. The worst coherent patches are consequently dominated
by correspondence failures.

### Median of three 20-frame windows

| Family | Positive margins | Threshold detections | Median severity rho |
| --- | ---: | ---: | ---: |
| bend | 4/5 | 2/5 | 0.60 |
| bulge | 2/5 | 0/5 | 0.60 |
| uniform_scale | 3/5 | 1/5 | 0.30 |
| wall_bend | 3/5 | 0/5 | 0.20 |

Control-transfer events: 2. Verdict: **FAIL**.

The temporal median suppresses catastrophic 40-frame tails and improves bend,
but does not recover absolute calibration or severity ordering.

## RoMa pilot

RoMa was tested as a matcher substitution without changing the geometry.
Its target-region EPE is favorable in the existing flow bakeoff, but false
background matches still dominate the maskless spatial tail. In the
scene-001000 pilot, 40-frame scores were roughly 38 to 43 px and did not order
severity. A full run was stopped because the failure occurred before the
predeclared gate.

## Conclusion

The remaining static-stage problem is correspondence confidence, not reward
mathematics, depth, model capacity, or visual realism. DA3 degradation is not
run because the exact-depth correspondence cell already fails.

## Comparative interpretation

For the practical objective, compare methods by matched-control ranking and
severity ordering rather than requiring every scene to cross one absolute
threshold. On the common development subset at severities 1/4/16:

| Method | Matched accuracy | Accuracy @4 px | Median severity rho |
| --- | ---: | ---: | ---: |
| Current reward, stride 2 | 40.0% | 45.0% | 0.50 |
| Epipolar | 50.0% | 50.0% | 0.50 |
| MEt3R | 75.0% | 95.0% | 0.50 |
| Global Sim3 + RAFT + temporal median | 68.3% | 60.0% | 0.75 |

The new term already improves over the current reward and Epipolar and has the
best severity ordering. It does not yet beat MEt3R on raw matched direction,
so the strongest-baseline claim is not established. The useful result is that
it provides complementary, physically interpretable signal through a stable
interface that can directly inherit better depth and correspondence models.

### MEt3R robustness follow-up

Stock MEt3R was promoted to the static candidate and tested under a frozen
input-robustness protocol. Its original 95% matched accuracy at 4 px falls to
75% after JPEG quality 90 and 50% after a 0.75x resize/restore operation.
The nuisance-induced scalar drift is 6x to 25x larger than the median
deformation margin. A three-window 20-frame variant recovers perfect median
severity ordering but only 55% original-input accuracy at 4 px.

Both candidates fail the predeclared development robustness gate, so
validation remains unopened. Combined with MEt3R's previously measured
`rho=-0.90` motion bias and below-chance confirmed anti-motion performance,
this rules out direct training integration. MEt3R remains the mandatory
static comparison baseline. The full decision is recorded in
`REWARD_V3_MET3R_DECISION.md`.

The next candidate should provide persistent tracks with calibrated visibility
or confidence. It must be evaluated with this same frozen geometric score:

1. exact depth plus estimated tracks;
2. no GT target support or deformation mask;
3. fixed three-window temporal median;
4. the same scene-held-out gates;
5. report valid coverage and GT EPE before reward scores.

Future candidates should be judged by reproducible improvement over the
current reward and strongest baselines, latency, and real-video transfer. The
absolute synthetic gate remains a diagnostic rather than a requirement for
use as a low-weight auxiliary reward.

## Artifacts

- `artifacts/reward_v3/static_stage/gt_development_report_350b131b8535.json`
- `artifacts/reward_v3/static_stage/gt_development_temporal_report_b28f6221b702.json`
- `artifacts/reward_v3/static_stage/raft_gt_depth_development_report_cecc9413ab02.json`
- `artifacts/reward_v3/static_stage/raft_gt_depth_development_temporal_report_c151bf0098e2.json`
- `artifacts/reward_v3/static_stage/static_comparison.json`
- `artifacts/reward_v3/met3r_static/met3r_static_development_report.json`
- `artifacts/reward_v3/met3r_static/met3r_static_windows20_development_report.json`
