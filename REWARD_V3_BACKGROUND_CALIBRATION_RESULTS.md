# MonST3R robust background calibration: development result

Date: 2026-07-30. Executed exactly per REWARD_V3_DYNAMIC_BACKBONE_HANDOFF.md:
cached `monst3r_global_100` / `monst3r_global_300` geometry only, rendered
oracle masks, static-only UFM calibration support, unchanged GeCo scoring
formula, frozen 35-video mixed + 20-video static-probe protocol, frozen gates.

Verdict: **no variant passes; both corrections make the margin-normalized
gate WORSE. Decision rule 4 applies** (stop adding geometry backbones /
calibrations; reconsider the mixed-static score as a relative,
control-normalized signal).

## Implementation notes (verified)

- The `raw` variant reproduces the backbone-bakeoff scores bit-for-bit
  (checked on stored rows), so the calibrated variants are directly
  comparable to the bakeoff.
- PnP (EPnP+RANSAC, 2 px, LM refine): 105/105 pairs succeed, median ~2900
  inliers (56% fraction). Depth scales are tight and family-independent
  (0.93-0.98 across clean / rigid / moving alike). Calibration costs
  0.02 s/pair. The calibration is mechanically healthy — the failure below
  is not a fitting failure.
- Full suite: 124 tests pass (6 new for the calibration math).

## Gate table (structure cue; centered in the JSON report)

Nuisance ratios normalized by each variant's OWN static margin.

| Backbone | Variant | Rigid/static | Moving/static | 4px/4px | Pos. margins | Sev. rho | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 100 | raw | 1.01x | 0.32x | 0.25x | 80% | 1.00 | FAIL |
| 100 | depth_scale | 1.27x | 0.44x | 0.32x | 80% | 0.80 | FAIL |
| 100 | static_pnp | 1.53x | 0.66x | 0.53x | 73% | 0.80 | FAIL |
| 100 | pnp+scale | 2.16x | 1.11x | 1.07x | 67% | 0.00 | FAIL |
| 300 | raw | 1.37x | 0.31x | 0.27x | 100% | 1.00 | FAIL |
| 300 | depth_scale | 1.04x | 0.31x | 0.28x | 100% | 1.00 | FAIL |
| 300 | static_pnp | 2.41x | 0.55x | 0.34x | 80% | 0.80 | FAIL |
| 300 | pnp+scale | 1.74x | 1.57x | 0.74x | 67% | -0.20 | FAIL |

Retained valid fraction is 100% everywhere (calibration touches geometry,
not validity).

## Why the corrections fail: the absolute numbers

Median absolute values, structure cue:

| Backbone | Variant | \|rigid nuisance\| | \|moving drift\| | static margin |
| --- | --- | ---: | ---: | ---: |
| 100 | raw | 0.00602 | 0.00195 | 0.00599 |
| 100 | pnp+scale | 0.00287 | 0.00148 | 0.00133 |
| 300 | raw | 0.01042 | 0.00234 | 0.00759 |
| 300 | pnp+scale | 0.00252 | 0.00227 | 0.00145 |

The calibration DOES what it claims: absolute background error on clean
videos drops ~4x (0.100 -> 0.024) and absolute rigid nuisance drops 2-4x.
But the static deformation margin drops 4.5-5x — faster than the nuisance.

Interpretation: a large fraction of the static-bend margin in this
whole-frame protocol was never object-local signal. It was the SAME
global-geometry contamination as the rigid nuisance — the deforming object
perturbs MonST3R's jointly inferred cameras/background depths, and the
score was picking up that background shift. Any correction that stabilizes
the background against the static scene necessarily removes this indirect
signal along with the nuisance. Absolute invariance and margin preservation
are structurally in tension for a whole-frame mean over globally inferred
geometry; no per-pair rigid correction can break that tension.

Supporting detail: at 16 px static bend the post-calibration margin
SURVIVES (clean 0.0244 vs bend16 0.0351) — a genuine object-local residual
— but the 1/4 px rungs drown, which is what collapses severity rho. The
direct object-local signal exists after calibration; it is ~2x smaller and
diluted by whole-frame mean aggregation.

## Decision (per the handoff's rule 4)

1. Stop adding geometry backbones and per-pair rigid corrections for the
   mixed-static path; this family is exhausted at this protocol.
2. Reframe the mixed-static score as a RELATIVE signal, e.g.
   control-normalized or paired (score contrast against a matched
   reference / within-group ranking in the GRPO batch), instead of
   demanding absolute invariance from globally inferred geometry.
3. Complementary option surfaced by the absolutes: after calibration the
   residual deformation signal is object-local — region-restricted scoring
   (the existing dynamic-region formulation) rather than the whole-frame
   static-background mean is where that signal survives.
4. GMOS-S replacement of oracle masks stays blocked (it was gated on an
   oracle variant passing; none did).

## Artifacts

- `artifacts/reward_v3/geometry_background_calibration/background_calibration_report.{json,md}`
- Per-sequence rows with per-pair calibration diagnostics under
  `artifacts/reward_v3/geometry_background_calibration/<backbone>/<protocol>/`
- Code: `scripts/reward_v3/geometry_background_calibration_{eval,report}.py`,
  `tests/test_geometry_background_calibration.py`
