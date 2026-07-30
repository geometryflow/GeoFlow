# Reward v3: MEt3R decision

Date: 2026-07-29

## Decision

Use stock MEt3R as the mandatory static-scene comparison baseline. Do not
replace the training reward with it and do not add it to the default reward
mixture.

This distinction matters because the synthetic benchmark compares each
deformation with a matched control that has the same camera trajectory. That
comparison cancels MEt3R's motion bias. GRPO receives standalone video scores,
so it can improve MEt3R simply by reducing motion.

## Evidence

At the existing operating point (nine MEt3R pairs, eight rendered frames
apart), development performance on the matched static subset is:

| Input | Matched accuracy | Accuracy at 4 px | Severity rho |
| --- | ---: | ---: | ---: |
| Original PNG | 75.0% | 95.0% | 0.50 |
| JPEG quality 90 | 65.0% | 75.0% | -0.50 |
| 0.75x resize and restore | 30.0% | 50.0% | -1.00 |

The median absolute deformation margin on original inputs is `0.000167`.
Median score drift is `0.004091` after JPEG and `0.001062` after resampling:
roughly 25x and 6x the deformation margin. Paired preference agreement with
the original input is 76.7% and 45.0%, respectively.

A second predeclared candidate used the same three 20-frame windows as the
static geometric protocol and median aggregation:

| Input | Matched accuracy | Accuracy at 4 px | Severity rho |
| --- | ---: | ---: | ---: |
| Original PNG | 61.7% | 55.0% | 1.00 |
| JPEG quality 90 | 65.0% | 70.0% | 1.00 |
| 0.75x resize and restore | 71.7% | 80.0% | 1.00 |

It improves severity ordering but loses the original candidate's
matched-control discrimination. Both candidates fail the frozen robustness
gate. Validation was therefore not opened.

The existing real/generated-video evaluation in `HANDOFF.md` independently
shows why direct integration is unsafe:

- MEt3R score versus motion: Spearman `rho=-0.90`.
- Motion-matched human pairs: 67.2% for MEt3R versus 72.4% for current
  `mean_R`.
- Confirmed anti-motion pairs: 11/28 (39%) for MEt3R versus 16/28 (57%) for
  the current score.
- An Epipolar-trained checkpoint already demonstrated the expected exploit:
  motion collapse.

## Integration Boundary

The existing `met3r` factory in `geoflow/rewards.py` remains unchanged and
available for explicit offline evaluation. The frozen static harness is:

```bash
# Development only
python scripts/reward_v3/met3r_static_eval.py --split development
python scripts/reward_v3/met3r_static_report.py --split development

# Alternative fixed 20-frame diagnostic
python scripts/reward_v3/met3r_static_windows_eval.py --split development
python scripts/reward_v3/met3r_static_report.py \
  --candidate met3r_static_windows20 --split development
```

Every future static candidate must report MEt3R beside the current reward.
MEt3R may become a training term only after a fixed, label-free
motion-neutralization method passes real-video motion sweeps, corruption
probes, matched synthetic deformation, and confirmed human anti-motion pairs.
No such method is selected here.

### Masked score-map follow-up

The fixed GMOS-S routing hypothesis was tested after this decision. MEt3R's
spatial score map was averaged only over its overlap outside the union of
source and target motion masks.

GMOS-S matched rendered support closely, but masking reduced the median
absolute rigid penalty by only 8.5%, from `0.0009619` to `0.0008804`. The
remaining rigid penalty was about six times the 4 px moving-background drift.
JPEG and resize/restore preference agreement was only 76% and 52%.

The failure is upstream of aggregation: moving objects alter MASt3R's global
pointmap and feature inference outside their output mask. The full result is
recorded in `REWARD_V3_MASKED_MET3R_RESULTS.md`.

A pre-inference follow-up replaced the endpoint-mask union with the same
neutral fill in both images before MASt3R. The rendered-support ceiling made
the rigid penalty `3.1x` worse and reversed the 4 px preference, so the full
sweep was stopped. See `REWARD_V3_PREMASKED_MET3R_RESULTS.md`.

## Next Priority

Keep the current motion-neutral reward as the training default and stock MEt3R
as an offline baseline. The generic correspondence-backend sweep and masked
MEt3R follow-up are closed. Keep the passing GMOS-S plus direct-RAFT-strain
dynamic branch; leave the static auxiliary disabled until the static design,
not merely its backend or output mask, changes.
