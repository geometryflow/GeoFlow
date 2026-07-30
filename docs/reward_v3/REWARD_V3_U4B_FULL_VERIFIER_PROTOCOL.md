# U4-B Frozen Protocol: Full Conditional Verifier

Date frozen: 2026-07-29, before extracting or inspecting the additional
verifier channels.

U4-A established that U3 proposals followed by only RAFT strain and RAFT
Procrustes do not produce a reliable scalar. That proxy omitted two channels
used by the earlier conditional-detectability result. U4-B tests the complete
production-estimator verifier rather than modifying U4-A.

## Proposals

Reuse the unchanged frozen U3 outer-fold models and their top-five windows.
Classifier logits only select windows.

## Physical Channels

For each proposed window at anchor 39 and horizon 40:

1. direct WAFT strain p90;
2. direct RAFT strain p90, reused from U3;
3. RAFT-plus-DA3 local 3D Procrustes residual p90, reused from U3;
4. RoMa-plus-DA3 local 3D Procrustes residual p90.

WAFT and RoMa use the same direct endpoint pair as the earlier formulation
study. RoMa Procrustes uses DA3 depth, intrinsics, poses, depth-edge rejection,
trimmed local Kabsch, and the existing batched implementation. No GT or
family identity enters feature extraction or scoring.

## Composition

For each outer fold, normalize every channel independently per window scale
using median/MAD over all windows in the 12 training controls:

```text
z_c = (x_c - median_control[c, scale])
      / (1.4826 * MAD_control[c, scale] + 1e-6)
```

Use one fixed family-agnostic OR:

```text
V_region = max(z_WAFT-strain,
               z_RAFT-strain,
               z_RAFT-Procrustes,
               z_RoMa-Procrustes)

V_clip = max(V_region over the five U3 proposals)
```

Missing channels are ignored. The fold threshold and evaluation gates are
identical to `REWARD_V3_U4_COMPOSITION_PROTOCOL.md`.

The feature pass records synchronized incremental latency. The combined U3
plus supplemental verifier p95 must remain at most 0.9 seconds to pass the
shipping latency gate. Signal and latency outcomes are reported separately.

## Stop Rule

Do not choose channels per family and do not remove a channel after inspecting
results. A U4-B failure closes this fixed-window proposal plus established
four-channel verifier composition. It does not invalidate the U3 localizer.
