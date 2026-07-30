# Articulation dataset v0: construction + first use

Date: 2026-07-30. Per REWARD_V3_ARTICULATION_DATASET_HANDOFF.md.

## Dataset (built, verified)

- 384 sequences (8 seeds x 3 profiles x [control + 3 families x 5
  severities]), 832x480/80f/128spp+denoiser, scene-v2 room, fixed
  camera, fronto-parallel three-link arm, corruption on the distal link.
- Analyzer: ALL 10 CHECKS PASS on all 384 (frame-0 pair identity,
  constant identical cameras, constant root, identical joint
  trajectories, control residuals <= 7e-6 px, achieved severity within
  5e-6 px, monotone in time and across levels, visibility, finiteness,
  split integrity). Splits: seeds 3000-3004 dev / 3005 val / 3006-3007
  locked.
- Pilot contact sheet + per-sequence videos under
  artifacts/reward_v3/articulation_pilot/.

## First use: current terms, UNTUNED, dev split (oracle arm support)

RAFT strain p90 (k=40):
- THE NUISANCE IS CONFIRMED AND LARGE: control strain scales with valid
  articulation amplitude (median 0.27 / 0.38 / 0.45 for small / medium /
  large). Large-minus-small on CONTROLS = 6.1x the bend@4px corruption
  margin. Correct joint motion is penalized more than real corruption.
- Detection at/near chance: link_length 5-11/15 (only 16 px reaches
  11/15); joint_anchor 4-9/15; link_bend 4-7/15 with MEDIAN NEGATIVE
  margins at high severity and severity rho -0.66 (bent links can
  REDUCE apparent strain).

Windowed Procrustes p90 (DA3 lift, step 8 / win 5):
- 75/240 sequences yield NO valid windows (thin links vs the coarse
  window grid; small-profile controls: 0/5 valid). Where defined,
  detection is chance (4-8/10). Windows straddle joints, so valid
  rotation reads as deformation; DA3 depth on thin structures is
  edge-dominated.

## Conclusion

The articulation nuisance is established: the current deformation terms
cannot allow correct articulated motion while catching part/joint
corruption — they penalize the former (6.1x) and miss the latter
(chance, negative rho). This is the quantitative motivation for a
piecewise-rigid score (per-part rigid fit + joint-anchor consistency,
part-aware windows) — deliberately out of scope for this handoff.

Scripts: tools/blenderproc/dataset/{render,generate,analyze}_articulation_*.py,
scripts/reward_v3/articulation_first_use.py. Rows:
artifacts/reward_v3/articulation_dataset_v0/firstuse_shard*.jsonl.
