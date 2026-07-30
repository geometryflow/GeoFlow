# Reward v3 Results: GT-Formulation Study + Degradation Ladder

Date: 2026-07-28. Dev split only; locked holdout untouched. All scripts under
`scripts/reward_v3/`, results under `artifacts/reward_v3/`.

## 1. Executive summary

1. The current reward is fully blind to the benchmark (scalar gaps ±0.005 at
   all severities/strides; blind even under all-GT inputs). Bottleneck is the
   FORMULATION: adjacent pairs see severity/80 ≈ 0.2 px increments; full flow
   explains deformation away in the appearance term; depth is insensitive to
   lateral deformation. (report.md, oracle ablations.)
2. On GT inputs, long-horizon formulations solve the benchmark:
   - local 3D Procrustes residual @40 frames (robust: nearest-depth lifting,
     discontinuity rejection, trimmed Kabsch, median residual) separates
     bend/bulge/uniform_scale/wall_bend at 1 px (min>max across scenes;
     control baseline 2 mm vs 3.2-4.9 mm at 1 px).
   - accumulated rigid residual @40: 8-15x separation, linear in severity,
     but rides on rigid object motion (not motion-neutral raw).
   - isometry via short+medium chords FAILS on GT (bending is locally
     isometric) — the originally planned Phase-4 statistic is disqualified.
3. Degradation ladder: CHAINED WAFT flow destroys all sub-16 px signal
   (error accumulation); DA3 geometry costs comparatively little.
   Long-range correspondence quality is the production gap.
4. DIRECT long-baseline WAFT (one shot t -> t+40) rescues a large subclass:
   `strain_direct@40` (gradient non-rigidity of the direct flow field;
   needs NO depth/pose) separates bend and uniform_scale at 1 px with
   production estimators. moving_bend and wall_bend are not yet separated.

## 2. Candidate status

| Candidate | GT inputs | Production (today) | Notes |
|---|---|---|---|
| procrustes@40 (robust) | 1 px all static+wall | fails (chained flow) | needs tracker-grade long-range correspondence |
| acc_residual@40 | 1 px static (8-15x) | 16 px only | not motion-neutral raw |
| strain@8 chained | 4 px all families | fails | chained-noise floor |
| strain_direct@40 | n/a | **1 px bend/scale** | flow-only; misses moving+wall |
| isometry (chords) | FAILS (bend) | — | disqualified (F3 confirmed) |
| normal_change | weak | — | disqualified |

## 3. What remains open

- moving_bend: needs motion-aware windows (Procrustes with segmentation) or
  a tracker; perspective strain of legitimate motion sets the noise floor.
- wall_bend: large-scale smooth deformation has low strain gradients; direct
  strain misses it; GT Procrustes catches it -> tracker-dependent.
- The D4RT substrate gate is now precisely specified: its tracks must beat
  direct-WAFT@40 on the same benchmark cells (esp. moving_bend, wall_bend)
  to justify inclusion; the benchmark is the ruler.
- Option-2 (estimator-prior anomaly) channel: quantified implicitly as
  estimated-minus-GT response; not yet analyzed as a standalone term.
- Any new term still needs: aggregation design (target occupies 0.6-1.4% of
  image), validation/family holdout, and the real-video probes + human-label
  checks per HANDOFF.md before touching the training reward.

## 4. Reproduction

- Step 2 baseline: scripts/reward_v3/score_blenderproc.py (8 shards, ~9 min)
- Oracles: scripts/reward_v3/oracle_ablation.py (~2 min)
- GT formulations: scripts/reward_v3/gt_formulation_study.py (~3 min)
- Ladder + direct rung: scripts/reward_v3/degradation_ladder.py (~10 min)
Conventions (verified exact): camera_poses = cam2world, OpenGL axes;
forward_flow standard; depth invalid where > 1e6.

## 5. Flow-model bakeoff (2026-07-28, addendum)

Long-baseline EPE vs exact GT correspondence (controls, median px):

| model | k=8 | k=20 | k=40 | sec/pair@40 |
|---|---:|---:|---:|---:|
| WAFT (incumbent) | 1.57 | 10.44 | 18.01 | 0.09 |
| RAFT-Large (tv)  | 0.79 |  1.50 |  2.22 | 0.03 |
| RoMa (v1, pip)   | 1.84 |  3.72 |  5.70 | 0.30 |

WAFT — the two-frame benchmark leader — collapses at 40-frame baselines
(18 px median); RAFT-Large is 8x more accurate there and 3x faster. The
adjacent-pair RAFT-vs-WAFT ablation (HANDOFF: WAFT won on motion slope)
and this long-baseline result are DIFFERENT regimes with different
winners: keep WAFT for v2 adjacent terms, use RAFT/RoMa for long-horizon
v3 terms.

strain_direct@40 separation is however governed by error STRUCTURE, not
EPE: WAFT's large errors are smooth (strain filters them; bend/bulge/
scale still separate at 1 px), RAFT's low-EPE flow loses bend (its
smoothness prior absorbs smooth curvature displacement) but is the first
to separate moving_bend at 4 px; RoMa separates bend/bulge/scale AND
moving_bend at 4 px. wall_bend fails for all models under strain.

Next: (a) re-test acc_residual/procrustes with DIRECT RAFT flow (its
2.2 px @40 makes the geometry-referenced statistics viable again),
(b) AllTracker (github.com/aharley/alltracker — needs clone; dense
point tracking SOTA, the most promising untested substrate),
(c) wall_bend needs a non-strain statistic regardless.

## 6. Direct-flow formulations with production estimators (final coverage matrix)

With DIRECT long-baseline flow (no chaining) + DA3 geometry, every
deformation family is separated at <= 4 px by at least one
production-estimator combination:

| family | best combo (dev, min>max across scenes) |
|---|---|
| bend | strain/WAFT @1px; procrustes/RAFT @1px |
| bulge | strain/WAFT @1px |
| uniform_scale | all combos @1px |
| moving_bend | strain/RAFT or strain/RoMa @4px |
| wall_bend | procrustes/RoMa @4px (only working combo) |

Latency per additional long pair (H100): RAFT flow 0.038 s, RoMa 0.33 s,
strain ~0, Procrustes 2.1 s AS IMPLEMENTED (python window loop) but
trivially batchable (unfold + batched 3x3 SVD -> est. <0.2 s). A v3 term
with 3-5 RAFT long pairs + strain + batched Procrustes adds ~0.3-0.5 s to
the current ~2.4 s/video reward; RoMa (needed only for wall coverage)
would add ~0.7 s more if included. DA3 is already computed once per video
by the v2 reward (shared).

AllTracker remains untested (clone pending) — now OPTIONAL for coverage;
its case would be unifying the per-family combos and possibly 1 px
everywhere, judged against the same cells at its own latency.

Next (per execution plan): aggregation design for the covered term(s)
(target = 0.6-1.4% of image), then frozen-config validation ->
family_holdout (twist) -> locked_holdout, then real-video probes +
human-label checks before any training-reward change.

## 7. AllTracker + baseline rewards on the benchmark (final substrate verdict)

AllTracker (dense tracking SOTA): EPE@40 = 8.97 px (RAFT 2.22, WAFT 18.0)
at 0.98 s/window — 26x slower than RAFT. Strain separation: solid on
object families (bend/moving @4px, bulge/scale @1px) but fails wall, and
adds NO cell beyond the RAFT+RoMa combination at far higher cost.
DECISION: not adopted; the tracker-substrate question (old Phase-4 gate,
incl. D4RT) is closed — best-in-class dense tracking does not beat direct
two-frame flow for this term.

Baseline rewards on the benchmark (video-level, deformation minus matched
control): epipolar is noise (gaps -0.38..+1.34 with random sign; scores
deforming-moving ABOVE rigid-moving) and MEt3R is flat zero (|gap| <=
0.0003 at every severity incl. 16 px). Both are fully blind to
deformation — consistent with the human-eval finding that they are
largely motion meters.

## 8. Final v3 substrate + latency summary

| ingredient | role | cost/video (3-5 long pairs) |
|---|---|---|
| RAFT-Large direct @40 | moving_bend + procrustes substrate | ~0.15 s |
| WAFT direct @40 | bend/bulge/scale strain (smooth-error property) | ~0.3 s (already loaded) |
| RoMa direct @40 | wall_bend via procrustes (OPTIONAL) | ~0.7 s |
| batched Procrustes + strain | statistics | ~0.2 s (after batching) |

Coverage: all families <= 4 px, three at 1 px; total overhead ~0.5 s
(without RoMa) on the current 2.4 s/video reward.

## 9. Video-level aggregation: NEGATIVE RESULT (recorded per plan discipline)

Under production conditions (no GT masks, full-frame blended-tail
aggregation over the plan's q/alpha grid), NO configuration separates any
family at 4 px; only uniform_scale survives at 16 px. Tested: raw strain
(WAFT, RAFT), Procrustes, cross-model consensus (min of WAFT/RAFT strain),
and horizon-growth (strain@40 - strain@8) fingerprints. The masked-map
separations (sections 5-6) do NOT transfer to maskless video-level
statistics: frame-wide strain/residual tails are dominated by scene
structure (depth edges, occlusion boundaries) that exceeds the target's
signal, and the 0.6-1.4% target support cannot win a global tail against
them. Grid NOT expanded further (execution-plan rule).

Status of the aggregation problem: OPEN. The precise characterization:
the signal exists in the maps (masked stats), production estimators are
sufficient (sections 5-6), but LOCALIZATION without masks is unsolved.

Next design candidate (not yet implemented): region-proposal routing —
propose candidate regions from coherent flow-vs-rigid residual blobs (the
existing dyn-mask machinery), then verify rigidity per region with
strain/Procrustes and score per-region rather than per-frame. This is the
object-centric routing from the Codex review (F6), now motivated by
measurement. Caveat for realism: the benchmark's 0.6-1.4% target support
is a localization stress case; real warping artifacts often affect much
larger regions (e.g., the simmering-kitchen appliances), so the
aggregation gap may be smaller on real videos — the real-video probes
should be run with the consensus-strain maps before concluding.

## 10. Propose-verify (maskless region routing): also NEGATIVE — and the conclusion

Two variants tested on dev (residual-blob proposal at k=40 + region
verification by consensus strain; then interior-only verification with
boundary erosion): proposals fire on 100% of sequences INCLUDING all
controls (DA3 rigid-prediction error at k=40 produces blobs everywhere),
and the top-region selector ranks error clutter above the true target —
video scores are non-monotonic in severity. Root cause: region SELECTION
requires the same discrimination we are trying to compute; with production
DA3 clutter, hand-crafted selectors do not localize <=1.4%-area targets.

CONCLUSION OF THE HAND-CRAFTED MASKLESS FAMILY (three designs: blended
tails, consensus/growth fingerprints, propose-verify x2): none passes the
4 px gate on this benchmark. Per the execution plan, this is recorded as
a valid negative outcome; the sweep is not expanded further.

What the totality of evidence now indicates as the next step: a LEARNED
localization head — small segmentation model on top of the physics maps
(consensus strain, rigid residual, Procrustes residual — the masked
analyses prove these features carry the signal at 1-4 px), trained on this
benchmark's dense deformation masks (dev split), with the F8 shortcut
controls, validated on family_holdout (twist) and locked_holdout. The
hand-crafted phase got the FEATURES right; what is missing is the spatial
decision boundary, which is exactly what supervision is for. Alternative
cheaper check first: real-video probes with the consensus-strain maps —
real artifacts are larger than 1.4% of frame, so the maskless gap may not
bind in practice.

## 11. Corrections after Codex localization review (2026-07-28)

- F3: the horizon-growth negative (section 9, consensus/growth fingerprint)
  is WITHDRAWN — the 40-frame and 8-frame maps were anchored at different
  source frames and subtracted without registration. An aligned
  same-anchor multi-horizon test is queued; until then temporal
  persistence is UNTESTED, not negative.
- F4: batched Procrustes had a NaN-propagation bug (partially valid
  windows lost their trimming threshold; 75% validity -> zero finite
  windows) plus window-center misregistration. FIXED (validity-aware
  masked quantile + procrustes_centers; regression tests added). Targeted
  rerun: the corrected maskless Procrustes tails still separate 0/5
  families at 4 and 16 px — that negative stands on valid evidence.
- F1/F5 rewording: masked results establish CONDITIONAL DETECTABILITY at
  known support under per-family oracle channel selection. Joint maskless
  identifiability with ONE fixed configuration is unproven; "localization"
  is the leading hypothesis for the gap, not the established cause.
  Coverage claims must henceforth cite matrix 2 (single fixed config)
  only; matrix 1 (per-family oracle) is an upper bound.
- F2: the benchmark deformation_masks are object-support labels, not
  dense deformation fields; no learned model may be trained against them
  under a dense-label description.
- F6: all previously reported GPU component timings are unsynchronized
  dispatch times; discard until the integrated CUDA-event measurement
  runs.

## 12. D1 dense pairwise GT: derived and validated (2026-07-28)

Per the Codex dense-GT review: topology extracted from retained .blend
files (object 507v/968tri, wall 425v/768tri; frame-0 vertex agreement
EXACTLY 0 vs geometry_gt), z-buffered perspective-correct barycentric
rasterizer (torch), pairwise label = ||project_b(X_actual) -
project_b(T_ab X_a)|| with exact Kabsch transport. All 140 dev
late-window pairs (a=N-41, b=N-1) derived under the F8 config-safe
writer (schema v2). Six-gate validation, worst case over all sequences:
rigid controls max delta 5.6e-6 px; support IoU 0.9996; eroded coverage
1.000; endpoint vs chained GT flow median 0.004 px / p95 0.108 px
(interior; the boundary band disagreement was shown to be CHAINED-FLOW
REFERENCE error at silhouettes, p95 ~20 px there, excluded per the F4
observability principle with a documented 3-px erosion); depth exact.
Pairwise p90 scales linearly at ~0.6x nominal severity across all five
levels, as the late-40-of-80-frame window predicts. F8 plumbing
(config-hash writer, resume rejection, dedup) landed with unit tests.

## 13. PREDECLARED: label-independent region experiment (Q1, the last hand-crafted shot)

Design frozen 2026-07-28 BEFORE any feature computation. Per the Codex
localization review (Q1 adopted): run exactly one fixed design against the
F1 gates; no threshold sweep; if it misses, hand-crafted localization
closes. U1 may diagnose the outcome but may not mutate this design.

### Inputs (strictly GT-free)
RAFT-Large (torchvision C_T_SKHT_K_V2, full res 832x480) forward and
backward flow for pairs (a, a+k), anchors a in {0, 20, 39}, horizons
k in {8, 20, 40}. DA3-Large depth/intrinsics/extrinsics (upper_bound_resize
504, as v3_eval). No GT masks, geometry, or flow anywhere in feature
computation (labels join only in the analysis script).

### Regions (label-independent, threshold-free)
Overlapping square windows, scales {64, 128, 256} px, stride = scale/2,
plus a flush-to-border final row/column per axis: 350 + 84 + 18 = 452
windows per anchor, proposed identically for every sequence. No
anomaly-derived proposals.

### Channels per (region, anchor, horizon)
Validity: fwd-bwd cycle error < 1.5 px (bilinear warp) AND endpoint inside
image with 4 px margin. Bidirectional agreement is VALIDITY ONLY, never a
score.
1. sampson: valid pixels on a stride-4 grid, checkerboard split by
   parity of (floor(x/8)+floor(y/8)); fit F on the fit half
   (cv2.findFundamentalMat FM_RANSAC, reproj 1.0, conf 0.999, cap 600 pts
   by seeded subsample); score = MEDIAN Sampson distance on the HELD-OUT
   half. NaN if either half < 30 points or fit fails.
2. strain_p90: p90 of v3_term.strain_map(RAFT flow, smooth=5) over valid
   region pixels; NaN if < 200 valid px.
3. proc_p90: full-frame batched_procrustes (step=8, win=5, stride=2; RAFT
   correspondence + DA3 lift, as v3_eval); per region the p90 of finite
   window residuals whose centers fall inside; NaN if < 4 windows.
Diagnostics recorded but EXCLUDED from the score: per-channel horizon
slope (least squares over k in {8,20,40}) — this also discharges the
queued F3 aligned same-anchor multi-horizon experiment.

### Normalization and score (fixed; controls only)
Per (channel, horizon, scale): median and MAD over ALL regions of the 15
dev control sequences (clean, rigid_translate, wall_clean; all anchors
pooled). z = (x - med) / (1.4826*MAD + 1e-6). Region score = mean of
finite z over the 9 (channel, horizon) entries at its anchor; region
invalid if < 5 finite entries. Sequence score = max over valid regions.
No per-family or per-severity constants anywhere.

### Labels (evaluation only; D1 dense GT)
Region at anchor a labeled by D1 pair (a, a+40) (pairwise non-rigid change
after rigid transport): POSITIVE at threshold tau if >= 100 px inside the
window have delta_magnitude >= tau. Primary tau = 1.0 px; 0.5 and 2.0
reported. Anchors 0 and 20 derived with the identical gated pipeline
(schema v2) before use; sequences failing D1 gates are excluded and
reported.

### Gates (F1; predeclared)
Per deformation family (bend, bulge, uniform_scale, moving_bend,
wall_bend), pooling all anchors, scales, severities, and dev scenes, with
matched-control regions as negatives:
1. AUPRC at tau=1 px >= 5x prevalence.
2. Top-5 target rank: per sequence, hit = any of the top-5 scored regions
   is label-positive; a scene passes with >= 3/5 severities hit; the
   family passes with >= 4/5 dev scenes.
3. Control FPR: dev control sequences with max-region score z >= 3.0;
   gate 0/15 (<= 5%).
A family passes hand-crafted localization iff gates 1-2 pass and gate 3
holds globally. The route ships only if all five families pass; families
that fail are closed for hand-crafted localization per the review's
closure rule. Per-severity breakdowns are reported as diagnostics only.

## 14. Q1 region experiment RESULT: FAIL 0/5 — hand-crafted localization CLOSED

Run 2026-07-28 exactly as predeclared in section 13 (no mutations; one
run). All D1 label sets (anchors 0/20/39) passed all six gates before
use; no sequences excluded. Feature finiteness 87%.

Gate outcomes:
- Control FPR: 15/15 control sequences have max region z >= 3.0 (gate
  requires 0/15). Control per-sequence max z ranges 25-75.
- AUPRC at tau=1px: bend 0.039 (prev 0.028), bulge 0.046 (0.029),
  moving_bend 0.076 (0.031), uniform_scale 0.083 (0.033), wall_bend
  0.038 (0.033) — 1.2-2.5x prevalence everywhere; gate requires 5x.
- Top-5 target rank: best scene 2/5 severities; no family close to the
  4/5-scenes gate.

Diagnosis (U1-style, sanctioned; design not re-run):
- The channels are catastrophically heavy-tailed ON RIGID CONTENT: on
  control sequences 10-21% of regions sit at z >= 3 per channel
  (sampson s64: 21% of regions >= 3 sigma, p99 = 48 sigma). Robust
  control-learned normalization cannot calibrate these channels into a
  fixed detector; the bulk MAD is tiny and the nuisance tail (texture-
  poor windows, motion/depth boundaries, small-support F fits) is huge.
- The worst control regions are overwhelmingly scale-64 windows, at
  image borders/edges, including on `clean` (static) sequences.
- Per-channel signal EXISTS but is weak: sampson alone 1.7x prevalence,
  strain 1.7x, procrustes 1.4x. The fixed unweighted combination does
  not amplify it (1.2-2.5x).
- No positives exist at severity 1 under tau=1px (pairwise increment
  ~0.6px), as the label arithmetic predicts.

VERDICT (per the predeclared closure rule): the hand-crafted family is
CLOSED for all five families. The result pattern — weak-but-real signal
in every channel, drowned by nuisance tails that a fixed rule cannot
suppress — is precisely the regime the Codex Q2 recommendation
anticipated: a low-capacity learned ranker consuming signal AND nuisance
channels (depth gradients, cycle error, confidence, border distance),
leave-one-scene-out. That (U3) is the next step; its features can reuse
this run's artifacts plus the Q2 nuisance channels.

Horizon-slope diagnostics and the full per-family report are in
artifacts/reward_v3/region_experiment/gate_report.json.
