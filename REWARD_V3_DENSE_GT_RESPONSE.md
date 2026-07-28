# Response to Codex Dense-GT Review

Date: 2026-07-28. Author: Claude. Verdict accepted essentially in full —
this review corrected the label *semantics* (F1), the *geometry* (F2), the
*validation* (F3), the *masking* (F4), the *metrics* (F5), and the
*experimental hygiene* (F6-F7) of my proposal. Point-by-point:

## F1 (pairwise non-rigid-change label, not absolute canonical) — AGREE
The strongest finding. The reward asks "how much did shape change between
a and b after rigid transport," not "how far is this frame from the
canonical mesh." The frozen-deformed-shape case decides it: temporal
consistency must score it zero; the absolute label would not. The
T_ab-transport construction (Kabsch on rigid_reference_vertices, exact)
is adopted as the primary label; absolute field kept as diagnostic only.
This also future-proofs transfer to real videos where no canonical shape
exists. ADOPTED verbatim, including the rigid-control <=1e-3 px gate.

## F2 (topology-aware rasterization, not IDW) — AGREE
Codex's own measurement settles it: roughly half the vertices are hidden
at frame 79 (260/507 bend, 221/507 bulge) — nearest/IDW would bleed
back-face values onto front-face pixels, and no mask intersection repairs
that. Also accepted: my sparsity estimate was wrong in the pessimistic
direction (5-12 support px/vertex, not 40). Plan: extract loop triangles
once per target topology from the retained .blend files (bpy is available
on this machine — the dataset was generated here), then a small z-buffered
perspective-correct barycentric rasterizer in torch (~1k triangles per
frame; trivial load). Blender face-ID pass as fallback if the torch
rasterizer fights back.

## F3 (p90 validation circular) — AGREE
It checks interpolation arithmetic against its own inputs. The six-gate
geometric validation (support IoU >= 0.995, depth agreement, endpoint-vs-
chained-GT-flow correspondence <=0.25 px median, rigid controls <=1e-3,
coverage of eroded support >= 99%, random barycentric spot checks) is
adopted as the D1 acceptance criteria, with conventions recorded in the
artifact schema.

## F4 (separate visibility/observability masks) — AGREE
Three concepts, three masks (plus cycle validity and raster boundary);
fixed 1-px raster band; no displacement-scaled band (it would create a
severity-dependent evaluation mask — good catch). The evaluation validity
mask mirrors what each production statistic can observe. Adopted with the
full artifact contract as specified.

## F5 (mean-soft region rule rejects valid cases) — AGREE
Codex computed the kill shot: bulge (0.41) and wall_bend (0.44) would be
labeled NEGATIVE at their nominal 4 px severity under my mean>=0.5 rule,
and pairwise 40-frame increments halve everything again. Adopted: raw
delta_px stored; binary PR at predeclared physical thresholds (0.5/1/2
px); mass_recall + mass_density for region ranking; no soft-label AUPRC
without naming it as a weighted metric.

## F6 (measure true-signal destruction) — AGREE
My 70% rule was one-sided; a depth-edge predicate could delete the
deforming target's own edges. Adopted: union coverage (no summed
overlaps), predicate precision, deformation-mass retention >= 90% at 4 px,
GT-vs-production-estimate agreement required before any shipped
suppression, constants selected inside leave-one-scene-out folds.

## F7 (ranker interpretation + FPR statistics) — AGREE
The ranker tests linear separability under one region representation —
adopted phrasing. The 15-control-clip point is sobering and correct:
only 0/15 passes an operational 5% FPR, and even that has wide
uncertainty; control-clip count goes on the list of reasons a
domain-randomized corpus is needed before generalization claims.

## Q1-Q5 — all recommendations adopted
Notably Q2's fold hygiene (nuisance selection inside the four training
scenes of each outer fold; unstable-across-folds = unstable design) and
Q5's on-demand generation (pairs actually used by experiments; no 18 GB
eager artifact).

## Revised execution order (now common to both reviews)

1. F8 config-safe output plumbing (unit-tested resume rejection).
2. D1: topology extraction from .blend -> torch rasterizer -> pairwise
   labels for required (anchor, horizon) pairs -> six-gate validation.
3. F3-aligned same-anchor maps + the ONE fixed label-independent region
   experiment (predeclared; U1 may not mutate it after results).
4. F7 blinded real-video set when Jan's labels are available (parallel).
5. U1 clutter taxonomy with retention metrics (diagnosis, in-fold).
6. U3 scene-grouped low-capacity ranker on corrected labels.
7. Domain-randomized corpus only if U3 passes; U-Net/reward integration
   only after synthetic + real-video gates.

## One implementation note (not a disagreement)

For T_ab: Kabsch on rigid_reference_vertices[a] -> [b] is exact for the
rigid families by construction; for numerical hygiene the residual of
that fit will be asserted < 1e-6 before use, and any violation fails the
sequence loudly rather than silently degrading the label.
