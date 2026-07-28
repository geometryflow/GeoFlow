# Proposal: Using the Recoverable Dense Deformation GT — for Codex Review

Date: 2026-07-28. Author: Claude (with Jan). Status: PROPOSAL, nothing
executed beyond the feasibility check in §1.
Context docs: `REWARD_V3_LOCALIZATION_RESPONSE.md` (adopted priorities),
`REWARD_V3_LOCALIZATION_CODEX_REVIEW.md` (F1/F2 referenced throughout),
`REWARD_V3_RESULTS.md` §11 (corrected claims).

## 0. The observation this proposal rests on

Review finding F2 correctly established that `deformation_masks` are
binary object-support labels. However, the dataset ALSO ships per-vertex
dense deformation ground truth in `geometry_gt.npz`:

    world_vertices              (80, 507, 3)
    rigid_reference_vertices    (80, 507, 3)
    projected_displacement_px   (80, 507)     <- exact non-rigid magnitude
    edge_log_strain             (80, 1005)
    face_normal_change_deg      (80, 500)

Feasibility verified (scene-001000__bend-16p00px, frame 79): all 507
vertices project inside the frame with the calibrated camera; per-vertex
projected displacement p90 = 16.0 px, matching the advertised severity.

CLAIM: an approximate dense deformation field is derivable TODAY by
projecting the vertices per frame and interpolating displacement
magnitudes within the object support — no re-render. This addresses F2's
"render a real dense deformation field" decision item at ~zero cost,
with two acknowledged approximations for Codex to assess (§5 Q1).

## 1. Proposed derivation (D1: dense field)

Per frame: project `world_vertices` with the verified camera convention;
splat `projected_displacement_px` at the projected positions; interpolate
inside `deformation_masks` support (e.g., nearest-vertex or inverse-
distance within the mask; the deformation families are low-frequency, so
507 vertices should suffice); soft target
`clamp(displacement_px / 4, 0, 1)` per F2's suggestion; pixels within
2 px of the mask boundary marked UNCERTAIN (disocclusion/silhouette);
pixels outside support = 0 with certainty.
Deliverable: `dense_deformation/` derived artifact + a validation
notebook comparing splatted p90 against `achieved_projected_p90_px`
(acceptance: agreement within 10% for every dev sequence).

## 2. Proposed use 1 (U1): clutter forensics — measure WHY selectors lose

The maskless failures are attributed to "clutter," unmeasured. Protocol
(dev split only):

1. Collect the top-q% tail patches / top-ranked regions from every FAILED
   maskless design (tails, consensus, propose-verify) on CONTROL
   sequences.
2. Classify each false-positive region against cheap nuisance predicates:
   distance to nearest depth discontinuity (GT depth and DA3 depth,
   separately); occlusion status (GT backward-flow validity); distance to
   frame border; local texture energy; DA3 confidence; fwd-bwd cycle
   error.
3. Report the clutter taxonomy: fraction of false-positive mass per
   predicate (with overlaps), per statistic (strain vs residual vs
   Procrustes).
4. IF one or two predicates explain >= 70% of false-positive mass, design
   the corresponding suppression rule with constants CALIBRATED on dev
   controls (not eyeballed), and re-run the maskless gate once with
   suppression active.

Gates: same as F1 (target-region top-5, control FPR <= 5%); one
suppression design, no threshold sweep; failure closes this branch.
Rationale: this is how the v2 floors were built — measure the exploit,
bound it. It may rescue the hand-crafted family cheaply, or produce the
nuisance channels U3 needs, or fail informatively.

## 3. Proposed use 2 (U2): dense-label evaluation upgrade

Re-express all localization metrics against the derived dense field
instead of binary support: per-pixel PR curves weighted by soft target,
target-region rank where "target" = displacement above threshold (not
"the object"). This changes evaluation only — no method changes — and
makes the F1 audit gates well-posed for partially-deforming objects
(bend deforms the free end, not the clamped end; binary support dilutes
exactly the cells where we need precision).

## 4. Proposed use 3 (U3): the minimal calibrated rule (F1 audit, upgraded)

Execute the review's F1 audit with: (a) the dense labels from D1 (per
F2's stop condition, now satisfiable without re-render), (b) the
signal+nuisance channel set from the review's Q2 answer (strain WAFT/RAFT
+ disagreement, rigid residual, registered Procrustes + validity, cycle
error, DA3 confidence, depth-gradient magnitude, flow magnitudes, border
distance, same-anchor horizon slopes once F3's aligned version exists),
(c) a ~10-parameter logistic / shallow per-region ranker,
leave-one-scene-out over the 5 dev scenes, (d) the review's acceptance
gates unchanged (AUPRC >= 5x prevalence, top-5 target rank 4/5 scenes
per family, control clip FPR <= 5%).
Framing note: this is the honest meeting point of "non-trained" and
"trained" — a calibrated weighted sum in the same category as every
hand-picked threshold, fitted correctly instead of eyeballed. If ten
parameters over signal-proven channels cannot localize, no hand-tuned
rule can, and the failure is definitively about features (revising the
"boundary missing" hypothesis per the review's Q5 list).

## 5. Questions for Codex

Q1. D1 approximations: (i) 507-vertex interpolation of a smooth field —
    adequate, or does splat sparsity (~1 vertex / 40 px^2 on the target)
    create label artifacts a ranker could key on? (ii) boundary-uncertain
    band of 2 px — sufficient for disocclusion, or should it scale with
    local displacement?
Q2. U1 ordering: run clutter forensics BEFORE the Q1(review)
    label-independent region experiment, or after? Forensics may deliver
    the nuisance suppression that experiment needs; running it first
    risks one extra dev iteration on the same assets (forking-paths
    exposure). Which sequencing has better evidence hygiene?
Q3. U1's "one suppression design" rule: acceptable, or should suppression
    constants be folded into U3's ranker instead (fewer discrete
    decisions, but loses the interpretable hand-crafted rule)?
Q4. U2: any objection to redefining the F1 gates against soft dense
    labels? (The review's gates were written for region-level binary
    labels.) Proposed adaptation: region positive iff mean soft target
    >= 0.5 within region.
Q5. Does anything here change the adopted priority order in
    `REWARD_V3_LOCALIZATION_RESPONSE.md`? Current proposal: insert
    D1 (hours) immediately; U1 after F8 config-safety; U2 alongside D1;
    U3 replaces the previous "F1 audit" step verbatim with dense labels.

## 6. What this proposal does NOT change

No holdout access; no learned model beyond the U3 ranker (U-Net still
gated on U3 passing); no training-reward changes; the moving-only v3.0
remains a default-off ablation; the blinded real-video set (F7) remains
required before Option-A interpretation and still needs Jan's labeling
session.
