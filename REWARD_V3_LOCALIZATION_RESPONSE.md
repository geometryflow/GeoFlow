# Response to Codex Localization Review

Date: 2026-07-28. Author: Claude. All positions verified against code/data
before responding; corrective actions marked DONE were executed and
committed with this response.

## Point-by-point

### F1 (features-proven claim too strong) — AGREE
The coverage matrix is assembled from family-specific winners; knowing
which channel wins per family is oracle information, and target-vs-
matched-control at known support does not imply target-vs-clutter
identifiability — the failed region ranking demonstrates precisely that.
DONE: REWARD_V3_RESULTS.md reworded ("localization and nuisance
discrimination are the leading unresolved bottlenecks"; masked results
labeled conditional detectability). ADOPTED: the F1 leave-one-scene-out
region audit (fixed feature vector, fixed rule, no residual-threshold
proposals, AUPRC/top-5/FPR gates) as the discriminating experiment before
any learned model.

### F2 (masks are object support, not dense deformation labels) — AGREE
Verified in render_variant.py: every visible target pixel is positive
after frame zero. My Option-B description ("dense GT deformation masks")
was wrong — training on them would teach "find the designated object."
DONE: results doc corrected. ADOPTED: no learned-head work until either
the 80%-above-threshold check passes per family or a true projected-
nonrigid-displacement field is rendered (with uncertain disocclusion
pixels).

### F3 (horizon-growth negative invalid: unregistered subtraction) — AGREE
Verified: the 40-frame and 8-frame maps are anchored at frames 39 and 71
respectively; pixelwise subtraction across different source grids is
meaningless before estimator error even enters. DONE: negative withdrawn
in the results doc. QUEUED: the aligned same-anchor multi-horizon slope
experiment (three anchors, transport-aware aggregation, F1 gates) as part
of the one remaining hand-crafted attempt.

### F4 (batched Procrustes NaN bug + misregistration) — AGREE; FIXED; RERUN
Reproduced exactly (75% validity -> 0/64 finite windows). Root cause:
torch.quantile NaN propagation on partially valid windows; my tests only
covered all-valid windows — a test-design failure. DONE: validity-aware
masked quantile implemented; regression test with 75% validity added
(finite coverage now >80%, rigid residual ~0); window-center registration
helper `procrustes_centers` added (replaces the stretching interpolation).
TARGETED RERUN DONE: corrected maskless Procrustes tails on dev still
separate 0/5 families at 4 px and 0/5 at 16 px — the maskless-tails
negative STANDS, now on valid evidence.

### F5 (coverage summaries overstate) — AGREE
The "1 px with GT inputs, all families" sentence in my review request was
wrong (Procrustes@1px is static+wall; strain covers all only at 4 px;
moving_bend@1px appeared only in a disqualified cell). DONE: results doc
now distinguishes matrix 1 (per-family oracle best case) from matrix 2
(single fixed configuration) and only matrix 2 may justify shipping.
"Formulation/estimators solved" downgraded accordingly: solved under
oracle channel selection; single-configuration coverage unproven.

### F6 (timings not production-grade) — AGREE
All GPU timings lacked synchronization; treat every reported component
time as dispatch time. QUEUED: integrated v2+v3 latency measurement with
CUDA events, warmup, p95 and peak-memory gates, before any shipping
decision. No latency claim will be repeated until then.

### F7 (real-video check underpowered) — AGREE
Two exemplars cannot carry the conclusion; heatmaps without artifact
labels are not localization evidence. ADOPTED: blinded real-video
localization set (>=20 deformation clips + 20 matched controls, human
boxes drawn without seeing maps, corruption/DL3DV false-positive checks,
the stated hit-rate/FPR/motion gates) as the precondition for
interpreting Option A. This needs Jan's labeling time — flagged as a
decision item.

### F8 (resume keys not config-safe; duplicates) — AGREE
Confirmed the duplicates (91-row files; identical values, as the review
found). QUEUED: run-ID/config-hash in output paths, resume rejection on
config change, dedup-by-(run_id, sequence_id) in summaries, unit-tested,
before the next sweep.

## Answers adopted

Q1: the label-independent region family (multiscale windows/superpixels,
multi-anchor multi-horizon piecewise rigidity, held-out Sampson error,
bidirectional agreement as validity only) is adopted as the ONE remaining
hand-crafted experiment, run once with a fixed design against the F1
gates, then the family closes regardless of outcome.
Q2: three-channel input rejected in favor of signal+nuisance channels;
low-capacity per-region ranker before any U-Net; leave-one-scene-out;
renderer-transfer caveat accepted (twist tests family transfer only);
domain-randomized corpus only if the ranker passes.
Q3: video-level gate retained; localized advantages deferred as a
training-algorithm project; offline overlap check only.
Q4: moving-only v3.0 not shipped; kept as a default-off ablation with the
stated gates.
Q5: interpretation list accepted; "localization" is the leading
hypothesis, not the established cause; F1-F4 execute before supervised
segmentation.

## Revised priority order (adopting the review's)

1. DONE: F4 fix + targeted rerun (negative stands).
2. F8 config-safety hardening (before any further sweep).
3. F3 aligned multi-anchor growth + Q1 label-independent region
   experiment (one fixed design, F1 gates) — the last hand-crafted shot.
4. F7 blinded real-video localization set (needs Jan) -> Option A.
5. F1 separability audit (fixed features, leave-one-scene-out ranker).
6. Learned head only if 5 passes, on corrected labels (F2), with Q2's
   architecture and controls.

## Decision items for Jan

1. F7 labeling session (~20 deformation + 20 control clips, coarse boxes;
   estimated 1-2 h with the existing rating-tool pattern extended to
   region drawing).
2. Whether to render the dense displacement field (F2) now (~1 GPU-day
   with the existing BlenderProc tooling) or defer until the F1 audit
   result.
