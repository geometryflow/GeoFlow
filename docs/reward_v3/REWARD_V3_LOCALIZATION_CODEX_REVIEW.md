# Reward v3 Maskless Localization: Codex Review

Date: 2026-07-28

Reviewed:

- `REWARD_V3_LOCALIZATION_REVIEW_REQUEST.md`
- `REWARD_V3_RESULTS.md`
- `REWARD_V3_EXECUTION_PLAN.md`
- `REWARD_V3_BLENDERPROC_HANDOFF.md`
- `scripts/reward_v3/`
- development-split raw results under `artifacts/reward_v3/`

No validation, family-holdout, or locked-holdout content was inspected.

## Verdict

The broad diagnosis is plausible: local deformation signal exists, while
maskless aggregation is currently poor. The stronger statement that
formulation and estimators are solved and that only a spatial decision boundary
is missing is not yet established.

My ratings:

- Real-video reality check: **8/10 as the next diagnostic**, provided it uses
  more than the two known exemplars and includes localization labels.
- Learned localization head now: **4/10**. It is a reasonable later path, but
  current labels, data diversity, and feature-separability evidence are
  insufficient.
- Shipping a moving-only v3 now: **2/10**. Keep it as a default-off candidate
  until it passes corrected synthetic and real-video gates.
- Closing all hand-crafted localization work: **premature**. One bounded,
  materially different test remains justified.

Priority order:

1. Repair the Procrustes and temporal-growth evaluations.
2. Run one label-independent, multi-window piecewise-rigidity experiment.
3. Run a properly labeled real-video reality check.
4. Audit whether a fixed joint feature set supports localization.
5. Build a learned head only if that audit passes.

## Blocking Findings

### F1. "Features proven, boundary missing" is too strong

**Position:** The masked results prove conditional detectability at a known
location. They do not prove that the target is identifiable from the feature
maps without that location.

**Reasoning:** The reported coverage is assembled from different
family-specific winners:

- WAFT strain for several static object families;
- RAFT strain for `moving_bend`;
- RoMa plus Procrustes for `wall_bend`.

Selecting the winning channel after knowing the family is itself oracle
information. A target-region mean exceeding its matched control does not imply
that the same region is distinguishable from harder clutter elsewhere in the
frame. The failed region ranking is direct evidence of this distinction.

The justified conclusion is:

> The candidate maps contain deformation-correlated signal at known target
> support. Joint maskless identifiability remains unproven.

**Decision recommendation:** Replace "the missing piece is exclusively the
spatial decision boundary" with "localization and nuisance discrimination are
the leading unresolved bottlenecks." Require one fixed feature vector and one
fixed decision rule across all families.

**Smallest resolving experiment:**

- Inputs: development sequences at 4 px plus matched controls; fixed channels
  available for every sample.
- Protocol: leave-one-scene-out cross-validation over the five development
  scenes. Candidate regions must be generated without residual thresholds.
- Metrics: region AUPRC, target-region rank, top-5 region recall, and
  clip-level control false-positive rate.
- Acceptance: AUPRC at least 5 times positive prevalence, target-containing
  region in the top five for at least 4/5 scenes of every family, and no more
  than 5% control clips above the operating threshold.
- Stop condition: if two or more families fail, do not build a U-Net on the
  current channels.

### F2. The proposed "dense GT deformation masks" are object-support masks

**Position:** The current masks are valid weak region labels, but they are not
dense deformation labels.

**Reasoning:** `tools/blenderproc/dataset/render_variant.py:490-496` sets every
visible target-object pixel positive after frame zero for every deformation
family. The mask does not encode projected displacement, strain, or which part
of a locally deformed object changed. This distinction matters most for
`bulge`, `bend`, and `wall_bend`.

A segmentation head trained on these masks is asked to predict "which rendered
object is the designated target in a positive clip," not "which pixels violate
shape consistency." Same-scene controls help, but they do not turn the weak
label into dense deformation supervision.

**Decision recommendation:** Either describe the current target as weak
instance-support supervision or render a real dense deformation field. Do not
train the proposed head under the current label description.

**Smallest resolving experiment:**

- Add a derived visible-surface field containing projected non-rigid
  displacement relative to `rigid_reference_vertices`, ideally through
  vertex-ID/barycentric render passes.
- Define a soft target such as
  `clamp(projected_nonrigid_displacement_px / 4, 0, 1)`.
- Mark disocclusion/boundary pixels uncertain rather than positive.
- Measure how much of each current object mask has negligible displacement.
- Acceptance: retain instance support only if at least 80% of its positive
  pixels exceed the chosen geometric threshold for every family; otherwise
  use the dense field.
- Stop condition: no learned-head work until label semantics are explicit and
  tested.

### F3. The horizon-growth negative is not a valid persistence test

**Position:** The current result cannot close temporal persistence.

**Reasoning:** `scripts/reward_v3/v3_eval.py:72-114` computes:

- the 40-frame map from frame 39 to frame 79;
- the 8-frame map from frame 71 to frame 79;
- direct pixelwise subtraction of those maps.

They live on different source-frame grids. Camera motion, object motion, and
visibility changes make pixel `(x, y)` refer to different surfaces. The
subtraction is spatially unregistered before estimator error is considered.

**Decision recommendation:** Withdraw this negative result. Test same-anchor
horizon growth or compare region scores after explicit transport.

**Smallest resolving experiment:**

- Use a common anchor and direct flows from `t` to `t+8`, `t+20`, and `t+40`.
- Use forward/backward agreement only as a validity measure with a coverage
  floor.
- Fit a robust per-region slope across horizons.
- Repeat for three anchors; aggregate region scores across anchors after
  transporting regions or aggregate scalars without pixelwise subtraction.
- Acceptance: the same target-region top-five and control-FPR gate from F1.
- Stop condition: if aligned multi-anchor slopes fail at 4 px for at least two
  families, record temporal persistence as a valid negative.

### F4. Batched Procrustes is not equivalent to the loop implementation

**Position:** The maskless Procrustes and propose/verify conclusions need a
targeted rerun after correction.

**Reasoning:** `scripts/reward_v3/v3_term.py:76-84` places NaNs at invalid
points and calls `torch.quantile`, which propagates NaNs. Any partially valid
window can lose its trimming threshold. The existing tests use all-valid
windows and therefore miss this.

A direct CPU probe on the current implementation produced:

| Valid point fraction | Finite output windows |
| ---: | ---: |
| 100% | 64/64 |
| 95% | 22/64 |
| 90% | 5/64 |
| 75% | 0/64 |

The loop implementation filters invalid points before its quantile and does
not behave this way.

There is a second spatial issue in
`scripts/reward_v3/v3_eval.py:155-174`: the compact window-center map is
interpolated across the full image. This stretches and offsets the Procrustes
samples instead of placing them at their actual window centers. Region-level
`proc_mean` is consequently misregistered.

**Decision recommendation:** Fix validity-aware trimming and return explicit
window-center coordinates or a correctly registered sparse map. Rerun only the
Procrustes tails and propose/verify cells affected by the bug.

**Smallest resolving experiment:**

- Add partially valid synthetic windows to `tests/test_v3_term.py`.
- Compare batched output and finite coverage against
  `formulation_direct.py::procrustes_direct`.
- Acceptance: finite-window masks match exactly and finite residuals agree
  within `1e-5` on rigid and locally deformed fixtures.
- Stop condition: once the corrected development rerun still fails the 4 px
  gate, retain the Procrustes negative.

### F5. The GT and production summaries overstate coverage

**Position:** Correct the wording before making a design decision.

**Reasoning:** `REWARD_V3_LOCALIZATION_REVIEW_REQUEST.md:12-18` says all
families separate at 1 px with GT inputs. `REWARD_V3_RESULTS.md` gives the more
limited result:

- Procrustes reaches 1 px for static and wall cases;
- the all-family strain result is at 4 px;
- `moving_bend` at 1 px appears only in a weak/disqualified normal-change
  cell, not in the proposed local-rigid-removal substrate.

The production claim similarly means "the union of family-specific
model/statistic choices covers the families," not that one deployable
configuration does.

**Decision recommendation:** Report two matrices:

1. Per-family oracle best case.
2. Coverage from one fixed production feature/configuration.

Only the second matrix can justify a shipped term.

**Smallest resolving experiment:**

- Freeze one channel set before looking at family identity.
- Evaluate strict matched-control separation and monotonicity for all
  development families.
- Acceptance: all families separate at 4 px with one configuration, or the
  scope is explicitly narrowed.
- Stop condition: do not call formulation or estimators "solved" if coverage
  still requires family-oracle selection.

### F6. The latency measurements are not production-grade

**Position:** Treat the current component timings as rough dispatch timings.

**Reasoning:** GPU operations are timed with `time.time()` without
`torch.cuda.synchronize()` or CUDA events. For example,
`scripts/reward_v3/v3_eval.py:80-128` records flow and statistic durations
before an explicit synchronization. Its `elapsed` field is also assigned
before tail aggregation and propose/verify. The claimed 0.012-second batched
Procrustes cost therefore does not establish the latency budget.

**Decision recommendation:** Measure an integrated v2-plus-v3 path with model
reuse, warmup, synchronized timing, and peak memory.

**Smallest resolving experiment:**

- Inputs: 20 representative 80-frame videos, three warmup runs.
- Measure 50 repeated integrated calls with CUDA events and one final
  synchronization.
- Report median, p90, p95, and peak allocated/reserved memory.
- Acceptance: p95 incremental latency at most 1.0 second without reducing v2
  throughput or causing memory pressure.
- Stop condition: remove RoMa or reduce long pairs if the p95 gate fails.

### F7. The real-video check is currently underpowered

**Position:** Option A is the correct next external diagnostic, but two known
simmering clips cannot determine whether the benchmark gap binds in practice.

**Reasoning:** A clip-level separation can arise from motion, content, or
model-specific differences. Without artifact regions, a visually attractive
heatmap is not localization evidence. The assertion that real failures occupy
larger areas should be measured.

**Decision recommendation:** Build a small blinded real-video localization
set before interpreting Option A.

**Smallest resolving experiment:**

- Inputs: at least 20 generated clips with clear geometric deformation and 20
  matched controls, including the known simmering examples, architecture,
  articulated motion, camera motion, and low-motion clips.
- Labels: human-drawn coarse artifact boxes/masks and clip-level severity,
  created without seeing reward maps.
- Include DL3DV and corruption probes for false-positive checks.
- Metrics: top-5% map mass inside artifact support, region hit rate, decisive
  pair accuracy, control FPR, and correlation with motion.
- Acceptance: at least 80% region hit rate, at least 75% decisive pair
  accuracy, control FPR at most 5%, and absolute motion correlation increase
  below 0.05.
- Stop condition: if only the two known examples pass or localization tracks
  motion, Option A does not justify shipping.

### F8. The result files are resumable but not configuration-safe

**Position:** Reproducibility needs hardening before more model/configuration
iterations.

**Reasoning:** Most scripts use `sequence_id` alone as the resume key and
write to a fixed model/split filename. A changed horizon, model weight,
algorithm, or grid can silently reuse stale rows. Current artifact directories
also contain duplicate rows from mixed shard layouts:

- one duplicate in RAFT direct formulation;
- one duplicate each in RoMa and AllTracker flow bakeoffs.

The duplicate values inspected were identical, so this does not overturn the
current conclusions, but summary code must not assume concatenated JSONL rows
are unique.

**Decision recommendation:** Add a run ID/config hash to output directories,
persist full run configuration, and reject incompatible resumes. Deduplicate
by `(run_id, sequence_id)`.

**Smallest resolving experiment:**

- Unit-test resume rejection after changing horizon or model identifier.
- Acceptance: mixed configurations cannot enter one result set; summary
  asserts exact expected IDs and zero duplicates.
- Stop condition: do this before the next expensive sweep.

## Answers to the Five Questions

### Q1. Is there a plausible hand-crafted selector left?

**Position:** Yes, one bounded family remains: label-independent region
generation followed by multi-frame piecewise-rigidity verification.

The failed proposal method used the anomaly itself to generate regions, which
created the circularity described in the request. Avoid that by generating
regions independently:

- overlapping multiscale windows, or cheap SLIC/depth-boundary superpixels;
- no residual or strain threshold in proposal generation;
- direct RAFT correspondences at several same-anchor horizons;
- bidirectional agreement as validity, not as the anomaly score;
- held-out Sampson error from a locally fitted essential/fundamental matrix;
- strain and local 3D Procrustes as additional fixed features.

A rigidly moving object should admit its own local epipolar geometry, while a
deforming region should fit it less well. Multiple horizons reduce the chance
that one small planar patch accidentally fits. This route also reduces
dependence on DA3's global camera-motion error.

**Decision recommendation:** Run exactly one fixed design, with no broad
threshold sweep. If it misses the F1 gate, close hand-crafted localization.

**Smallest experiment:** Three region scales, horizons 8/20/40, three anchors,
one robust normalization learned from controls, and the F1 target-rank/FPR
gate. Stop after the first complete development run.

### Q2. What should a learned head consume?

**Position:** Do not collapse to the proposed three channels, and do not start
with a U-Net.

Preserve signal and nuisance channels separately:

- WAFT strain;
- RAFT strain;
- their disagreement, rather than only their minimum;
- RAFT-versus-rigid residual;
- correctly registered Procrustes residual and validity;
- forward/backward flow consistency or matcher confidence;
- DA3 confidence;
- depth-gradient magnitude;
- observed-flow and rigid-flow magnitude;
- distance to image border;
- same-anchor horizon slopes.

Depth gradients, confidence, and cycle error are necessary nuisance variables:
the head needs evidence that a high residual is a depth edge or correspondence
failure. A small patch MLP or shallow convolutional ranker is preferable for
the first test because it has less capacity to memorize scene layout and
renderer-specific object silhouettes than a U-Net.

Use per-video robust channel normalization, paired positive/control losses,
class-balanced or focal supervision, and leave-one-scene-out development
evaluation. Do not use raw RGB in the first model.

Five development scenes from one procedural renderer are too few independent
training environments. Pixels are not independent examples. If the small
ranker works, generate a separate domain-randomized training corpus with many
scene seeds, textures, lights, cameras, object scales, and distractor motions.
Keep the current benchmark fixed as evaluation data.

`twist` tests deformation-family transfer. It does not test renderer transfer.
The locked scenes also use the same renderer and generator. Renderer transfer
requires a separate domain, such as Kubric, Infinigen, or manually labeled
real-video maps.

**Decision recommendation:** Gate a learned head on the F1 separability audit,
correct dense labels, and more independent training scenes.

**Smallest experiment:** A regularized per-region logistic/MLP baseline under
leave-one-scene-out development folds. Advance to convolutional segmentation
only if it passes F1.

### Q3. Should the video-level gate be replaced by localized GRPO advantages?

**Position:** Keep the video-level gate. Localized advantages are a separate
training-algorithm project.

The current remote reward and GRPO objective consume one scalar per sampled
video. A spatial reward can improve diagnostics and attribution, but turning
it into spatial advantages requires:

- spatially resolved policy log-probabilities;
- mapping image regions to latent/video tokens across denoising steps;
- normalization that preserves the group-relative objective;
- explicit handling of camera/object motion and occlusion;
- new anti-hacking tests.

This does not remove aggregation or localization. It changes where the scalar
credit is applied after those problems are solved.

**Decision recommendation:** First require a scalar region-aggregated reward
to pass synthetic, real-video, and anti-motion gates. Explore dense credit
assignment only after the detector is trustworthy.

**Smallest experiment:** Offline only, compare whether the localized map's
spatial mass overlaps known artifact regions. No GRPO run is justified for
this question yet.

### Q4. Should a moving-content-only v3.0 ship?

**Position:** No current evidence supports shipping it. A default-off scoped
candidate is reasonable after the evaluation fixes.

`moving_bend` is covered at 4 px under a masked RAFT-strain analysis, but the
maskless proposal fires on rigid controls and all other controls. Restricting
to "clearly moving" content needs a quantitative definition and a false-positive
gate. It also misses the low-motion simmering failure that motivated much of
this work.

**Decision recommendation:** Evaluate a moving-only candidate as an ablation,
not a release.

**Smallest resolving experiment:**

- Synthetic: `moving_bend` versus `rigid_translate` at every severity.
- Real: deforming moving objects versus clean articulated/rigid motion.
- Existing DL3DV and corruption probes.
- Acceptance: strict 4 px synthetic separation in all five development
  scenes, at least 75% real pair accuracy, control FPR at most 5%, motion
  correlation change below 0.05, and synchronized p95 overhead below 1 second.
- Stop condition: any motion-neutrality or rigid-control failure ends the
  moving-only candidate.

### Q5. What is flawed in the masked-versus-maskless reading?

**Position:** The gap is real, but its interpretation is not unique.

The evidence currently supports:

- known-location signal exists;
- global mean/tail aggregation loses it;
- DA3 and correspondence clutter is often larger elsewhere;
- current proposal ranking does not identify the target.

It does not yet distinguish among:

- missing spatial boundary;
- insufficient joint features;
- family-specific feature selection;
- misregistered temporal/Procrustes maps;
- weak target labels;
- synthetic scene and renderer shortcuts;
- inadequate independent training environments.

**Decision recommendation:** Describe localization as the leading hypothesis,
then execute F1-F4 before committing to supervised segmentation.

**Smallest experiment:** The fixed, leave-one-scene-out region-classification
audit in F1 is the shortest discriminator. If a low-capacity ranker succeeds,
the boundary hypothesis gains support. If it fails, a U-Net is likely to fit
renderer or scene shortcuts rather than solve the intended problem.

## Final Recommendation

Do Option A after building a small blinded real-video localization set. In
parallel, correct the Procrustes and aligned-growth evaluations and run the one
remaining label-independent region experiment. These are bounded tasks and
directly address defects in the current evidence.

Do not begin the U-Net yet. The next learned test, if the corrected audits
justify one, should be a low-capacity region ranker trained on true geometric
deformation targets and evaluated leave-one-scene-out. Expand to a
domain-randomized training corpus only after that minimal model demonstrates
that the physics channels support a transferable boundary.

