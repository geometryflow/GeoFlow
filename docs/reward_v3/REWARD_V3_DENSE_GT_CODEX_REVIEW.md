# Reward v3 Dense GT Proposal: Codex Review

Date: 2026-07-28

Reviewed:

- `REWARD_V3_DENSE_GT_PROPOSAL.md`
- `REWARD_V3_LOCALIZATION_RESPONSE.md`
- `REWARD_V3_LOCALIZATION_CODEX_REVIEW.md`
- dataset generation and geometry-capture code
- representative development artifacts

No validation, family-holdout, or locked-holdout content was inspected.

## Verdict

The underlying idea is good: the retained mesh trajectories contain enough
information to derive much better spatial labels without rerendering the
photorealistic sequences.

The proposed D1 derivation should not be implemented as written. Two changes
are required:

1. Rasterize the actual mesh topology with visibility, rather than
   nearest-vertex or inverse-distance interpolation.
2. Label pairwise shape change over the same endpoint pair as the reward map,
   rather than absolute deformation from the canonical mesh at one frame.

Ratings:

- Recover dense labels from retained geometry: **9/10**
- Nearest/IDW interpolation of per-vertex magnitudes: **3/10**
- Topology-aware pairwise rasterization: **9/10**
- U1 clutter forensics: **7/10 as analysis**, **4/10 as a new suppression
  branch**
- U2 metric upgrade: **8/10 after metric definitions are corrected**
- U3 low-capacity ranker: **7/10 after D1, F8, and the fixed hand-crafted
  experiment**

## Major Findings

### F1. Absolute canonical deformation is the wrong temporal target

**Position:** The primary dense label must be pair-specific.

**Reasoning:** `projected_displacement_px[t]` compares the deformed mesh at
frame `t` with the undeformed base shape under the same object pose and camera.
That answers:

> How different is this frame's shape from the benchmark's canonical shape?

The reward maps answer a different question:

> How much did shape change between source frame `a` and target frame `b`,
> after legitimate rigid motion is removed?

An object that starts deformed and then remains perfectly rigid should receive
zero temporal inconsistency. An absolute canonical-deformation label would
remain positive. The current benchmark starts from the canonical shape, so the
two quantities are correlated, but they are not mathematically equivalent.
The distinction becomes important for multiple anchors and for transfer to real
videos, where no canonical shape exists.

**Decision recommendation:** Store the absolute field only as an optional
diagnostic. Train and evaluate localization against a pairwise non-rigid-change
field aligned to each source/target map.

For a source frame `a`, target frame `b`, and material point with barycentric
coordinates `beta`:

```text
X_a          = sum_i beta_i * world_vertices[a, i]
X_b_actual   = sum_i beta_i * world_vertices[b, i]
T_ab         = rigid transform mapping rigid_reference_vertices[a]
               to rigid_reference_vertices[b]
X_b_frozen   = T_ab(X_a)

delta_uv     = project_b(X_b_actual) - project_b(X_b_frozen)
delta_px     = norm(delta_uv)
```

`T_ab` can be recovered exactly with Kabsch from the rigid-reference vertices
or extracted from the retained scene. This construction:

- is zero for `clean`;
- is zero for `rigid_translate`;
- removes the rigid component of `moving_bend`;
- is zero for an already-deformed but temporally frozen shape;
- measures the deformation increment over the same horizon as the feature map.

Attach the resulting value to the source pixel/material point. Store both the
2D vector and magnitude.

**Smallest validation:**

- Check all controls at horizons 8, 20, and 40.
- Acceptance: maximum valid `delta_px` below `1e-3` px for `clean`,
  `wall_clean`, and `rigid_translate`.
- Check that deformation magnitude scales with the interval of the linear
  shape-key animation.
- Stop condition: do not use absolute canonical displacement as ranker
  supervision if the pairwise and absolute maps differ materially across
  anchors.

### F2. Nearest-vertex interpolation ignores topology and visibility

**Position:** Vertex density is adequate, but the proposed interpolation is
not geometrically valid.

**Reasoning:** All vertices projecting inside the image does not mean all
vertices are visible. A check at frame 79 found:

| Sequence | Vertices in frame | Approximately depth-visible |
| --- | ---: | ---: |
| `bend-16px` | 507 | 260 |
| `bulge-16px` | 507 | 221 |
| `wall_bend-16px` | 425 | 337 |

Nearest or inverse-distance interpolation can therefore copy a back-side
vertex's value onto a visible front-side pixel. It can also interpolate across
unrelated surfaces of the monkey mesh, across silhouettes, or across a fold.
Masking the result by object support does not repair those errors.

The proposal's sparsity estimate is also pessimistic. Representative final
mask areas are:

- bend: 2,672 pixels for 507 vertices;
- bulge: 3,511 pixels for 507 vertices;
- wall bend: 5,130 pixels for 425 vertices.

That is roughly 5 to 12 support pixels per mesh vertex before hidden vertices,
not 40. Density is not the problem; visibility and surface connectivity are.

**Decision recommendation:** Use triangle topology and z-buffered,
perspective-correct barycentric rasterization.

The topology is recoverable without rerendering:

- monkey target: 507 vertices, 500 polygons, 968 loop triangles;
- wall target: 425 vertices, 384 polygons, 768 loop triangles.

These counts were read directly from representative retained `.blend` files.
Extract and cache triangle indices once per target topology. `edges` alone are
not sufficient to reconstruct the faces unambiguously.

For each required source frame:

1. Project the deformed source triangles.
2. Rasterize face ID, depth, and perspective-correct barycentric coordinates.
3. Intersect with the existing rendered instance mask to account for external
   occluders.
4. Use the same barycentric coordinates on the source and target vertex
   trajectories to compute F1's pairwise field.
5. Use target-frame z-buffer/depth and GT flow consistency to mark whether the
   actual endpoint is observable.

This is a software geometry pass, not a photorealistic render. If implementing
a reliable rasterizer becomes expensive, a cheap Blender face-ID/barycentric
pass is preferable to IDW interpolation and should still be far cheaper than
rerendering RGB, normals, and flow.

### F3. The proposed p90 validation is circular and not expected to match

**Position:** Keep p90 as a descriptive sanity check, not the correctness
criterion.

**Reasoning:** The proposed dense values originate from the same per-vertex
values whose p90 defines `achieved_projected_p90_px`. Comparing them primarily
checks interpolation arithmetic. It does not validate visible-face selection,
occlusion, barycentrics, or pairwise semantics.

Area-weighted pixel p90 is also not generally equal to vertex-weighted p90.
Large projected triangles and nonuniform vertex density legitimately change
the distribution.

**Decision recommendation:** Validate geometry and visibility independently.

Required D1 gates:

1. Rasterized source support versus rendered target instance support after a
   one-pixel boundary exclusion.
2. Rasterized source depth versus rendered depth.
3. Projected actual endpoint versus chained Blender GT correspondence on
   forward/backward-consistent pixels.
4. Pairwise field exactly zero on all rigid controls.
5. No unexplained holes inside eroded visible support.
6. Direct per-triangle random barycentric samples agree with the dense field.

Suggested acceptance:

- support IoU at least 0.995 after boundary exclusion;
- at least 99% coverage of eroded target support;
- endpoint correspondence median error below 0.25 px and p95 below 1 px;
- rigid-control maximum below `1e-3` px;
- random-sample magnitude error below 0.05 px.

Tune numerical tolerances only after confirming Blender depth and pixel-center
conventions; record the convention in the artifact schema.

### F4. Visibility needs separate geometric and observability masks

**Position:** A fixed two-pixel uncertain band is neither sufficient nor the
right primary mechanism.

**Reasoning:** There are three different concepts:

- geometric deformation, which is defined for a visible source material point;
- temporal observability, which requires a valid correspondence at the target;
- raster-boundary ambiguity from pixel coverage and antialiasing.

Occlusion can occur well inside an object's source silhouette. Conversely, a
large displacement does not make every nearby pixel uncertain. Scaling the
boundary band by displacement would erase more of the strongest signal and
would create a severity-dependent evaluation mask.

**Decision recommendation:** Store separate masks:

```text
source_visible
target_actual_visible
rigid_prediction_visible
flow_cycle_valid
raster_boundary_uncertain
```

Use z-buffer/depth and GT forward/backward consistency for visibility. A
one-pixel morphological boundary exclusion is reasonable for raster
uncertainty after measuring support alignment. It should not scale with
deformation magnitude.

The evaluation validity mask should mirror what the production statistic can
observe. For example, a flow-based map should require actual endpoint
visibility; a geometry-only diagnostic may report all source-visible points
separately.

### F5. The proposed region-positive rule rejects valid 4 px cases

**Position:** Do not define a region as positive when mean soft target is at
least 0.5.

**Reasoning:** Four pixels is the final per-vertex p90, not the mean. Even the
absolute final-frame vertex fields have mean `clamp(d/4)` values of about:

| Family at nominal 4 px | Mean soft value |
| --- | ---: |
| bend | 0.55 |
| bulge | 0.41 |
| uniform scale | 0.59 |
| moving bend | 0.55 |
| wall bend | 0.44 |

The proposed rule already labels `bulge` and `wall_bend` negative before
rasterization. For a 40-frame pair in an 80-frame linear animation, the
pairwise deformation increment is only about half the final absolute
deformation, so the problem is larger.

Soft-label AUPRC is also not uniquely defined. Standard average precision
expects binary labels; using soft values as sample weights is a different
metric and must be named and specified.

**Decision recommendation:** Store raw `delta_px` and derive several
predeclared views:

- binary pixel labels at pairwise displacement thresholds such as 0.5, 1.0,
  and 2.0 px;
- continuous displacement-mass capture;
- rank correlation with raw displacement;
- region relevance based on captured deformation mass and purity.

For region ranking, define:

```text
mass_recall(R) = sum(delta_px inside R) / sum(delta_px in the frame)
mass_density(R) = mean(delta_px inside R over valid pixels)
```

A top-five hit should require both useful mass recall and density. The exact
thresholds should be predeclared after inspecting geometry distributions, not
chosen separately per feature map.

Retain the F1 clip-level gate, but report it for each binary displacement
threshold. Do not silently replace binary AUPRC with a soft-label variant.

### F6. U1 must measure true-signal destruction, not only clutter removal

**Position:** Clutter forensics is worthwhile, but the proposed 70% rule is
one-sided.

**Reasoning:** Depth edges, motion boundaries, and occlusions also occur on the
small deforming target. A nuisance predicate can explain 70% of control
false-positive mass while deleting most of the desired deformation signal.
Overlapping predicates can also each claim the same false-positive pixels.

GT nuisance fields are valid for diagnosis but cannot justify a shipped
suppression rule unless a production-available estimate reproduces the result.

**Decision recommendation:** For every nuisance predicate, report:

- union coverage of false-positive mass;
- precision of the nuisance predicate;
- fraction of true dense deformation mass removed;
- change in valid coverage;
- the same quantities for GT and production-estimated nuisance maps.

Advance a suppression only if it removes at least 70% of false-positive mass,
retains at least 90% of dense deformation mass at 4 px, and preserves the
existing coverage floor. Evaluate constants inside leave-one-scene-out folds.

Do not sum overlapping predicate percentages. Use union coverage or a
mutually-exclusive priority taxonomy.

### F7. Failure of a ten-parameter ranker would not prove all features fail

**Position:** U3 is a good minimal audit, but its proposed interpretation is
too absolute.

**Reasoning:** A logistic ranker tests approximately linear separability under
one region representation. A hand-crafted rule can contain nonlinear
interactions, temporal conjunctions, scale normalization, or a different
region hierarchy. Conversely, a successful ranker can exploit renderer or
scene regularities.

**Decision recommendation:** Interpret U3 as:

> A low-capacity fixed ranker can or cannot recover localization from this
> channel and region representation under scene-grouped development
> cross-validation.

That is a useful result. It is not a proof over all possible rules.

Five development scenes also do not estimate a population control FPR of 5%.
There are only 15 development control clips; zero false positives is the only
way to pass the benchmark's operational 5% threshold, and even 0/15 has wide
uncertainty. Generate more independent training/control scenes before treating
the number as a generalization estimate.

## Answers to the Proposal Questions

### Q1. Are 507 vertices and a two-pixel boundary band adequate?

**Position:** Vertex count is adequate. IDW/nearest interpolation is not.

Use topology-aware, perspective-correct triangle rasterization and z-buffer
visibility. Hidden monkey vertices make topology mandatory. Extract loop
triangles from the retained `.blend` files; no RGB rerender is required.

Use measured visibility masks plus a one-pixel raster-boundary uncertainty
band. Do not scale boundary uncertainty with displacement. Store pairwise
shape-change labels, not only per-frame canonical displacement.

### Q2. Should clutter forensics run before the final region experiment?

**Position:** Run D1 first. Run U1 as descriptive analysis before freezing the
final region/ranker inputs, but do not spend a separate naive dev rerun on a
hand-selected suppression.

Recommended sequence:

1. F8 configuration-safe result plumbing.
2. D1 topology-aware pairwise dense labels and validation.
3. U1 clutter taxonomy with true-signal-retention measurements.
4. Freeze the label-independent region experiment and nuisance channels.
5. Evaluate the entire selection/calibration pipeline with outer
   leave-one-scene-out folds.

If nuisance selection occurs globally before the outer folds, the held-out
development scene has leaked into feature selection. Select/calibrate within
the four training scenes of each fold. If different nuisance rules are chosen
in most folds, treat the design as unstable.

The predeclared piecewise-rigidity experiment can also run without waiting for
U1; U1 should not mutate its core hypothesis after results are seen.

### Q3. Separate suppression or fold it into U3?

**Position:** Prefer continuous nuisance channels in U3.

Hard suppression creates blind spots and a new coverage exploit. A small,
regularized logistic/ranking model remains interpretable through its
coefficients and can learn continuous downweighting. Keep existing coverage
floors and log removed mass.

Only retain a separate hand-crafted suppression if U1 finds one
production-available predicate whose union removes at least 70% of clutter
while preserving at least 90% of dense deformation mass in every family. Freeze
that rule before the final run.

### Q4. Should F1 use soft dense labels and mean-soft region positives?

**Position:** Use the dense field, but reject the proposed thresholding.

Keep raw pairwise displacement. Report binary PR at fixed physical thresholds
and continuous deformation-mass metrics. Define top-region success by mass
capture plus density, not mean `clamp(d/4) >= 0.5`.

All feature maps and labels must refer to the same source frame, target frame,
and observability mask. Pool dense labels onto Procrustes centers and region
supports using the corrected spatial coordinates.

### Q5. Does this change the adopted priority order?

**Position:** It inserts label construction before the remaining localization
experiments, but it does not replace the F1 audit.

Revised order:

1. F8 configuration-safe outputs.
2. D1 topology-aware **pairwise** GT derivation and validation.
3. F3 aligned same-anchor maps and the one fixed label-independent region
   experiment.
4. F7 real-video localization set in parallel when Jan's labels are
   available.
5. U1 clutter forensics as diagnosis, with true-signal retention.
6. U3 low-capacity, scene-grouped ranker using the corrected labels.
7. A larger domain-randomized training corpus only if U3 passes.
8. U-Net or reward integration only after synthetic and real-video gates.

D1 should be generated on demand for the anchor/horizon pairs used by the
experiments. A full 80-frame scalar field for all 140 development sequences is
about 18 GB before vectors and masks and is unnecessary. Cache a versioned
artifact containing only required pairs first.

## Recommended Artifact Contract

For each `(sequence_id, source_frame, target_frame)`:

```text
delta_uv_px                 float32 [H, W, 2]
delta_magnitude_px          float32 [H, W]
source_visible              uint8   [H, W]
target_actual_visible       uint8   [H, W]
rigid_prediction_visible    uint8   [H, W]
flow_cycle_valid            uint8   [H, W]
raster_boundary_uncertain   uint8   [H, W]
face_id                     int32   [H, W]
barycentric                 float32 [H, W, 3]   # optional after validation
```

Global metadata:

```text
schema_version
derivation_git_commit
dataset_config_hash
sequence_metadata_hash
camera_convention
pixel_center_convention
triangle_topology_hash
source_frame
target_frame
label_semantics = "pairwise_nonrigid_change_after_object_rigid_transport"
```

Do not call the artifact exact until support, depth, endpoint correspondence,
and rigid-control gates pass. After those gates, it is exact for the retained
piecewise-linear mesh up to rasterization tolerance.

## Final Recommendation

Approve the dense-GT work with the D1 corrections above. It is a better use of
the retained dataset than rerendering and directly improves the F1 audit.

Reject nearest/IDW magnitude interpolation, the fixed two-pixel uncertainty
rule, the p90-only validation gate, and the mean-soft region threshold. The
correct implementation is topology-aware and pairwise. Once that artifact
passes geometric validation, proceed with the one fixed region experiment and
the low-capacity ranker under scene-grouped evaluation.

