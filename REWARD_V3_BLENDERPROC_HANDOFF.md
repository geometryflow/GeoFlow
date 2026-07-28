# Reward v3 BlenderProc Dataset: Claude Handover

Audience: the next Claude session implementing and evaluating Reward v3.

This document is the operational handover for the synthetic deformation
benchmark. Read it together with:

1. `REWARD_V3_EXECUTION_PLAN.md` for the reward decision tree.
2. `HANDOFF.md` for reward history, known failure modes, and real-video
   validation.
3. `tools/blenderproc/dataset/README.md` for dataset generation details.

The benchmark is complete. Do not spend the next session redesigning scenes or
regenerating it. The next task is to measure what the current reward sees,
separate estimator failure from aggregation failure, and only then test the
smallest justified reward change.

## 1. Current State

The full BlenderProc v0 dataset has been rendered and validated:

- Root:
  `/home/janackermann/Code/GeoFlow/artifacts/reward_v3/blenderproc_dataset_v0`
- Size: 54 GB
- Sequences: 264
- Scene seeds: 1000 through 1007
- Frames per sequence: 80
- Resolution: 832 x 480
- Frame rate: 16 fps
- Samples per pixel: 16
- Videos: 264 MP4 files, all verified as 80 readable frames at 832 x 480
- Raw outputs: 21,120 RGB PNGs and 21,120 HDF5 files
- GPUs currently available: 8 x H100 80 GB

The complete initial render took about 69 minutes. A later 48-sequence wall
update took about 13 minutes. Full analysis takes about 65 seconds.

The dataset is generated evidence and is ignored by git. Do not delete it
because it does not appear in `git status`.

## 2. Authoritative Files

Use these files instead of inferring dataset membership from directory names:

```text
artifacts/reward_v3/blenderproc_dataset_v0/
  dataset_config.json
  manifest.jsonl
  analysis_summary.json
  analysis_report.md
  distortion_contact_sheet.png
  splits/
    development.txt
    validation.txt
    family_holdout.txt
    locked_holdout.txt
  sequences/<sequence_id>/
    video.mp4
    rgb/*.png
    hdf5/*.hdf5
    geometry_gt.npz
    metadata.json
    scene.blend
    render.log
```

`manifest.jsonl` is the source of truth for sequence paths, scene IDs, family,
severity, split, frame count, and available frame strides. Resolve all relative
paths against the dataset root.

Before reward work, run the existing integrity analyzer once:

```bash
cd /home/janackermann/Code/GeoFlow
tools/blenderproc/dataset/analyze.sh \
  artifacts/reward_v3/blenderproc_dataset_v0
```

It currently completes with zero failures.

## 3. Dataset Design

### Controls

- `clean`: camera motion with a static target object
- `rigid_translate`: camera motion plus rigid target translation
- `wall_clean`: checker-textured static wall panel

### Deformations

- `bend`
- `twist`
- `bulge`
- `uniform_scale`
- `moving_bend`: rigid translation plus bending
- `wall_bend`: deformation of a textured architectural panel

Every deformation family has final projected p90 vertex displacements of
1, 2, 4, 8, and 16 pixels. Deformation increases linearly from zero over the
80 frames. The target values are measured from rendered camera geometry, not
estimated by a learned model.

Matched controls are:

| Deformation family | Control |
| --- | --- |
| `bend`, `twist`, `bulge`, `uniform_scale` | `clean` |
| `moving_bend` | `rigid_translate` |
| `wall_bend` | `wall_clean` |

Static deformation variants are pixel-identical to their control at frame
zero. All videos use the same encoder settings, so codec differences should
not provide a family shortcut.

## 4. Ground Truth Contract

Each `geometry_gt.npz` contains:

```text
world_vertices                (80, 507, 3) float32
rigid_reference_vertices      (80, 507, 3) float32
projected_displacement_px     (80, 507)    float32
edge_log_strain               (80, 1005)   float32
face_normal_change_deg        (80, 500)    float32
object_motion_px              (80,)        float32
edges                         (1005, 2)     int32
deformation_masks             (80, 480, 832) uint8
```

The geometry arrays are exact consequences of the Blender mesh, animation,
camera, and projection. `rigid_reference_vertices` use the same object pose as
the rendered target but retain the undeformed base shape. Therefore:

- `world_vertices - rigid_reference_vertices` isolates non-rigid deformation.
- `object_motion_px` measures rigid projected target motion.
- `edge_log_strain` catches length change.
- `face_normal_change_deg` catches bending and twisting.
- `uniform_scale` intentionally has strain but essentially no normal-direction
  change.

Important label nuance: `deformation_masks` are the exact rendered instance
support of the target object after deformation begins. They are not a dense
per-pixel displacement-magnitude field and should not be described as one.
Use them for inside-target versus outside-target localization. Use
`projected_displacement_px`, strain, and normal change for exact deformation
magnitude. If dense local deformation labels become necessary, add them as a
separate derived artifact rather than silently changing the mask's meaning.

Each HDF5 frame contains at least:

- RGB color
- metric depth
- surface normals
- instance segmentation
- forward optical flow
- backward optical flow
- camera intrinsics
- camera pose
- deformation mask

Blender optical flow includes all visible image motion: camera, rigid object
motion, and deformation. It is not the camera-only rigid flow expected by the
static-scene branch of the reward.

## 5. Split Policy

The split counts are:

| Split | Count | Purpose |
| --- | ---: | --- |
| `development` | 140 | inspect freely and choose candidates |
| `validation` | 28 | evaluate after fixing the candidate/configuration |
| `family_holdout` | 30 | all `twist`; test family transfer later |
| `locked_holdout` | 66 | all variants from scenes 1006 and 1007 |

Non-negotiable rules:

1. Do not inspect, visualize, tune on, or report per-sequence results from
   `locked_holdout` during development.
2. Keep `twist` out of candidate selection. It is the family-generalization
   test.
3. Select map statistics, tail fraction, weights, thresholds, and minimum
   coverage using `development` only.
4. Freeze the chosen candidate before running `validation`.
5. Run `family_holdout` and `locked_holdout` only after the decision rule and
   configuration are fixed.

Reading split counts and IDs to enforce the boundary is allowed. Reading their
images, maps, or scores early is not.

## 6. What Has Already Been Validated

`analysis_report.md` and `analysis_summary.json` record these passing gates:

- requested and achieved projected severity agree;
- deformation severity is temporally monotonic;
- strain is strictly ordered by severity;
- normal change is ordered for curvature-changing families;
- all controls have zero deformation, strain, and deformation mask;
- rigid translation has substantially more object motion than `clean`;
- matched static variants begin pixel-identically;
- all required render modalities are present and finite;
- final masked RGB change is measurable and severity-correlated;
- split files match the manifest;
- held-out families and scenes do not leak into development.

The final deformation mask occupies only about 0.6% to 1.4% of the image. This
is deliberate: a global mean can dilute a real local failure by roughly two
orders of magnitude.

Representative final geometry ranges across severity 1 to 16 px:

| Family | Edge-strain p95 | Normal-change p95 |
| --- | ---: | ---: |
| `bend` | 0.0178 to 0.2928 | 1.65 to 27.33 degrees |
| `bulge` | 0.0359 to 0.4746 | 1.63 to 22.00 degrees |
| `moving_bend` | 0.0167 to 0.2762 | 1.54 to 25.37 degrees |
| `twist` | 0.0100 to 0.2169 | 3.21 to 54.16 degrees |
| `uniform_scale` | 0.0291 to 0.3936 | approximately zero |
| `wall_bend` | 0.0361 to 0.5763 | 0.53 to 11.68 degrees |

The contact sheet is:

```text
artifacts/reward_v3/blenderproc_dataset_v0/distortion_contact_sheet.png
```

## 7. Next Task

The next session should execute Reward v3 Phases 1 and 3A against this dataset.
Phase 2, benchmark generation, is done.

Do not run GRPO. Do not run a training canary. Do not change the default reward
yet.

### Step 1: Preserve and Extend the Existing Export Path

Start from:

```text
scripts/reward_v3/export_maps.py
geoflow/reward_server.py
```

The reward already supports `FastRewardWorker.score_video(...,
export_maps=True)` and exports:

- `epe_norm`
- `depth_rel_err`
- `geo_quality`
- `cos_dist`
- `geo_weights`
- `dino_weights`
- `dyn_mask`
- `noc_mask`
- `flow_valid_patches`
- DA3 confidence when enabled
- adjacent and long-pair scalar results

Do not fork the reward math into a second implementation. Add a dataset driver
around the existing worker and keep map export diagnostic-only.

The current `scripts/reward_v3/export_maps.py` is a small hand-selected probe,
not a dataset evaluator. It hard-codes DL3DV and generated-video paths and must
be generalized or complemented by a focused BlenderProc evaluator.

Also fix this analysis bug when reusing its helper: the script currently takes
the largest values as the "worst" tail for every map. That is correct for error
maps (`epe_norm`, `depth_rel_err`, `cos_dist`) but backwards for
`geo_quality`, where the worst tail is the smallest values.

### Step 2: Baseline the Current Reward

First score only the `development` split with the exact current reward:

- occlusion masking on;
- dynamic masking on;
- long pairs on;
- confidence gating at its current default;
- motion floor off for this diagnostic;
- no spatial-tail modification.

Evaluate source-frame strides 1, 2, 4, and 8. The simplest correct mechanism
is to load `rgb/*.png`, subsample by the requested stride, and pass
`fps=16/stride`. Do not transcode the videos again for this analysis.

Start with a one-scene smoke test, then parallelize one persistent worker per
GPU. Model loading should happen once per process, not once per sequence.
Write results incrementally so interrupted runs resume.

At minimum, store per sequence and stride:

- final `score`;
- `mean_R`, `min_R`, and standard deviation;
- adjacent `r_geo` and `r_dino`;
- long-pair terms;
- mean predicted flow;
- non-occlusion coverage;
- dynamic-mask fraction;
- elapsed time;
- full pair metadata needed to reconstruct temporal curves.

Suggested output contract:

```text
artifacts/reward_v3/blenderproc_reward_eval/
  run_config.json
  scores.jsonl
  summary.json
  report.md
  maps/<sequence_id>/stride-<n>/<pair-id>/
```

Include a schema version and git commit/worktree description in
`run_config.json`.

### Step 3: Compare Reward Maps to Geometry

For every development deformation sequence, compare estimated reward maps
against its matched control and object support.

Report separately:

- inside-target mean error or quality;
- outside-target mean;
- inside/outside gap and ratio;
- high-error tail for error maps;
- low-quality tail for quality maps;
- valid coverage inside and outside;
- fraction of the target removed by `dyn_mask` and `noc_mask`;
- temporal response as deformation grows;
- rank correlation with requested/achieved severity;
- matched deformation-minus-control score gap.

Resize masks with geometry-preserving operations. Pixel maps can use nearest
neighbor masks. For DINO patch maps, area-pool the mask into fractional patch
occupancy and use weighted statistics; do not let a small target disappear
through nearest-neighbor downsampling. Report exact-support and lightly eroded
support separately if boundary effects dominate.

Primary comparisons:

1. `clean` versus each static object deformation.
2. `rigid_translate` versus `moving_bend`.
3. `wall_clean` versus `wall_bend`.

The moving comparison is mandatory. A candidate that catches `moving_bend`
only by penalizing `rigid_translate` is not a geometry improvement.

### Step 4: Run Oracle Ablations

The purpose is to locate the bottleneck, not to build a new production reward.
Implement these as offline diagnostics:

| Ablation | Depth/pose | Optical flow | Meaning |
| --- | --- | --- | --- |
| A | DA3 | WAFT | current estimated pipeline |
| B | Blender GT | WAFT | isolates depth/pose estimation |
| C | DA3 | Blender GT | isolates optical-flow estimation |
| D | Blender GT | Blender GT | upper-bound geometry signal |

For B and D, derive camera-only rigid flow from metric depth, intrinsics, and
camera poses. Do not substitute Blender's full optical flow for rigid flow;
the full flow includes moving and deforming objects. Confirm pose convention,
flow direction, pixel coordinate convention, and occlusion behavior with a
clean sequence before trusting scores.

For dynamic objects, use the exact instance support to measure routing:

- full Blender flow is the observed-flow oracle;
- camera-only flow is the static-background rigid prediction;
- their difference contains rigid object motion plus deformation;
- the `rigid_translate` versus `moving_bend` match separates legitimate rigid
  object motion from shape change.

If full GT still produces no local deformation signal, the formulation is
missing the effect. If full GT sees it but DA3/WAFT does not, the estimators or
their masks are the bottleneck. If current maps see it locally but the scalar
score does not, aggregation is the bottleneck.

A 4D reconstruction or 4D Gaussian Splatting pass is not required for this
decision. The retained mesh, exact animation, calibrated cameras, depth, flow,
and segmentation provide stronger ground truth for this controlled test.
Reconstruction is a later realism/generalization check, not the first oracle.

### Step 5: Decide Before Changing the Reward

Use this decision rule:

1. Existing maps show a stable, localized, monotonic signal but the global
   scalar does not: test the conservative spatial-tail aggregation in
   `REWARD_V3_EXECUTION_PLAN.md` Phase 3A.
2. Oracle maps see deformation but estimated maps do not: improve estimation
   or test the D4RT visibility route in Phase 3B.
3. Neither estimated nor oracle residual maps distinguish deformation from
   matched rigid motion: proceed to fixed-track shape preservation in Phase 4.

Do not combine all three ideas. Advance one mechanism only when the prior,
simpler mechanism fails its gate.

## 8. Spatial-Tail Candidate Gate

If Step 5 selects aggregation, implement it default-off and test only the small
grid already specified:

- tail fraction: 5% and 10%;
- blend weight: 0.1 and 0.2;
- global mean remains the dominant term;
- minimum valid patch/pixel count;
- existing non-occlusion and dynamic coverage floors remain enforced;
- use the lower tail for quality and upper tail for error.

Required evidence before advancing:

- monotonic response across 1, 2, 4, 8, and 16 px;
- reliable separation at 4 px, not only 16 px;
- improvement for static object, moving object, and wall deformation;
- no meaningful penalty increase on `clean`, `rigid_translate`, or
  `wall_clean`;
- no exploitation of low valid coverage;
- result repeats across development scenes and frame strides.

Only after choosing one fixed configuration on development should Claude run
validation and then the two holdouts.

## 9. Required Deliverables

Produce:

1. A resumable BlenderProc dataset scoring script under
   `scripts/reward_v3/`.
2. Focused unit tests for manifest filtering, mask/map alignment, tail
   direction, and matched-control lookup.
3. `scores.jsonl` with per-sequence, per-stride diagnostics.
4. `summary.json` with machine-readable family/severity aggregates.
5. `report.md` answering:
   - Does the current scalar reward rank deformation severity?
   - Do its local maps contain a signal hidden by mean aggregation?
   - Does dynamic masking erase `moving_bend`?
   - Which estimator is the limiting component?
   - Which single next mechanism is justified?
6. A small number of representative overlays from development only.
7. Runtime and peak-memory measurements for planning the holdout run.

Do not dump maps for every pair by default. Persist scalar statistics for all
pairs and raw maps for deterministic representative pairs, failures, and
worst cases. The evaluator should have an explicit full-map debug option.

## 10. Environment and Verification

Reward environment:

```text
/home/janackermann/miniforge3/envs/flow_3d/bin/python
```

Verified local checkpoints:

```text
checkpoints/waft/tar-c-t.pth
third_party/WAFT/depth-anything-ckpts/depth_anything_v2_vits.pth
```

Run reward tests before and after code changes:

```bash
cd /home/janackermann/Code/GeoFlow
/home/janackermann/miniforge3/envs/flow_3d/bin/python -m pytest tests/
```

Run `git diff --check` before handing work back. The worktree already contains
uncommitted and untracked work from this effort. Preserve it and do not reset,
clean, or revert files that Claude did not create.

The old hardware line in `HANDOFF.md` says 2 x H100 and is stale. This machine
currently exposes 8 x H100 80 GB.

## 11. Known Limits

- These are controlled synthetic rooms, not proof of real-video
  generalization.
- The 1 px level is intentionally near the expected detection floor.
- The 16 px level may be visually extreme; it is useful for checking whether a
  method sees the phenomenon at all.
- Object-support masks are small, so patch-level analysis needs fractional
  occupancy rather than careless binary downsampling.
- `uniform_scale` is a required counterexample to normal-only methods.
- `moving_bend` is a required counterexample to methods that treat all
  non-camera motion as invalid.
- `wall_bend` uses a dedicated textured `wall_clean` control; do not compare it
  to the ordinary object `clean`.
- Synthetic success must later be checked against the existing DL3DV probes
  and human-rated generated videos described in `HANDOFF.md`.
- Infinigen Indoors is a later realism stress test. Kubric remains a secondary
  renderer comparison. Neither is the next priority.

## 12. Definition of Done for the Next Session

The next session is done when:

1. Development scoring is complete and reproducible.
2. Current reward maps are quantitatively aligned with dataset geometry.
3. Oracle ablations identify estimator versus aggregation failure.
4. The moving rigid control is included in every relevant conclusion.
5. One next mechanism is selected by evidence.
6. Any candidate remains default-off.
7. No locked holdout content was inspected during selection.
8. Tests and dataset integrity checks pass.
9. No GRPO or training run was started.

