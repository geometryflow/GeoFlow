# Scene v2 data generation: findings and changes

Date: 2026-07-30. Trigger: Jan's review of the v0 clips ("hard to tell
whether it's bending or we are moving into the scene") and the request
for a closed, textured, low-noise room.

## CRITICAL FINDING: every v0 image is rendered 180-degrees rotated

The stored v0 intrinsics have NEGATIVE fx and fy (-272.3): all v0 RGB
frames (and pixel-aligned GT) are 180-degree rotated relative to an
upright view — floor at the top, objects hanging. All GT is
self-consistent in that convention (which is why every EPE-0 check
passed), and the abstract void scene made it invisible to human review.

Root cause: the `set_intrinsics_from_blender_params(lens=42.0)` path of
the geoflow-blenderproc image writes a negative-focal convention. Using
explicit `set_intrinsics_from_K_matrix` with a positive K writes upright
images (verified empirically; camera pose was always upright, and an
in-plane pi roll under positive K re-inverts, confirming the mechanism).

Implications:
- All ESTIMATOR results on this benchmark (DA3, WAFT, RAFT, UFM/GeCo,
  MonST3R, PAGE-4D, all bakeoffs and the calibration study) were computed
  on upside-down rooms — out-of-distribution for monocular priors
  (gravity, floors, ceiling lighting). Estimator error levels are
  plausibly pessimistic; relative comparisons may still hold but absolute
  noise floors should be re-measured on upright data.
- GT-input results are unaffected (self-consistent convention).
- The frozen v0 dataset stays untouched (contract); the fix applies to
  scene-version 2 rendering only.

Also fixed: v0's effective horizontal FOV was ~113 degrees (f=272 px at
832 width) — far wider than typical generated video. v2 uses 62 degrees.

## v2 scene changes (render_variant.py --scene-version 2)

- Closed room: floor, ceiling, 4 walls enclosing the same frozen camera
  trajectory — no visible void anywhere.
- Procedural textures (object-coordinate driven, no UVs) on every
  surface: brick floor, per-wall noise/voronoi/brick with per-scene
  randomized scales/tints, textured ceiling; texture anchors flow/depth
  and makes deformation visible through texture motion.
- Target object gets a high-contrast voronoi material (deformation was
  previously visible only via silhouette).
- Support table under the target spanning the translate range (the v0
  object floated in mid-air — invisible against the void).
- 7 randomized clutter boxes along the walls (parallax/scale anchors).
- Three area lights; even illumination without dark corners.
- Rendering: adaptive sampling with --samples 128 --noise-threshold 0.01
  --denoiser intel (v0: 16 spp, threshold 0.05, no denoiser). Cost:
  ~148 s vs 95 s per 80-frame sequence — 1.5x for a large noise drop.
- Geometry families, severity calibration, GT capture, camera trajectory
  and animation timing are byte-identical code paths — v2 sequences stay
  structurally comparable to v0. `--scene-version 1` reproduces v0
  exactly.

## Preview artifacts

`artifacts/reward_v3/scene_v2_preview/sequences/` — scene-001000 clean /
rigid_translate / bend@4px / moving_bend@8px, viewable in the clip
browser's top section (http://localhost:8791).

## Open decisions before rendering benchmark v1

1. Re-verify the analyzer gates (EPE-0 conversion, severity calibration)
   on v2 sequences, in the positive-K convention.
2. Re-measure estimator noise floors on upright v2 data — the
   whole-frame estimator conclusions (bakeoff ratios, calibration
   verdict) should be spot-checked before being carried over.
3. Family design for v1: add generation-artifact-mimicking families
   (temporally incoherent wobble/morph) alongside the smooth physical
   bends, per the perceptibility discussion.

## Verification (2026-07-30, scene-001000 previews)

GT self-consistency in the positive-K convention, using the UNCHANGED v0
loaders (gt_formulation_study), all four preview sequences:
- pose+depth rigid flow vs stored forward flow, static pixels: median
  EPE 0.0001-0.0007 px (p95 <= 0.001 px) at horizons 1 and 40;
- depth reprojection 0->40: median rel err 0.00000, 98.8% within 2%
  (remainder = occlusion);
- forward/backward cycle: 0.0000 px median;
- oracle instance mask hugs the deformed+translated target exactly
  (frame-60 overlay check);
- severity calibration exact (achieved p90 = 4.000 / 8.000 px).
The downstream pipelines therefore work on v2 without modification.

Render noise, measured properly (GT-flow-warped consecutive-frame
photometric residual on depth-valid, low-gradient static pixels — the
tile metric was texture-confounded):
- v0 clean: median 0.51, p90 1.77 (/255)
- v2 clean: median 0.21, p90 0.52 -> 2.4x lower median, 3.4x lower tail.

ESTIMATORS ON UPRIGHT DATA (the consequential result; matched clean
sequence, scene-001000):
- RAFT-Large direct k=40 EPE median: v0 2.44 px -> v2 0.30 px (8x).
- DA3-Large depth median rel err (scale-aligned): 1.10% -> 0.27% (4x).

Implication: much of what the v0 studies treated as the estimator noise
floor was dataset pathology (rotation + texturelessness + void + render
noise). At ~0.3 px long-horizon flow error, pairwise deformation
increments of 0.6-1.2 px (severity 1-2) are no longer below the flow
noise floor. The formulation-vs-estimator-vs-localization decomposition
should be re-derived on upright v1 data before any further reward
conclusions are drawn from v0.
