# Reward V3 dynamic-backbone handoff for Claude

Date: 2026-07-30

## Executive summary

We are building a geometric-consistency reward in three stages:

1. Globally static scenes.
2. Scenes containing correctly moving rigid objects.
3. Non-rigid motion and deformation.

Static-only scoring is not the current blocker. The difficult case is scoring
the static background of a mixed scene. Masking the moving object after a
global geometry model has run is insufficient because the object can already
have changed the model's estimated cameras and background depths.

We tested alternative geometry backbones under an oracle moving-object mask:

- PAGE-4D, recommended non-mask checkpoint.
- PAGE-4D, mask-trained checkpoint.
- Depth Anything 3 Large 1.1.
- MonST3R with its dynamic-aware global optimizer at 100 and 300 iterations.

MonST3R is clearly the best dynamic-scene backbone. It reduces moving-object
contamination to roughly one third of its own static-deformation signal and
preserves excellent static severity ranking. It does **not** fully solve the
problem: adding a correctly moving rigid object still shifts the inferred
background geometry by about one full static-deformation margin.

The next priority is therefore **not another backbone search**. Test a simple
robust background calibration on cached MonST3R geometry:

1. Refit pairwise relative camera pose with static UFM correspondences and PnP.
2. Fit one robust target-depth scale per pair.
3. Test each correction alone and together.

Do this with rendered oracle masks first. Only run GMOS-S after an oracle
variant passes.

## Ground truth established by the bakeoff

The frozen development protocol contains:

- 35 mixed videos:
  - clean;
  - correct rigid translation;
  - moving bend at 1/2/4/8/16 px;
  - five scenes.
- 20 static-signal controls:
  - matched clean;
  - static bend at 1/4/16 px;
  - the same five scenes.
- Frames: 0/20/39/40/60/79.
- Pairs: 0->40, 20->60, 39->79.
- Existing UFM correspondences, GeCo confidence filtering, occlusion logic,
  validity logic, and median temporal aggregation.
- Rendered target-instance masks at both correspondence endpoints.

The mixed test is an oracle routing ceiling. Learned mask errors cannot explain
its failures.

Each candidate is normalized by its **own** static deformation margin. This
prevents an insensitive backbone from looking robust merely because all of its
scores are flat.

## Results

Lower nuisance ratios are better. `1x` means the nuisance is as large as that
backbone's median static-deformation signal. The target is `0.25x`.

| Backbone / cue | Rigid / static | Moving / static | 4 px / static | Positive static margins | Severity rho |
| --- | ---: | ---: | ---: | ---: | ---: |
| PAGE-4D non-mask / structure | 6.98x | 2.07x | 2.91x | 53% | 0.40 |
| PAGE-4D mask-trained / centered | 1.73x | 0.64x | 0.54x | 67% | 0.80 |
| DA3 Large / structure | 1.36x | 0.56x | 0.38x | 53% | 0.20 |
| MonST3R 100 / structure | **1.01x** | **0.32x** | **0.25x** | 80% | **1.00** |
| MonST3R 300 / centered | **1.01x** | 0.36x | 0.29x | **100%** | **1.00** |

Interpretation:

- MonST3R genuinely handles moving objects better.
- PAGE-4D's mask-trained checkpoint improves substantially over its recommended
  checkpoint, but remains inadequate.
- DA3's low nuisance is mostly insensitivity: its static ranking is weak.
- Increasing MonST3R from 100 to 300 iterations improves static ranking, but
  does not remove the clean-to-rigid shift.
- No tested backbone passes the full invariance requirement.

The complete report is:

- `REWARD_V3_DYNAMIC_BACKBONE_RESULTS.md`
- `artifacts/reward_v3/geometry_backbone_eval/geometry_backbone_bakeoff.json`
- `artifacts/reward_v3/geometry_backbone_eval/geometry_backbone_bakeoff.md`

## Current architectural recommendation

Keep clip-level routing simple:

- Globally static clip:
  - use the current VGGT/GeCo static scorer.
- Mixed clip, static-region candidate:
  - use MonST3R global geometry;
  - 100-step uncentered currently has the best moving-object tolerance;
  - 300-step centered currently has the strongest static reliability.
- Mixed clip, dynamic region:
  - keep the existing motion-mask plus dynamic deformation formulation.

MonST3R is a candidate backend, not yet a final reward component. Its rigid
nuisance must be reduced without weakening the static ladder.

## Code and cached artifacts

New reusable code:

- `scripts/reward_v3/geometry_backbone_bake.py`
  - adapters for PAGE-4D, DA3, and MonST3R;
  - outputs a common depth/camera/confidence schema.
- `scripts/reward_v3/geometry_backbone_eval.py`
  - loads baked geometry;
  - runs the existing GeCo mixed and static protocols unchanged.
- `scripts/reward_v3/geometry_backbone_report.py`
  - computes candidate-specific static margins and nuisance ratios.
- `tests/test_geometry_backbone_bakeoff.py`
  - tests geometry resizing/intrinsic scaling and report calculations.

Geometry caches:

```text
artifacts/reward_v3/geometry_backbones/
  page4d_nomask/{mixed,static_probe}/
  page4d_mask/{mixed,static_probe}/
  da3_large/{mixed,static_probe}/
  monst3r_global_100/{mixed,static_probe}/
  monst3r_global_300/{mixed,static_probe}/
```

Every candidate has exactly 35 mixed and 20 static-probe archives. Do not rerun
the backbones for the next experiment.

MonST3R's required SEA-RAFT checkpoint is installed at:

```text
third_party/monst3r/third_party/RAFT/models/
  Tartan-C-T-TSKH-spring540x960-M.pth
```

The full repository test suite passes: `118 passed`.

## Next experiment: robust background calibration

Create:

```text
scripts/reward_v3/geometry_background_calibration_eval.py
scripts/reward_v3/geometry_background_calibration_report.py
tests/test_geometry_background_calibration.py
```

Use only cached `monst3r_global_100` and `monst3r_global_300` predictions.

### Shared pair support

For each frozen pair:

1. Load UFM flow and covisibility exactly as the current scorer does.
2. Load rendered source and target dynamic masks.
3. Keep correspondences only when:
   - source is static;
   - the UFM target endpoint is static;
   - UFM says covisible;
   - source depth and confidence are valid;
   - both image coordinates are finite and in bounds.
4. Subsample deterministically on a spatial grid to avoid dense regions
   dominating calibration.

Do not change the final GeCo validity or aggregation rules. Calibration changes
the geometry supplied to the existing structure calculation, not its scoring
formula.

### Variant A: robust depth scale

After projecting source depth into the target camera:

1. Sample target depth at valid projected static pixels.
2. Estimate one multiplicative target-depth scale:

```text
log(scale) = median(log(Z_projected) - log(D_target_sampled))
```

3. Clamp scale to a conservative interval such as `[0.5, 2.0]`.
4. Rescale target depth and run the unchanged structure score.

This removes one global scale recalibration while preserving local spatial
deformation. Do not fit a spatial warp or per-region scale.

### Variant B: static-correspondence PnP

Use source predicted depth to backproject static UFM correspondences:

```text
X_source = D_source * inverse(K_source) * pixel_source
pixel_target = pixel_source + UFM_flow
```

Estimate the source-camera to target-camera transform with:

```python
cv2.solvePnPRansac(
    objectPoints=X_source,
    imagePoints=pixel_target,
    cameraMatrix=K_target,
    distCoeffs=None,
    flags=cv2.SOLVEPNP_EPNP,
)
```

Suggested initial settings:

- at most 5,000 spatially distributed correspondences;
- reprojection threshold: 2 px;
- iterations: 1,000;
- confidence: 0.999;
- require at least 100 inliers and 20% inlier fraction;
- optionally refine accepted solutions with `solvePnPRefineLM`.

For relative pose `X_target = R_rel X_source + t_rel`, update the target
world-to-camera pose from source pose `[R_s | t_s]`:

```text
R_target = R_rel * R_s
t_target = R_rel * t_s + t_rel
```

If PnP fails its inlier checks, record the failure and fall back to the original
MonST3R pose. Do not silently drop the video.

### Variant C: PnP plus depth scale

Apply the PnP correction first, then estimate the single target-depth scale
under the corrected pose.

Evaluate these four variants:

```text
raw
depth_scale
static_pnp
static_pnp_depth_scale
```

Report both uncentered and centered structure, but prefer an uncentered solution
when performance is comparable because its interpretation is cleaner.

## Acceptance criteria

The primary oracle-mask gate:

- median absolute rigid nuisance / static margin <= `0.25`;
- median absolute moving nuisance / static margin <= `0.25`;
- median 4 px moving nuisance / 4 px static margin <= `0.25`;
- median retained valid fraction >= `0.95`;
- static positive-margin fraction >= `0.80`;
- median static severity rho >= `0.80`.

Also report:

- PnP success rate;
- median PnP inlier count and fraction;
- fitted depth-scale distribution;
- per-scene results so one scene cannot hide a degeneracy;
- elapsed calibration time.

Do not tune against validation scenes. Continue using only the five development
scenes.

## Decision rules

1. If `depth_scale` passes:
   - prefer it; it is the simplest correction.
2. If only `static_pnp` passes:
   - use PnP and keep raw MonST3R depths.
3. If only the combined variant passes:
   - retain it provisionally and verify that both corrections contribute in the
     ablation.
4. If none pass:
   - stop adding geometry backbones;
   - reconsider the mixed-static score as a relative/control-normalized signal
     instead of demanding absolute invariance from globally inferred geometry.
5. Only after an oracle variant passes:
   - replace rendered masks with GMOS-S;
   - rerun the same frozen gate without changing thresholds.

## Important cautions

- The PAGE checkpoint called `page4d_mask` is mask-trained; it does not consume
  our rendered mask at inference.
- The fixed oracle routing happens after geometry inference. It cannot undo
  global camera/depth contamination.
- PnP may be poorly conditioned if all retained points lie on one plane. Keep
  floor and wall support when possible, track failures, and avoid inventing a
  complex optimizer before testing the simple method.
- Do not use the same result scale across backbones. Always normalize nuisance
  by that candidate's matched static margin.
- Do not promote a low-nuisance model unless static margins and rank correlation
  remain healthy.
- MonST3R parallel runs need bounded CPU threading:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
```

Unbounded multi-GPU runs oversubscribe the host CPU while the GPUs sit idle.

## Reproduction references

Regenerate the current aggregate report:

```bash
/home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/geometry_backbone_report.py
```

Run tests:

```bash
/home/janackermann/miniforge3/envs/flow_3d/bin/python \
  -m pytest tests/ -q
```

Expected result:

```text
118 passed
```
