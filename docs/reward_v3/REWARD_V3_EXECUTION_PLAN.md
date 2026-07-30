# Reward v3: Simple Offline Execution Plan

Owner: Claude
Date: 2026-07-27
Status: Ready to execute

## Objective

Find the smallest reward change that detects persistent geometric deformation
without taxing legitimate camera or object motion.

The first question is:

> Do the current DA3 + WAFT + DINO models already produce a local signal on
> deformation that is lost only because the reward spatially averages it?

The answer determines the implementation:

```text
Current local signal exists
    -> add conservative spatial tail aggregation

Current local signal is absent
    -> test a new D4RT visibility signal

D4RT visibility is insufficient
    -> test track-based shape preservation
```

## Hard Scope

- Offline reward analysis only.
- Do not run GRPO.
- Do not start a training canary.
- Do not redesign server scheduling or the HTTP protocol.
- Do not change the default training reward before the diagnostic evidence
  exists.
- Keep every candidate behind a default-off flag.
- Use development assets while iterating; do not inspect the locked holdout.

Operational hardening and future training runs belong in `HANDOFF.md`, not in
this execution plan.

## Phase 1: Determine Whether the Existing Reward Sees Deformation

### Task

Instrument the current reward to export spatial maps for selected frame pairs:

- `epe_norm`: normalized WAFT-versus-rigid-flow disagreement
- `depth_rel_err`: warped-depth disagreement
- `geo_quality`
- DINO cosine-distance map
- `dyn_mask`
- `noc_mask`
- Flow-warp validity
- DA3 confidence, when available

Export both raw arrays and color overlays on the source frame. Include adjacent
pairs and the existing long-range pairs.

Instrumentation must be diagnostic-only and must not alter returned scores.

### Inputs

Start with:

- Confirmed simmering examples:
  - `flow_grpo/generations/videoalign/12.mp4`
  - `flow_grpo/generations/videoalign/18.mp4`
- Matched clean/generated controls from the same sets and prompts
- Real DL3DV camera-motion clips
- Existing static, shuffle, morph, and dynamic-object probes

Use the currently recommended offline configuration:

```text
occlusion masking = on
dynamic masking   = on
motion floor      = irrelevant for spatial-map diagnostics
```

### Output

Create:

```text
artifacts/reward_v3/maps/
    <video>/<pair>/epe_norm.png
    <video>/<pair>/depth_error.png
    <video>/<pair>/geo_quality.png
    <video>/<pair>/dino_distance.png
    <video>/<pair>/dyn_mask.png
    <video>/<pair>/noc_mask.png
    <video>/<pair>/raw_maps.npz
```

Also write `artifacts/reward_v3/phase1_summary.json` with per-map global mean,
worst 5%, worst 10%, spatial variance, valid coverage, and dynamic coverage.

### Decision

Do not implement a new reward term yet.

Proceed to Phase 3A if malformed regions produce a visible, localized response
in at least one current map. Proceed to Phase 3B if the maps remain
indistinguishable from matched clean controls.

Record ambiguous results rather than choosing the preferred branch.

## Phase 2: Build a Graded Deformation Development Benchmark

This phase can run in parallel with Phase 1 and becomes the quantitative test
for every candidate.

### Generate

From clean real clips, generate localized, slowly accumulating deformations at:

```text
1, 2, 4, 8, and 16 px final displacement
```

Include:

1. Static-background bending
2. Local rigid structure gradually changing shape
3. A translating object that also deforms
4. A translating rigid-object control
5. Camera-motion variants using frame strides 1, 2, 4, and 8

Save the exact spatial deformation mask and displacement field for every frame.

### Shortcut Controls

- Pass positive and negative examples through the same interpolation pipeline.
- Include identity, translation, rotation, affine, and camera-consistent warp
  controls.
- Avoid visible crop boundaries.
- Match motion magnitude between deforming and non-deforming controls.
- Keep at least one deformation family out of development for later
  validation.

### Outputs

Create:

```text
artifacts/reward_v3/graded_deformation/
    manifest.json
    videos/
    masks/
    fields/
```

The manifest must record source clip, corruption family, amplitude, motion
stride, random seed, and control/positive label.

## Phase 3A: Test Spatial Tail Aggregation

Run this branch only if Phase 1 or Phase 2 shows that an existing spatial map
contains useful local deformation evidence.

### Candidate

Retain the global mean and add a conservative patch-level lower-tail term:

```text
R_term = (1 - alpha) * mean_quality + alpha * tail_quality
```

where `tail_quality` is the mean of the worst valid `q%` patches.

Test only this small grid:

```text
q     = 5%, 10%
alpha = 0.1, 0.2
```

Compute separate tails for:

- `R_geo` over valid, non-occluded, non-dynamic rigid regions
- `R_dino` over all valid, non-occluded regions

Requirements:

- Aggregate at patch level, not individual pixels.
- Erode validity masks by one patch around depth and occlusion boundaries.
- Require a minimum valid-patch count.
- Preserve the existing coverage floors.
- Never replace the global mean with the tail.

### Mandatory Probe

Add a corrupted-dynamic-object probe:

```text
textured patch translates through the scene
    + its internal shape/content gradually deforms
```

Compare it against the same patch translating rigidly. This tests whether the
DINO tail catches deformation that the dynamic mask removes from `R_geo`.

### Advance Criteria

A spatial-tail candidate advances only if:

- Sensitivity is monotonic across graded deformation amplitudes.
- It improves detection at 4 px or below relative to the current mean.
- It improves or clearly separates the confirmed simmering examples.
- It does not penalize the rigid translating-object control.
- The final combined reward does not materially worsen the real-motion slope.
- Shuffle, morph, and static corruption gaps remain within the predeclared
  non-inferiority tolerance.

If no setting passes, discard spatial CVaR rather than expanding the sweep.

## Phase 3B: Test Occlusion-Corrected D4RT Visibility

Run this branch if current spatial maps do not expose the target deformation,
or if Phase 3A fails.

### Candidate

Use D4RT's existing track visibility/confidence signal:

```text
unexplained invisible
    = predicted invisible
      AND projected inside the frame
      AND not geometrically occluded
```

Implement geometric occlusion using D4RT's own depth and a z-buffer test.

### Required Safeguards

- Out-of-frame tracks are not errors.
- Geometrically occluded tracks are not errors.
- Low total track coverage is penalized, not ignored.
- Report raw invisibility, corrected invisibility, and coverage separately.
- Do not combine this term with the reward until the standalone diagnostic
  passes.

### Advance Criteria

The visibility term advances only if:

- It retains separation on the known simmering and morph examples.
- Z-buffer correction removes or substantially reduces the false response on
  clean real camera motion.
- It remains low on rigid moving-object controls.
- Tracker collapse cannot improve the score.

If corrected invisibility remains dominated by camera motion, stop this branch.

## Phase 4: Track-Based Shape Preservation, Only If Needed

Do not start this phase merely because it is mathematically attractive.

### Substrate Gate

First test whether D4RT 3D tracks respond to the graded benchmark. Stop if the
track geometry cannot reliably expose an 8 px deformation under stride-4
camera motion. Shipping still requires useful sensitivity at 4 px or below.

### Fixed Same-Surface Graph

Construct graph edges once in a reference frame. Edge eligibility must be
independent of the deformation score.

Short edges may connect points only when they pass fixed reference-frame tests:

- Small 3D distance
- No strong depth discontinuity
- Sufficient appearance/DINO affinity
- No strong image boundary between endpoints

Never create edges across:

- Foreground/background boundaries
- Separate objects
- Strong depth discontinuities

Use short local edges for all eligible surfaces. Add medium-range chords only
inside regions independently classified as static or rigid. Do not use
medium-range chords across articulated parts.

### Statistic

For fixed edge `(i, j)`:

```text
r_ij(t) = log((d_ij(t) + eps) / (d_ij(t_ref) + eps))
e_ij    = MAD_t(r_ij(t))
```

Maintain two diagnostics:

```text
local/nonuniform deformation = centered edge variation
common-mode size variation   = median edge change over time
```

Estimate common scale from high-confidence static background edges when
possible. Do not silently normalize away uniform object growth. If static
anchors are unavailable, mark common-mode variation as ambiguous.

### Advance Criteria

- Detects graded local deformation monotonically
- Detects 4 px deformation at the shipping gate
- Does not penalize independently moving rigid objects
- Does not connect separate objects through medium-range chords
- Raw term and final weighted reward remain within motion-bias tolerances
- Coverage loss cannot improve the score

If the tracker smooths away deformation or motion noise dominates, drop this
term.

## Phase 5: Optional Supporting Ablations

Only run these after the earlier branches report results.

### Surface Normals

Test only when DA3 depth maps visibly contain deformation that the depth-error
mean misses.

- Separate weighted term
- Smooth depth before differentiation
- Rotate source normals into the target camera frame
- Erode depth and occlusion boundaries
- Compare depth-only versus depth-plus-normal sensitivity at equal motion bias

Drop normals unless they add measurable sensitivity.

### Foveated Crops and Learned Detector

Defer both. They add substantial complexity and reward-hacking surface. Reopen
only if spatial aggregation, corrected visibility, and track shape all fail.

## Evaluation Table

Every candidate report must contain:

| Candidate | Min detected px | Confirmed failures | Rigid moving control | Motion slope | Shuffle gap | Morph gap | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current reward | | | | | | | |
| Spatial CVaR | | | | | | | |
| Corrected visibility | | | | | | | |
| Track shape | | | | | | | |
| Normals | | | | | | | |

Report confidence intervals where sample counts permit. Do not select a
candidate from a single exemplar.

## Execution Rules

1. Execute phases in order and honor every stop condition.
2. Commit reusable diagnostic scripts and tests; do not rely on an ephemeral
   scratchpad for accepted experiments.
3. Keep generated videos and large arrays under `artifacts/reward_v3/`, not in
   git.
4. Add focused CPU tests for aggregation, masks, coverage floors, and synthetic
   warp generation.
5. Run the existing test suite after every reward-code change.
6. Do not inspect the locked holdout until one final candidate configuration
   has been selected on development/validation assets.
7. Do not modify reward weights during a holdout evaluation.
8. A valid outcome is that no candidate improves the current reward.

## Required Deliverables

Claude should leave:

- Reusable scripts for map export and graded deformation generation
- Focused unit tests
- Per-phase JSON results
- Visual overlays for qualitative inspection
- A concise `REWARD_V3_RESULTS.md`
- A final recommendation for the smallest supported reward change
- No GRPO run and no training-side configuration changes

## Definition of Done

This task is complete when the evidence answers:

1. Does the current reward already see deformation locally?
2. If yes, does conservative spatial aggregation recover it safely?
3. If no, does corrected D4RT visibility provide a clean signal?
4. If visibility is insufficient, are 3D tracks sensitive enough for a
   same-surface shape term?
5. What is the simplest candidate that improves deformation detection without
   introducing a measurable motion tax?

Do not declare Reward v3 complete merely because a proposed term was
implemented. Completion requires the comparison table and a supported
recommendation.
