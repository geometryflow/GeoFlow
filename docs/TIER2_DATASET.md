# Tier 2 structural-persistence dataset

## Purpose

The original synthetic benchmark is an exact test of smooth, fixed-topology
deformation. Human ratings also reject failures that have no valid dense
vertex correspondence: parts merge or disappear, repeated objects lose
identity, articulated parts change dimensions, and depth ordering breaks.

Tier 2 tests whether a consistency method recognizes those broader failures
without rewarding a frozen scene or penalizing legitimate camera and object
motion.

## Contract

The dataset contains six procedural families:

| Family | Rated-video analogue | Persistence contract |
|---|---|---|
| `facade_topology` | Model-house windows changing count and width | Openings retain count, size, and placement |
| `repeat_drift` | Products, benches, and turbines losing identity | Repeated instances retain geometry and spacing |
| `layout_rewrite` | Gallery paintings appearing, growing, or moving | Scene elements retain identity and placement |
| `articulation_drift` | Turbine blades changing while rotating | Rigid parts retain dimensions and attachment |
| `object_pop` | Objects disappearing in an unobstructed view | Visible instances persist through time |
| `occlusion_violation` | Objects leaking through foreground structure | Depth order and occlusion remain physically valid |

For every scene and family there is one control and three corruption levels.
The control and corruptions share their scene seed, camera, materials,
lighting, and legitimate motion. Their first RGB frames match within one
8-bit level. Scene seeds vary colors, object dimensions and spacing, and
camera offset.

## Label semantics

Tier 2 does not reinterpret topology or identity events as deformation.

`structural_gt.npz` records exact procedural event timing, affected component
names/IDs, instance segmentation, and visible event support. For each matched
pair, `pair_gt.npz` unions the affected support from the clean and corrupt
render. This labels both newly occupied pixels and expected pixels from which
an object disappeared.

The labels answer:

> Where and when did the known scene-persistence contract become invalid?

They do not claim pixel correspondence across a split, merge, disappearance,
or depth-order violation.

## Splits

The default eight-scene render uses:

- five development scenes;
- one validation scene;
- two locked scene holdouts;
- `occlusion_violation` as a family holdout outside locked scenes.

Controls follow their family's split so matched pairs never cross a boundary.

## Commands

```bash
tools/blenderproc/dataset/generate_tier2.sh \
  --output-root artifacts/reward_v3/blenderproc_tier2_v0 \
  --scene-count 8 \
  --frames 80 --width 832 --height 480 --samples 16 \
  --workers-per-gpu 4

tools/blenderproc/dataset/analyze_tier2.sh \
  artifacts/reward_v3/blenderproc_tier2_v0
```

Generation is resumable. `--workers-per-gpu` controls isolated serial Blender
processes per GPU. Four workers use roughly 15 GB on the tested 80 GB H100s;
use one worker on smaller cards.

## Browser inspector

Start the read-only matched-pair viewer:

```bash
tools/blenderproc/dataset/review_tier2.sh --port 7861
```

For a remote machine, forward its loopback port from your local terminal:

```bash
ssh -N -L 7861:127.0.0.1:7861 <user>@<host>
```

Then open `http://localhost:7861`. The inspector provides synchronized
control/corruption playback, scene/family/severity filters, A/B flicker,
frame stepping, and exact event-mask, silhouette-change, and RGB-difference
diagnostics.

## Acceptance gates

The analyzer verifies:

1. Every corruption has the correct matched control.
2. Pair initial RGB frames match within one 8-bit level.
3. All declared events and pair masks are nonempty.
4. Visual change, event area, and silhouette-change area are strictly ordered
   by severity within every scene and family.
5. Controls contain no structural event.
6. RGB, metric depth, normals, instance segmentation, forward/backward flow,
   camera matrices, videos, and Blender scenes are complete and finite.
7. Family and locked-scene holdouts do not leak.

Passing Tier 2 demonstrates controlled sensitivity to these six persistence
failures. It remains a procedural benchmark and does not replace blinded
evaluation on real generated videos.

## Rendered v0

The full dataset was rendered and validated on 2026-07-29 at:

```text
artifacts/reward_v3/blenderproc_tier2_v0
```

It contains 192 80-frame sequences at 832x480, including 144 matched
corruption pairs across eight scene seeds. The split counts are 100
development, 20 validation, 24 family holdout, and 48 locked holdout.
`occlusion_violation` is the held-out family. The complete artifact occupies
approximately 66 GB.

The exhaustive analyzer passed with zero failures. Across families, peak event
support ranges from 0.72% to 11.13% of the frame, while the intentionally
subtle articulation ladder begins at 0.03% silhouette change. See the
generated `analysis_report.md`, `structural_contact_sheet.png`, and
`event_mask_contact_sheet.png` for quantitative and visual results.
