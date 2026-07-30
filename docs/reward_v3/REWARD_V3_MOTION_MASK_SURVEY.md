# Reward v3: motion-mask method survey

Date: 2026-07-29

## Decision

There are now better candidates than another hand-built SLAM pipeline.

Run a frozen development bakeoff in this order:

1. **GMOS-S**, using its probability output, at the released temporal scale
   and at one predeclared long-baseline scale.
2. **GeoMotion**, using raw probabilities before SAM2 and the released
   32-frame context.
3. **Easi3R with the MonST3R backbone**, using its mask-only path, with and
   without SAM2 refinement.

If GMOS-S localizes the target but its support flickers, run full **GMOS** to
obtain per-object, propagated masks. If all three miss the small target, test
**VGGT4D** and **Segment Any Motion** before designing a new model.

Do not alter the RAFT-strain verifier during this comparison. The current
problem is support estimation, and changing the verifier at the same time
would make the result uninterpretable.

## Scope

This is complete by practical method family, not an attempt to list every
historical video-object-segmentation paper.

The desired output is a class-agnostic support mask for independently moving
content. It must:

- separate object motion from camera motion and parallax;
- retain objects occupying only `0.6-1.4%` of the frame;
- detect slow motion that was invisible to an 8-frame MonST3R comparison but
  visible over 40 frames;
- avoid room edges and depth discontinuities;
- remain stable enough that the downstream statistic is comparable across
  perturbation severity;
- expose probabilities where possible;
- run on the available H100s;
- have a usable license for the intended deployment.

A motion mask does **not** decide whether motion is rigid or deforming. It
only provides support. The unchanged verifier must still compare
`moving_bend` against its matched `rigid_translate` control.

## Candidate map

| Family | Method | Discovers motion? | Output | Temporal cue | Practical status |
| --- | --- | --- | --- | --- | --- |
| Learned 3D-aware MOS | [GMOS / GMOS-S](https://github.com/Jyxarthur/gmos) | Yes | Object masks or binary probabilities | Five frames over a local window | **First priority** |
| Learned 4D-aware MOS | [GeoMotion](https://github.com/zjutcvg/GeoMotion) | Yes | Binary probabilities, optional SAM2 mask | 32-frame sequence plus RAFT | **First priority** |
| Track-based MOS | [Segment Any Motion](https://github.com/nnanhuang/SegAnyMo) | Yes | Per-object SAM2 masks | Long-range TAPIR tracks | Strong but expensive |
| Flow-based MOS | [FlowSAM](https://github.com/Jyxarthur/flowsam) | Yes | Per-object masks | RAFT at gaps `1,-1,2,-2` | Useful short-range control |
| Attention-derived geometry | [Easi3R](https://github.com/Inception3D/Easi3R) | Yes | Attention mask, optional SAM2 mask | Multi-frame DUSt3R/MonST3R attention | **First priority**, research-only |
| Attention-derived geometry | [VGGT4D](https://github.com/3DAgentWorld/VGGT4D) | Yes | Refined binary masks | Global attention over a sequence | Promising, immature release |
| Learned geometry head | [DAS3R](https://github.com/kai422/DAS3R) | Yes | Binary dynamic masks | MonST3R features plus RAFT | Lower priority |
| Learned dynamic geometry | [MonST3R](https://github.com/Junyi42/monst3r) | Yes | Flow-minus-static-flow mask | Pairwise geometry and RAFT | Already tested |
| Iterative zero-shot | [RoMo](https://github.com/google-deepmind/romo) | Yes | SAM2-refined binary masks | Flow, epipolar geometry, iteration | Already tested |
| Deep visual SLAM | [MegaSaM](https://github.com/mega-sam/mega-sam) | Internally | Motion probability maps | SLAM, depth, flow, bundle adjustment | Too indirect for first pass |
| Dynamic-camera pipeline | [MONA](https://arxiv.org/abs/2501.13183) | Yes | SAM masks | Flow, point tracks, detector boxes | No official code; detector-biased |
| Zero-shot model fusion | [Huang et al.](https://arxiv.org/abs/2405.01723) | Yes | Dense masks | Tracks, flow, depth, proposals | No official code |
| Flow-trained object model | OCLR / ABR | Yes | Object masks | Flow plus appearance refinement | Superseded by newer released models |
| Geometry checkpoint mask | PAGE-4D | Intended | Per-pixel dynamic score | Internal geometry features | Already tested; near-constant |
| Existing GeoFlow heuristic | `compute_dynamic_mask` | Yes | Binary residual blobs | RAFT minus rigid flow | Existing lightweight baseline |
| Mask propagation | SAM2, DEVA, Cutie | **No** | Tracked/refined masks | Appearance memory | Refiners only |
| Point tracking | TAPIR, CoTracker, BootsTAPIR | **No** | Sparse trajectories | Long-range correspondence | Evidence or prompts only |
| Semantic dynamic SLAM | YOLO/Mask R-CNN dynamic classes | Partly | Class masks | Appearance and category priors | Reject as primary method |

## What the leading methods actually buy us

### 1. GMOS-S and GMOS

GMOS is the cleanest match to the problem as currently formulated. It fuses
features from a frozen Pi3 geometric encoder and a frozen SAM2 encoder, then
predicts moving-object masks and motion states directly from RGB. The full
model propagates per-object proposals with SAM2. GMOS-S removes the object
queries and propagation and emits one foreground/background probability map
per frame.

Why it should be first:

- it is explicitly trained to separate independent motion from camera motion;
- it consumes raw RGB without precomputed flow or tracks;
- it exposes binary probabilities in GMOS-S;
- it supports instantaneous motion masks instead of assuming an object is
  moving throughout the sequence;
- the official code, checkpoints, and inference entry points are released;
- the repository is Apache-2.0 and tested with CUDA 12.4.

The paper reports `0.26 s/frame` for GMOS-S and `0.38 s/frame` for GMOS,
compared with `1.79 s/frame` for FlowSAM and `4.06 s/frame` for Segment Any
Motion in its measurement setup.

Main risk: its geometric bottleneck is only `64 x 64`. The authors explicitly
report missed small moving objects under clutter and occlusion. That is
directly relevant to our `0.6-1.4%` target, so benchmark performance cannot
substitute for our test.

Temporal test:

- released scale: five frames spanning about `0.5 s`;
- long-baseline scale: the same five-frame model sampled across the frozen
  40-frame interval.

This is one scale ablation motivated by an observed failure, not a temporal
hyperparameter sweep.

### 2. GeoMotion

GeoMotion fuses latent Pi3 features, predicted camera features, and RAFT flow,
then decodes one motion probability map per frame with a feed-forward
attention stack. SAM2 is an optional boundary refinement rather than the
source of motion discovery.

Why it is a strong second candidate:

- released inference accepts a 32-frame sequence;
- it exposes a dense probability before thresholding;
- its longer context is better matched to our slow target than adjacent flow;
- it explicitly combines camera-aware geometry with dense local motion;
- official checkpoints and code are available under MIT.

Main risks:

- it is trained on human/object datasets whose targets are generally larger
  and more salient than ours;
- the released demo uses a low `0.1` threshold, so raw probability quality
  must be reported;
- it depends on Pi3, RAFT, and optionally SAM2, despite its feed-forward
  presentation;
- the code was tested on a CUDA 12.8 RTX 5090 setup, so H100 setup needs a
  pinned compatible environment.

### 3. Easi3R

Easi3R is the simplest genuinely different hypothesis. It does not train a
new motion network. It extracts dynamic evidence from DUSt3R/MonST3R
cross-attention, thresholds it automatically with Otsu, and can refine the
result with SAM2. Its official mask-only path sets reconstruction iterations
to zero.

Why it remains worth testing:

- it can reuse the MonST3R backbone that already has useful target recall;
- attention aggregation may suppress the depth-boundary contamination that
  damaged the direct residual mask;
- it has an explicit mask-only path and accepts up to 65 frames;
- no task-specific training is required.

Main risks:

- published performance is below the newest learned MOS models;
- it remains a multi-stage geometry pipeline;
- Otsu thresholding can erase a tiny component when background responses
  dominate;
- Easi3R and its MonST3R dependency are CC BY-NC-SA 4.0.

### 4. Segment Any Motion

Segment Any Motion labels long-range TAPIR tracks as dynamic using learned
trajectory, depth, and DINO features, then prompts SAM2 to densify and group
them. This is conceptually well matched to slow or occluded motion.

It is a fallback rather than the first run because its official preprocessing
uses Depth Anything, BootsTAPIR, DINOv2, and SAM2 and is documented as taking
roughly ten minutes for a sample. The later GMOS paper reports it at
`4.06 s/frame`. Its semantic branch may help mask boundaries while also
creating a risk that a tiny synthetic object is ignored as unimportant.

### 5. FlowSAM

FlowSAM is a useful learned short-range baseline. It adapts SAM to take flow
as input or as a prompt and releases checkpoints under Apache-2.0.

Its default inputs use RAFT at gaps `1,-1,2,-2`. The paper itself reports that
multiple gaps help slow motion, but those released gaps are far shorter than
the 40-frame interval needed by our existing MonST3R result. It should be run
only after the geometry-aware candidates, or as evidence that ordinary
flow-trained MOS also misses this stress case.

### 6. VGGT4D, DAS3R, and MegaSaM

VGGT4D is attractive because it is training-free, mines dynamics from VGGT
global attention, emits refined masks, and is MIT licensed. The release is
currently only one commit and still lists code, evaluation, and long-sequence
work as TODOs. Treat it as an experimental fourth method.

DAS3R has a trained dynamic predictor and official checkpoint, but its mask
head exists primarily to remove dynamic content for static Gaussian
reconstruction. Published comparisons place it below Easi3R and newer MOS
models. Its known false positive mode at strong depth variation resembles our
current failure.

MegaSaM learns motion probabilities for robust camera and depth estimation,
but the released interface is a full SLAM/depth pipeline rather than a
standalone mask predictor. Extracting its internal weights would cost more
engineering than testing models whose public API already returns masks.

## What is not a motion detector

SAM2, DEVA, and Cutie propagate or refine an object after receiving a mask,
point, or proposal. They cannot recover a moving object that the discovery
stage never seeds. They are valuable only in an ablation of:

`motion proposal -> object mask refinement/propagation`.

Likewise, TAPIR and CoTracker provide trajectories, not moving/static labels.
A custom trajectory-residual classifier plus SAM2 remains a reasonable simple
fallback, but Segment Any Motion already tests a learned version of that
idea.

Unsupervised VOS models are also not automatically valid substitutes. Many
segment the most salient or potentially movable object even when it is
static. That behavior would contaminate the rigid-motion support problem and
inflate false positives on clean scenes.

## Existing local evidence

| Method | Local result | Decision |
| --- | --- | --- |
| MonST3R residual mask, 40-frame | Median precision `41.8%`, recall `75.1%`, IoU `32.8%` | Useful proposal, unstable support |
| MonST3R residual mask, 8-frame | Median precision, recall, IoU all `0` | Short context fails |
| MonST3R support + RAFT strain | `40%` detection at 4 px versus `100%` with rendered support | Mask quality breaks verifier |
| RoMo official all-frame run | Empty masks on all six tested families | Released sampling fails |
| RoMo stride-8 run | High recall, support precision `6.7-20.6%` | Boundary/parallax contamination |
| PAGE-4D checkpoint mask | Near-constant, no useful contrast | Closed |
| GeoFlow residual mask | Improved old reward agreement | Keep as lightweight baseline |

These results establish that high recall alone is insufficient. The rigid
control score is larger than the deformation margin, so false-positive
support can reverse the ranking.

## Frozen bakeoff

### Inputs

Use development scenes `scene-001000` through `scene-001002`. Keep validation
and `locked_holdout` unopened.

Evaluate:

- `clean`;
- `rigid_translate`;
- `moving_bend` at `1, 4, 16 px`;
- `bend` at `1, 4, 16 px` as a non-translating motion check;
- `wall_clean` and `wall_bend` as background/parallax controls.

Use the existing frozen pair set:

- `(0,40)`;
- `(20,60)`;
- `(39,79)`.

### Outputs to preserve

For every method, save:

- the raw probability or score map before refinement;
- the released-threshold binary mask;
- the refined/propagated mask, when provided;
- exact input frame IDs and resize transforms;
- checkpoint hashes, source revision, command, runtime, and peak GPU memory.

### Mask metrics

Report separately:

- threshold-free pixel AUPRC where probabilities exist;
- precision, recall, IoU, and boundary F at the released threshold;
- target-level discovery recall: any component overlaps the target;
- predicted dynamic area;
- false-positive area on clean and rigid background;
- temporal mask IoU after warping by rendered flow;
- support consistency across `rigid_translate` and matched `moving_bend`.

Do not select a winner on benchmark DAVIS numbers. Select it on this support
problem.

### Downstream metrics

Feed each mask into the unchanged direct RAFT-strain verifier and report:

- moving-deformation detection rate overall;
- detection rate at `4 px`;
- severity Spearman rho;
- median `rigid_translate` penalty;
- margin from matched `rigid_translate` to `moving_bend`.

The rendered-support result remains the ceiling. The current MonST3R result
remains the baseline.

### Threshold policy

1. Run the released threshold first.
2. Report AUPRC before thresholding.
3. If the released threshold fails while AUPRC is useful, fit one threshold
   on the development scenes only.
4. Freeze that threshold before opening validation.

There is no per-family, per-scene, or per-severity threshold.

### Advancement gate

A candidate advances only if it satisfies all of:

- target recall at least `90%` on `rigid_translate` and `moving_bend`;
- median support precision at least `60%`;
- clean-scene false-positive area at most `1%`;
- at least `80%` downstream detection at `4 px`;
- non-negative severity ordering, with target `rho >= 0.5`;
- no larger median rigid penalty than the existing MonST3R-support result;
- deterministic completion on all development inputs.

Runtime is reported as a tradeoff rather than silently ignored. A model that
passes accuracy but is too expensive should first be reduced to sparse anchor
inference before it is considered for a training reward.

## Recommended implementation order

1. Add one common adapter contract:
   `frames -> {probability, binary_mask, metadata}`.
2. Add one shared evaluator that reuses the dense rendered support and
   existing RAFT-strain report code.
3. Install and pin GMOS in an isolated environment; run GMOS-S default and
   long-baseline sampling.
4. If GMOS-S has adequate target recall, test full GMOS propagation only to
   measure support stability.
5. Install GeoMotion in a separate environment and run raw plus SAM2 outputs.
6. Run Easi3R mask-only with the MonST3R backbone already used locally.
7. Stop when one candidate passes the advancement gate.
8. Run VGGT4D and Segment Any Motion only if the first three fail for
   complementary reasons.

No GRPO run belongs in this stage.

## Bottom line

The mask problem has become easier to test because the field now exposes
direct probability maps instead of requiring us to reverse-engineer a SLAM
system. **GMOS-S is the best first experiment**, **GeoMotion is the best
long-context learned comparison**, and **Easi3R is the best simple,
training-free comparison**.

The likely failure remains small-object recall. If all three fail on the
`0.6-1.4%` target, the conclusion should be that this synthetic case exceeds
current generic motion-mask resolution. The next design would then be a
small, explicit long-baseline proposal plus SAM2, rather than another large
end-to-end reward redesign.
