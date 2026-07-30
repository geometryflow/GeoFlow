# Reward V3 dynamic geometry backbone bakeoff

Date: 2026-07-30

## Question

Can a geometry backbone trained for dynamic scenes make GeCo's static-region
structure score insensitive to a moving object while retaining sensitivity to
real static deformation?

## Tested backbones

- `page4d_nomask`: PAGE-4D's recommended non-mask checkpoint.
- `page4d_mask`: PAGE-4D's mask-trained checkpoint. No oracle mask is supplied
  to the model at inference.
- `da3_large`: Depth Anything 3 Large 1.1.
- `monst3r_global_100`: MonST3R pair predictions followed by its dynamic-aware
  global alignment for 100 iterations.
- `monst3r_global_300`: the same path with the official 300 iterations.

MonST3R global alignment uses the authors' SEA-RAFT checkpoint, self-estimated
motion masks, a six-frame complete graph, shared focal length, and no SAM2
refinement.

## Frozen protocol

Mixed-scene ceiling:

- 35 development videos: clean, correct rigid translation, and moving bend at
  1/2/4/8/16 px across five scenes.
- Frames 0/20/39/40/60/79 and pairs 0->40, 20->60, 39->79.
- The existing UFM correspondences, GeCo occlusion logic, confidence filtering,
  and temporal aggregation are unchanged.
- Rendered target-instance masks exclude both correspondence endpoints. This is
  an oracle routing ceiling, so learned motion-mask errors cannot explain a
  failure.

Static-signal control:

- 20 development videos: matched clean plus static bend at 1/4/16 px across the
  same five scenes.
- Each backbone is normalized by its own median absolute deformation margin.
- Positive margins and within-scene severity Spearman correlation guard against
  a backbone appearing robust merely because it is insensitive.

## Results

Lower nuisance ratios are better. `1x` means that the nuisance is as large as
the backbone's own static deformation signal. The prior target was `0.25x`.

| Backbone / cue | Rigid / static | Moving / static | 4 px / static | Positive margins | Severity rho | Geometry time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PAGE-4D non-mask / structure | 6.98x | 2.07x | 2.91x | 53% | 0.40 | 0.19 s |
| PAGE-4D non-mask / centered | 5.98x | 1.81x | 2.08x | 53% | 0.20 | 0.19 s |
| PAGE-4D mask-trained / structure | 1.69x | 1.14x | 0.81x | 67% | 0.80 | 0.19 s |
| PAGE-4D mask-trained / centered | 1.73x | 0.64x | 0.54x | 67% | 0.80 | 0.19 s |
| DA3 Large / structure | 1.36x | 0.56x | 0.38x | 53% | 0.20 | 0.17 s |
| DA3 Large / centered | 1.61x | 0.74x | 0.65x | 40% | 0.20 | 0.17 s |
| MonST3R 100 / structure | **1.01x** | **0.32x** | **0.25x** | 80% | **1.00** | 5.81 s |
| MonST3R 100 / centered | 1.25x | 0.38x | 0.34x | 80% | 0.80 | 5.81 s |
| MonST3R 300 / structure | 1.37x | **0.31x** | 0.27x | **100%** | **1.00** | 9.42 s |
| MonST3R 300 / centered | **1.01x** | 0.36x | 0.29x | **100%** | **1.00** | 9.42 s |

Times cover warmed six-frame geometry inference and exclude model loading and
GeCo/UFM scoring.

## Interpretation

1. MonST3R is materially better for moving-object scenes. Its moving-background
   nuisance is about one third of its static deformation signal, while it keeps
   strong static sensitivity and ranking.
2. The PAGE-4D mask-trained checkpoint is substantially better than its
   recommended non-mask checkpoint, but still misses the target.
3. DA3's low moving nuisance is not trustworthy as a reward improvement. Static
   margins have weak ranking and are positive for only 40-53% of cases.
4. More MonST3R optimization improves static ranking but does not solve the
   clean-to-rigid background shift. The remaining problem is geometry
   recalibration when a correctly moving rigid object is introduced.
5. No tested backbone passes the full invariance requirement. Oracle object
   masks do not isolate a feed-forward or jointly inferred global geometry
   prediction after the prediction has already been contaminated.

## Recommendation

Keep the simple clip-level routing:

- Globally static clip: current VGGT/GeCo static scorer.
- Mixed clip, static-region candidate: MonST3R global geometry, preferably the
  100-step uncentered score for moving-object tolerance or the 300-step centered
  score for the strongest static ranking.
- Mixed clip, dynamic region: keep the existing motion-mask plus dynamic
  formulation.

Do not promote MonST3R to the final reward yet. First test a simple robust
background pose/depth calibration or an explicit mixed-video nuisance
normalization. The next gate is reducing the rigid ratio from about `1x` toward
`0.25x` without weakening the static ladder.

## Reproduction

Geometry:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
CUDA_VISIBLE_DEVICES=0 \
/home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/geometry_backbone_bake.py \
  --backbone monst3r_global_100 --protocol mixed
```

Scoring and report:

```bash
CUDA_VISIBLE_DEVICES=0 \
/home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/geometry_backbone_eval.py \
  --backbone monst3r_global_100 --protocol mixed

/home/janackermann/miniforge3/envs/flow_3d/bin/python \
  scripts/reward_v3/geometry_backbone_report.py
```

Machine-readable results:

- `artifacts/reward_v3/geometry_backbone_eval/geometry_backbone_bakeoff.json`
- `artifacts/reward_v3/geometry_backbone_eval/geometry_backbone_bakeoff.md`
