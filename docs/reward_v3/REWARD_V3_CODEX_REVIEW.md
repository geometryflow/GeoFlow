# Codex Review: GeoFlow Reward v3 Plan

Date: 2026-07-27
Reviewed document: `REWARD_V3_PLAN.md`
Review basis: current `reward_server.py`, `HANDOFF.md`, test suite, probe
harness, rating artifacts, and the empirical results recorded in the repository.

## Overall Assessment

Overall rating: **7/10**.

The plan correctly identifies persistent deformation as an important residual
failure class and treats motion neutrality and reward hacking as first-class
constraints. The central direction, whole-trajectory shape consistency, is
strong. However, several guarantees are overstated, some proposed measurements
are circular, and the implementation order should change before work begins.

Component ratings:

| Area | Rating |
|---|---:|
| Problem diagnosis | 9/10 |
| Awareness of reward hacking | 9/10 |
| Mathematical proposal quality | 7/10 |
| Validation design | 7/10 |
| Implementation readiness | 6/10 |
| Current prioritization | 6/10 |

Recommendation: approve for revision, not implementation as written.

## Findings

### 1. P3 is not guaranteed to be motion-neutral in practice

The statement that camera-invariant pairwise distances make a motion tax
impossible is true only with perfect 3D tracks. D4RT depth, visibility, and
tracking errors can increase with camera displacement, occlusion, and motion
blur. That estimator bias can recreate the motion penalty the plan is intended
to avoid.

P3 must pass the same real-video stride sweep as the current reward before it
can be described as camera-motion-neutral.

### 2. Clustering by distance stability is circular

The proposed method clusters tracks into locally rigid groups according to
pairwise distance stability and then penalizes instability inside those
clusters. A deforming object can consequently be explained away by splitting
into smaller stable clusters.

The graph or clusters should be fixed independently of the quantity being
scored. Possible sources include:

- Reference-frame spatial proximity
- Persistent appearance affinity
- Instance segmentation
- Semantic affinity

A simple fixed-edge statistic is:

```text
e_ij = MAD_t(log((d_ij(t) + eps) / (d_ij(t_ref) + eps)))
```

Short local edges detect stretching. Selected medium-range edges are also
needed because an approximately isometric surface can bend while preserving
very local distances.

If a Procrustes formulation is used, segments must also be fixed independently.
Fitting a new decomposition from the same residual being scored has the same
circularity problem.

### 3. The validation protocol risks repeated-test overfitting

The three DL3DV scenes, existing corruption recipes, and human ratings have
already influenced several design decisions. Continuing to tune and accept
terms on the same assets can overfit the benchmark rather than improve the
reward.

The validation plan should distinguish:

- A development probe set used during implementation
- A locked holdout set containing unseen scenes and corruption parameters
- Prompt/video-grouped validation for human judgments
- Primary acceptance metrics and secondary diagnostics
- Non-inferiority tolerances with bootstrap confidence intervals

"No regression on any axis" is not statistically defined. Small measured
changes on three scenes should not automatically reject a proposal. Each axis
needs a tolerance and uncertainty estimate.

### 4. The canary should not precede operational hardening

The plan says the canary run should proceed immediately because the current
configuration is validated and ready. `HANDOFF.md` identifies unresolved
operational issues that can independently corrupt GRPO training:

- A failed video receives `score=-1.0`, producing incorrect relative
  advantages inside a group.
- The client retry count is effectively unbounded for a training run.
- Synchronous insertion into bounded worker queues can block the async server.
- The request `fps` value is accepted but unused by the server.

These should be fixed before the canary. The exact canary configuration should
also be recorded explicitly because occlusion masking, dynamic masking, and the
motion floor are currently opt-in flags rather than server defaults.

### 5. Surface normals contain limited independent information

P1 derives normals from the same DA3 depth already used by the depth-warp
residual. Normal disagreement can emphasize local depth residuals, but it
cannot recover deformation that DA3 itself smooths away. It amplifies depth
noise and discontinuity errors alongside genuine deformations.

P1 remains a reasonable inexpensive ablation, but its expected value is lower
than the plan suggests. If tested:

- Keep it as a separately weighted term rather than multiplying another factor
  into `geo_quality`.
- Smooth depth before differentiation.
- Erode masks around depth discontinuities and occlusion boundaries.
- Rotate source normals into the target camera frame before comparison.
- Evaluate motion slope and resolution dependence explicitly.

### 6. P2 conflicts with dynamic masking

Computing a worst-region statistic after masks are applied is correct for the
existing rigid-background term, but coherent deformation can produce the same
flow-versus-rigid residual blob that the dynamic mask removes from `R_geo`.
The region of interest may disappear before percentile aggregation sees it.

A cleaner design is to route regions:

```text
Static regions  -> existing rigid geometry reward
Dynamic regions -> object-centric shape or track consistency
```

For the existing term, use a post-mask blended CVaR or trimmed worst-patch
mean, not a replacement for the global mean. For a deformation term, inspect
persistent dynamic regions explicitly instead of discarding them.

The spatial statistic needs:

- Patch-level rather than pixel-level aggregation
- A minimum valid-patch count
- Coverage-aware normalization
- A blend with the mean score
- Tests on legitimate thin structures and depth boundaries

P2 addresses spatial dilution but not trajectory blindness by itself.

### 7. The strongest existing D4RT observation is under-prioritized

The recorded D4RT probe found:

- Unexplained visibility collapse separated confirmed simmering examples.
- Raw 3D track wander was nearly flat across examples.
- Real camera motion also caused apparent invisibility because genuine
  occlusion was not removed.

The plan should add a P3a for occlusion-aware unexplained invisibility. Use
D4RT's depth and a z-buffer visibility test to distinguish true occlusion from
tracker disappearance. This has more evidence on the target failure class than
the proposed isometry statistic and was previously estimated as a smaller
experiment.

The isometry branch should proceed only after a graded synthetic sensitivity
test demonstrates that the chosen tracker exposes the relevant deformation
instead of smoothing it away.

### 8. P5 needs stronger shortcut controls

A synthetic-deformation detector can learn interpolation blur, TPS boundaries,
resampling aliases, or crossfade signatures instead of deformation.

Required controls include:

- Apply the same resampling pipeline to positive and negative examples.
- Include identity, rigid, affine, and camera-consistent warped controls.
- Match motion distributions between positive and negative samples.
- Hold out entire corruption families, not just individual videos.
- Evaluate on untouched generated failures.
- Include both appearance-preserving deformation and appearance corruption.

The synthetic generator is still high-value and should be built early, but
detection performance on its own generated distribution is not sufficient
evidence for shipping a learned reward.

### 9. P4's crop selection may miss the target failures

If the current reward cannot see simmering, selecting crops using its largest
DINO or EPE residual may never select the simmering region. Persistent dynamic
regions and randomized crops improve coverage, but the selection mechanism
remains a potential reward-hacking surface.

The estimated `+30%` runtime should be measured rather than assumed. Four crops
can require multiple source and warped DINO evaluations, and crop-level depth
inference changes estimator statistics and camera intrinsics.

P4 should remain conditional on cheaper track or spatial methods failing.

### 10. Motion calibration and uncertainty down-weighting can be exploited

Subtracting an expected score-versus-motion curve can overcorrect, reward
excessive motion, and encode the content distribution of the calibration set.
It should remain an evaluation ablation unless a canary demonstrates residual
motion bias that cannot be fixed more directly.

Likewise, automatically down-weighting backbone disagreement may let a policy
seek out inputs where estimators become uncertain. Uncertainty should not
silently produce a better or neutral reward. It needs explicit skip semantics,
coverage handling, or a calibrated pessimistic treatment.

### 11. Human-label calibration requires grouped validation

The nominal judgment count overstates the effective number of independent
examples because videos, prompts, and model families recur across pairs.
Confirmed anti-motion labels are particularly scarce.

If reward weights are calibrated from ratings:

- Use grouped cross-validation by prompt and video.
- Constrain weights to be non-negative and strongly regularized.
- Retain the probe and anti-hacking metrics as independent constraints.
- Do not optimize human pairwise accuracy alone.
- Report uncertainty over fitted weights and held-out accuracy.

## Recommended Sequence

1. Operationally harden the server and freeze a reproducible v2 baseline
   configuration.
2. Build the graded synthetic-deformation generator and a locked holdout probe
   suite.
3. Prototype P2 as a blended patch-level CVaR term, with separate handling for
   static and dynamic regions.
4. Test occlusion-aware D4RT visibility collapse.
5. Run the D4RT isometry sensitivity gate on known synthetic amplitudes.
6. If the gate passes, implement a fixed-neighborhood track deformation term.
7. Treat surface normals as a supporting ablation rather than the primary bet.
8. Consider P4 and the learned P5 detector after invariant-based terms have
   been measured.
9. Run the canary with the operationally hardened server and an explicitly
   recorded configuration.

## Simplest Promising v3

Recent dynamic pointmap and 4D tracking systems suggest that GeoFlow may not
need a complete dynamic SLAM implementation. The smallest principled
experiment is:

```text
Sparse persistent 3D tracks
        |
Fixed reference-frame neighbor graph
        |
Temporal local and medium-range edge-length variation
        |
Visibility/coverage floor
        |
Deformation term
```

This avoids semantic classes and explicit object trajectories. It allows
camera motion and rigid object motion by construction at the level of exact
geometry. In practice, motion neutrality must still be measured because the
track estimator can be motion-dependent.

The experiment should stop early if either condition fails:

1. It cannot detect graded synthetic deformations near the human-visible
   amplitude.
2. Its score develops a material negative slope on the real-video motion
   sweep.

## Requested Response from the Plan Owner

For each finding above, respond with:

| Field | Required content |
|---|---|
| Position | Agree, partially agree, or disagree |
| Reasoning | Mathematical or systems argument |
| Existing evidence | Results already available in the repository or scratch experiments |
| Missing evidence | What remains unknown |
| Decision | Change, retain, defer, or reject |
| Plan edit | Exact modification to `REWARD_V3_PLAN.md` |

For disagreements that cannot be resolved analytically, define the smallest
experiment that would resolve them, including:

- Inputs
- Baselines
- Metric
- Acceptance threshold
- Non-inferiority constraints
- Stopping condition
- Estimated runtime

The revised plan should finish with:

1. A reordered implementation sequence
2. A locked validation protocol
3. An explicit canary configuration
4. A list of decisions requiring Jan's judgment
5. A list of ideas rejected or deferred, with reasons
