# GeoFlow Reward — Handoff Instructions

Audience: the next Claude session (Opus 4.8) working with Jan on the GeoFlow
reward. This documents where the reward-improvement effort stands
(2026-07-03), how to validate any change, and exactly what remains to finish
the task. Read this before touching `geoflow/reward_server.py`.

## 1. What this reward is and why it was reworked

`geoflow/reward_server.py` is the **only reward** used to GRPO-train video
generation models (client: `geo_remote_score` in `geoflow/rewards.py`, trained
from `~/Code/flow_grpo`). It scores per-frame-pair consistency with three
frozen models per GPU worker: DA3 (depth+pose), WAFT (optical flow), DINOv2
(features): `R = ½·R_geo + ½·R_dino`.

An empirical audit (DL3DV real-video probes + 120 generated videos from
`~/Code/flow_grpo/generations`) found and fixed, in commit `0dccd55`:

1. **R_dino warp-direction bug** — the source was backward-warped by the
   forward flow, doubling misalignment; R_dino was effectively a motion
   penalty (old reward ranked real videos below 80/100 generated ones and
   correlated ρ≈−0.8 with motion). Fixed: warp the *target*, compare to
   *source* features.
2. **Occlusion masking** (`--use-occlusion-masking`, fwd-bwd WAFT) with a
   coverage floor `noc_floor=0.3` — without the floor, masking *forgives*
   shuffled/garbage videos (their flow is inconsistent everywhere).
3. **Long-range pairs** (t, t+8, stride 4) — drift ("simmering") detectors.
   Warped by DA3 rigid flow, DINO gated to patches with rigid flow < 4 px
   (`long_pair_max_flow`; DA3 warp fidelity degrades with baseline — ungated,
   long pairs re-penalize motion at slope −0.32), neutral DINO when no
   trustworthy patches, geo weight 0.25 (`long_pair_geo_weight`; long-range
   geo is estimator noise ~−0.05).
4. **Aggregation**: `score = 0.7·mean(all pairs) + 0.3·min(adjacent pairs)`.
   The server returns `score`; `mean_R` is kept for diagnostics. Min over
   *adjacent only* — a long-pair min would re-penalize fast motion.
5. **Motion floor plumbing** (`--motion-floor-px`, default 0=off) and a
   `mean_flow_px` diagnostic in every result.

Current validated numbers (avg over 3 DL3DV scenes / 120 generated videos):
real−shuffle gap +0.325, real−morph +0.263, real−static −0.095, motion slope
−0.146, real-video motion correlation ≈ 0, 42/100 generated videos above the
real-video mean (was 80/100 originally).

## 2. Known limits — do not re-litigate without new data

- **Static video is an optimum of any consistency reward** (Jan agrees; this
  is inherent). The counterweight for training is the motion floor, not more
  reward surgery. Calibration measured: vanilla_wan `mean_flow_px` quartiles
  0.9 / 2.6 / 10.8, real footage 4.9 → **start with `--motion-floor-px 1.5`**.
- **Simmering exemplars** (`flow_grpo/generations/videoalign/12.mp4`,
  `18.mp4` — objects morph at near-zero motion) are penalized in absolute
  terms but still do NOT sink within their set: their 1 s drift signal
  (DINO ≈ −0.08) sits inside the noise band of long-range feature change on
  ordinary videos. Fixing this needs longer horizons (t, t+24+) or better
  features — a research item, not a knob.
- The min-blend slightly favors low-variance (slow) clips; `min_weight` is
  the knob if training shows it matters.
- Flicker/photometric noise is invisible to this reward (by design; geometry
  reward). The external "threed"/"epipolar" metrics in flow_grpo correlate
  0.98 with the OLD buggy reward — they share its motion bias; do not treat
  them as ground truth.
- The `epipolar`-tuned checkpoint in flow_grpo shows motion collapse
  (2.5× less motion than base Wan) — trained on the *epipolar* reward, not
  ours, but it demonstrates the failure mode GRPO will find.

## 3. Environment (this machine)

- 2× H100. Conda env **`flow_3d`**
  (`/home/janackermann/miniforge3/envs/flow_3d/bin/python`) has everything;
  `geoflow` is an editable install of this repo. No pytest/torch in base.
- WAFT checkpoint: `checkpoints/waft/tar-c-t.pth` (from Google Drive id
  `1CxzBQx0iSg6AyIgt6MF0ROlF_cAeZLPC` via gdown). WAFT also needs
  `third_party/WAFT/depth-anything-ckpts/depth_anything_v2_vits.pth`
  (HF `depth-anything/Depth-Anything-V2-Small`). DA3 + DINOv2 auto-download.
- Real probe videos: `/home/janackermann/Data/DL3DV-10K-Benchmark/<hash>/nerfstudio/images_4/`.
- Generated videos: `/home/janackermann/Code/flow_grpo/generations/` — the
  numeric sets (`vanilla_wan`, `epipolar`, `met3r_lora`, `videoalign`;
  `<i>.mp4`, 81 frames @16 fps) share prompts, index-aligned with
  `/home/janackermann/Code/flow_grpo/dataset/threed/eval_test.txt`
  (239 prompts; `read().splitlines()`, the file has no trailing newline).
- Tests: `flow_3d python -m pytest tests/` — 21 tests, all must pass.
- Git push may fail: Jan's SSH agent/key (`~/.ssh/id_github`) needs setup.

## 4. The validation loop — run this for EVERY reward change

Never judge a reward change by reasoning alone; both harnesses are cheap:

1. **DL3DV probes** (~3 min): real vs static/shuffle/flicker/noise/
   dynamic-object/morph orderings + motion sweep (stride 1/2/4/8 on real
   footage = pure-bias measurement, since real video is guaranteed
   consistent).
   ```
   CUDA_VISIBLE_DEVICES=0 PROBE_OCC=1 PROBE_SKIP_DINO_DIR=1 \
     PROBE_OUT=out.json flow_3d-python scripts/eval/reward_probes.py
   ```
2. **120 generated videos** (~4 min): 20 each from gt_processed +5 model
   sets. The scoring script lived in the (ephemeral) session scratchpad as
   `score_generated.py` — if gone, it is ~100 lines: load mp4, stride 2,
   cap 41 frames, PNG-encode, `FastRewardWorker.score_video`, save
   score/mean_R/motion-proxy per video. Key metrics: how many generated
   videos beat the real-video mean; ρ(score, motion) per set (should be ≈0
   on gt_processed); within-set percentile of videoalign/12+18 (simmering).
3. Watch for regressions on ALL of: real−static, real−shuffle, real−morph,
   motion slope, real-vs-generated ordering. Improvements on one axis
   routinely regress another (occlusion masking forgave shuffle until the
   coverage floor; long pairs re-penalized motion until low-flow gating).

## 5. Remaining work, in priority order

**2026-07-28 (late) status update.** D1 dense pairwise GT derived and
six-gate-validated at anchors 0/20/39 (schema v2; documented 3px
boundary-band exclusion on the endpoint gate). The predeclared Q1
label-independent region experiment (REWARD_V3_RESULTS.md sections
13-14) ran once and FAILED 0/5 families (control FPR 15/15 at z>=3;
AUPRC 1.2-2.5x prevalence vs the 5x gate). Hand-crafted localization is
CLOSED per the predeclared rule. Next: U3 scene-grouped low-capacity
ranker (Q2 signal+nuisance channels) on the D1 labels, reusing
artifacts/reward_v3/region_experiment features; F7 blinded real-video
labeling session remains the open Jan-item.


### 5a. Pairwise-accuracy eval against Jan's ratings — ROUND 1 DONE (2026-07-14)

Jan rated all 165 pairs (`eval_data/ratings.jsonl`): 106 ties, 57 decisive,
self-consistency 12/15 (80%). Results:

- Raw pairwise accuracy on decisive pairs: **old 82.5%, new 73.7%** — but
  the control "always pick the slower video" ALSO scores 82.5%. Jan picked
  the slower video in 47/57 decisive pairs. On the 10 anti-motion pairs
  (Jan picked the faster video), old = 30% (below chance), new = 40%.
  → Human data confirms the old reward is a motion meter; the raw
  old-vs-new comparison is confounded and NOT evidence the old reward is
  better.
- Margin calibration (new reward): |score gap| 3.2× larger on decisive
  pairs than ties; 90% accuracy above-median margin, 57% below. Small
  margins → small GRPO advantages, so close-pair errors matter less.
- **Methodological lesson: cross-model same-prompt pairs cannot separate
  consistency from motion** — the model pool confounds them.

ROUND 2 DONE (same-model same-prompt different-seed pairs; manifest
`eval_data/rating_pairs_round2.json`, ratings
`eval_data/ratings_round2.jsonl`; `make-pairs-within` subcommand committed;
flicker convention on screen — pure flicker = tie). 165 judgments:
58 decisive, 102 ties, self-consistency 14/15 (93%).

Results (58 decisive pairs; ±~12% CI — NONE of the config differences are
statistically significant at this n, McNemar checked):
- old 74.1% | new full score 65.5% | new mean_R alone 72.4%
- "pick slower" baseline 65.5% — even within-model, Jan's picks lean
  slower, and old's residual edge again tracks small motion differences
  (3 of 4 old-over-new discordant pairs are picked-slower pairs).
- Aggregation ablation: adding long pairs 72.4→67.2, adding min-blend
  72.4→63.8, both 65.5. Human agreement on typical seed pairs mildly
  prefers plain adjacent mean_R; not significant.
- Margin calibration holds: |score gap| ~3× larger on decisive than ties;
  76% accuracy above-median margin.

Baseline rewards vs Jan's ratings (2026-07-14): epipolar and met3r were
scored on all 556 rated videos. Round 1 (motion-confounded): epipolar
80.7%, met3r 80.7% — matching the pick-slower baseline (82.5%), like the
old geo reward. Round 2 (motion-matched): epipolar 68.4%, met3r 67.2% —
both BELOW geo mean_R (72.4%). Motion diagnosis: rho(met3r, motion) =
-0.90, rho(epipolar, motion) = -0.82 (vs geo score -0.69); on round-1
anti-motion pairs epipolar 2/10, met3r 1/10 (geo new 4/10). Conclusion:
both baselines are largely motion meters — met3r the most extreme — which
retroactively explains the motion collapse of the epipolar-trained
checkpoint. Scoring script: scratchpad `score_baselines.py`.

DECISION (2026-07-14): keep the committed training config (long pairs +
min-blend). Rationale: the human eval samples the *current* rollout
distribution, but the min/long machinery exists to resist corruption-style
videos (morphs, local glitches) that appear under optimization pressure —
the probe suite validates that directly. The core fixed reward is at
parity with old in the motion-matched regime (72.4 vs 74.1, n.s.) while
being immune to the freeze exploit (round-1 anti-motion pairs: old 30%,
below chance). WATCH ITEM for the canary run: if trained samples show no
morph/glitch pressure, consider min_weight 0.3→0.1 and/or long pairs off —
human data mildly favors that direction on typical pairs.
Scoring script: scratchpad `score_rated.py` (rebuildable from
`score_generated.py` pattern; supports SHARD/NSHARD env for 2-GPU runs,
fps-adaptive stride for 8fps CogVideoX videos).

### Round 3 (2026-07-16): geo-hard prompts, Wan 1.3B within-model — best round yet

50 geometry-stress prompts (eval_data/geo_hard_prompts.txt) mined from
rounds 1-2 decisive pairs; 5 seeds each via scripts/inference/
sample_videos.py; set `wan_geo_hard`. Jan rated 165 pairs: 59 decisive
(36% — same rate as round 2, prompts did not raise decisiveness),
self-consistency 15/15 (100%). Accuracy: new mean_R 84.7% (best of all
rounds), old 81.4%, new full score 81.4%, r_geo alone 84.7%, r_dino 72.9%,
pick-slower 83.1% (motion still correlates with quality on these prompts —
but now largely causal: seeds that move more warp more). Anti-motion
pairs: old 2/10, new 5/10 — the old reward still inverts where motion and
quality disagree. 97% accuracy above-median margin. Cumulative over 174
decisive pairs (3 rounds): old 79.3%, new mean_R 77.6%, new full score
73.6% — old and new-mean_R statistically tied overall; new wins where
motion is controlled or contradicts quality. min-blend+long consistently
costs a few points vs mean_R on human agreement (watch item stands).
Also generated (2026-07-15/16): `wan14b_geo_hard` (240p, round-4 manifest,
unrated) and `wan14b_geo_hard_480p` (overnight full-res, round-5) — same
prompts, enables cross-scale and res-sensitivity checks.

### Rounds 4-5 (2026-07-27): 14B within-model — the frontier gets harder

Jan rated both 14B sets (240p round 4: 43 decisive, self-cons 93%;
480p round 5: 37 decisive, self-cons 100%). Videos scored with old +
current (occ+dyn) configs, plus round-3 1.3B rescored with the current
config for a clean scale comparison. Findings:
- 14B fails less: 37-43 decisive pairs vs 59 for 1.3B on the same
  geo-hard prompts. Reward confirms scale helps: same-config score
  1.3B -0.133 -> 14B-480p -0.120, 14B better on 28/49 prompts.
- Reward accuracy DROPS on 14B pairs: new score 64.9-67.4%, old
  67.4-70.3% (n=37-43, CI ±15%; all n.s. vs each other). And the
  margin-accuracy gradient VANISHES (above-median-margin accuracy
  63-68% vs 76-97% in rounds 1-3): near the quality frontier the
  reward's confident calls are no longer reliably right. Training
  implication: signal quality degrades as the policy improves — expect
  diminishing GRPO returns late in training; the canary should track
  margin distributions over time.
- Resolution matters to the reward: the SAME model at 240p scores
  -0.145 vs -0.120 at 480p — estimator degradation. Never compare
  reward scores across resolutions; score at training resolution.
- Half-res rating methodology: decisive rate and reward accuracy
  roughly match full-res, but the motion-baseline structure differs
  (pick-slower 72% at 240p vs 57% at 480p). Usable in a pinch for
  within-model eval; prefer full-res.

### Final five-round predictor table (2026-07-27) — "is ours best?"

All 254 decisive pairs, all predictors (baselines extended to rounds 3-5):
raw agreement is SATURATED — met3r 76.8%, old 76.0%, epipolar 73.9%,
current mean_R 74.0%, current score 72.4%, pick-slower 73.2%; every
pairwise McNemar n.s. The human eval cannot rank predictors on agreement
because in-distribution consistency and slowness are entangled (even a
stopwatch scores 73%).
Where predictors separate — the 68 anti-motion pairs (Jan picked the
faster video): current score 47% (~neutral), epipolar 43%, met3r 35%,
old 32% (met3r/old significantly inverted, z<-2.5). Plus the probe suite
(corruption gaps, real-footage motion-neutrality) where only ours is
validated. CONCLUSION: as a passive quality metric everything ties; as a
TRAINING reward ours is the only candidate that is not a motion meter in
disguise — the property that decides GRPO collapse (cf. the
epipolar-trained checkpoint). Raw agreement is the wrong headline metric;
do not re-litigate from that number alone.

### Anti-motion re-rating (2026-07-27, Jan's test-retest) — labels were half-soft; reward partially rehabilitated

Jan blind-re-rated the 68 anti-motion pairs + 32 camouflage controls
(manifest eval_data/rating_pairs_rerate.json, ratings
eval_data/ratings_rerate.jsonl; provenance in pair["orig"]). Results:
- Label reliability: ties are GOLD (14/14 reproduced). Decisive picks at
  the quality frontier are ~half soft: anti-motion 28/68 confirmed,
  38 dissolved to tie, 2 reversed; decisive controls similar (9/18).
  Same-session swapped-dup consistency (93-100%) measures something much
  stronger than day-scale test-retest on hard pairs.
- The reward's margins PREDICTED dissolution: dissolved pairs had median
  margin 0.026 (inside the tie band; 20/38 below 0.03) vs confirmed
  0.046. Where the reward said "too close to call", Jan's second viewing
  agreed. The instrument was partly better than the labels.
- On the 28 CONFIRMED anti-motion pairs: current score 16/28 (57%),
  epipolar 17/28, old 13/28 (46%), met3r 11/28 (39%) — ours above
  chance, met3r/old still at/below; n too small for significance.
- Of the 11 "confident inversions", only 4 survive (6 dissolved, 1
  flipped TO the reward). The "disjoint perceptual failure modes"
  concern shrinks accordingly — real but ~4 exemplars, not 11.
- IMPLICATION for earlier numbers: rounds 4-5 accuracy (65-70%) and the
  margin-gradient collapse were measured against ~50%-soft labels and
  therefore UNDERSTATE the reward at the frontier. Future eval rounds
  on strong models should use test-retest-confirmed labels (rate twice,
  keep stable pairs) before drawing conclusions.

### 5b. Operational hardening (do before any long training run)

- `reward_server.py /score`: a failed video returns `score=-1.0` — inside a
  GRPO group that is a huge noise advantage for siblings. Return an explicit
  skip/null marker and make the client (`geo_remote_score` in
  `geoflow/rewards.py`) drop it from the group.
- Client retry policy is `Retry(total=1000)` — make it fail loudly after a
  few attempts.
- `task_queues[i].put(...)` (maxsize=1) is called synchronously inside the
  async handler — blocks the event loop when a worker backs up, and
  round-robin ignores which worker is actually free. Use a single shared
  queue or `run_in_executor`.
- The `fps` request field is accepted but unused server-side; remove or use.

### 5c. Motion floor + canary training run

Start `--motion-floor-px 1.5 --use-occlusion-masking` and run a few hundred
GRPO steps. Log per batch: `mean_flow_px`, `score`, `mean_r_geo` /
`mean_r_dino`, `mean_noc_coverage`. Collapse shows up as drifting-down
mean_flow_px — catch it in hours. Everything validated so far is offline;
this run is the real test.

### Backbone ablation (2026-07-14): RAFT instead of WAFT — keep WAFT

RAFT-Large (torchvision) swapped in via scratchpad `raft_adapter.py`
(patches `geoflow.reward_server.load_waft`; FLOW_BACKBONE=raft in the
scoring harnesses). Results: per-video scores nearly identical to WAFT
(rho 0.99 over 556 videos); human agreement equal within noise; probe
corruption gaps slightly better (shuffle -0.58 vs -0.46) BUT the
real-video motion slope DOUBLES (-0.30 vs -0.15) — RAFT degrades on large
displacements, re-introducing the freeze incentive the WAFT config was
tuned to remove. Verdict: WAFT stays.

Pi3 ablation (2026-07-14, after Jan cloned github.com/yyfz/Pi3 to
~/Code/Pi3; weights yyfz233/Pi3X auto-download): WAFT+Pi3 via scratchpad
`pi3_adapter.py` (patches depth_anything_3.api.DepthAnything3; GEO_BACKBONE
=pi3 in score_rated.py; conversion helpers adapted from flow_grpo's
reward_server_fast_pi3.py). Results: rho(DA3-config, Pi3-config) = 0.77 —
geometry backbone matters far more than flow backbone (RAFT swap was 0.99).
Probes: equivalent discrimination (shuffle/morph gaps slightly better),
identical motion slope (-0.139 vs -0.146), real videos penalized LESS
(-0.109 vs -0.132). Human agreement mixed and within noise (round-2 mean_R
65.5% vs DA3 72.4%; round-2 full score 69.0% vs 65.5%). ~3.6s/video with
the un-compiled RoPE fallback (DA3 config ~2.4s). Verdict: DA3 stays
default; Pi3 is a validated drop-in alternative — worth revisiting if DA3
becomes a bottleneck (licensing, speed, or its estimator penalty on real
footage matters for calibration work).

Old note (pre-ablation): the
pi3 package/repo is not on this machine and fetching yyfz/Pi3 was blocked
as untrusted external code — needs Jan to clone it manually. flow_grpo's
`reward_server_fast_pi3.py` already has Pi3X->depth/intrinsics conversion
helpers, so integration is straightforward once the source is present.

### 5d. Hyperparameter sweep (only after 5a exists)

`min_weight` (0.3), `long_pair_geo_weight` (0.25), `long_pair_max_flow`
(4 px), `noc_floor` (0.3), the `+5` px EPE constant — all reasoned, none
swept. Grid over probes + pairwise accuracy is ~1 GPU-hour.

### Open-d4rt probe (2026-07-22): promising lead on simmering — not yet a reward

Jan cloned github.com/Lijiaxin0111/Open-d4rt (~/Code/Open-d4rt; Apache 2.0,
unofficial D4RT reproduction: feedforward 4D reconstruction + tracking,
48-frame clips, 1.16B ViT-g, ckpt `OpenD4RT_48CLIP_9Mix_NoCropAUG`
downloaded, loads cleanly in flow_3d, zero missing keys). Probe script:
scratchpad `d4rt_simmer_test.py`. Findings on the simmering exemplars +
controls (41-frame clips, 240-track grid, ~2s/video on H100 — cheaper than
the DA3+WAFT+DINO stack):
- Visibility collapse detects catastrophic incoherence dramatically:
  morph control -> 97% of in-frame tracks marked invisible (clean/static
  videos: 0-0.5%).
- FIRST signal ever to separate the kitchen simmering exemplar:
  unexplained-invisibility (in-frame but invisible) kitchen 3.0%,
  firepit 11.5% vs clean 0.0-0.5% — 6-30x. BUT real camera-motion video
  scores 21.5% (genuine occlusion looks identical), so the metric needs a
  z-buffer occlusion test (same math as depth_occlusion_mask, using D4RT's
  own depth) before it can be a reward term.
- Not useful as implemented: 3D track wander (flat ~0.001-0.003 across all
  videos — tracks heavily regularized) and appearance-drift-along-track
  (dominated by track jitter; accumulation ratio flat ~3-5).
Next steps if pursued (est. 1-2 days): occlusion-aware unexplained-
invisibility term, then the standard battery (probe suite + 556 rated
videos) like the RAFT/Pi3 ablations. Also candidate as a unified cheap
backbone (depth+pose+correspondence in one model) — quality on generated
video untested beyond the above.

### Geometry-backbone sweep round 2 (2026-07-22): DA3-Giant, PAGE-4D — no change justified

Batteries on probes + all 742 rated videos (rounds 1-3; adapters:
GEO_MODEL_DIR env for DA3 variants, scratchpad `page4d_adapter.py` for
PAGE-4D at ~/Code/PAGE4D, ckpts on HF dataset zhouk777/PAGE4D; missing
keys on load are track_head only — depth/camera fully loaded).

Human agreement over 174 decisive pairs (score | mean_R):
Large 73.6|77.6, Giant 76.4|78.7, PAGE-4D 75.3|77.6 — differences 2-5
pairs, none significant. Probes: Giant slightly gentler on real footage
(-0.118 vs -0.132) but slightly higher motion correlation (-0.71 vs
-0.65); PAGE-4D has the WORST motion slope (-0.175) and no improvement on
the dynamic-object probe with the nomask checkpoint (-0.140 = Large).
Speed: Giant 3.9 s/video, PAGE-4D 3.7 vs Large ~2.4 (+~60%).
DECISION: stay on DA3-Large. Giant's nominal +1-3 pairs is not worth 60%
more reward-server latency in training.
DYNAMIC MASKING SHIPPED (2026-07-22, commit 62f67af, Jan's direction):
the flow-vs-rigid-flow residual is now itself the dynamics mask —
`compute_dynamic_mask` (EPE blobs surviving a spatial-coherence test,
occlusion-excluded) excuses moving-object pixels from the geo term only;
DINO still scores them. Guards: dyn_floor=0.5, mask voided if >50% of
frame is dynamic. Opt-in `--use-dynamic-masking`. Validated: dyn-object
penalty shrinks, shuffle/morph gaps IMPROVE slightly (no forgiveness
leak), slope unchanged, human agreement (score) 73.6->75.3%. Recommended
ON for the canary run alongside --use-occlusion-masking.

MASK EXPERIMENT (run 2026-07-22, after Jan asked): checkpoint_mask.pt
loaded with inference-time masking active (VGGT(mask_hold_start=big)),
SpatialMaskHead hooked, mask fed through the confidence-gating channel
(PROBE_CONF=1; adapter class Page4DMaskAsDA3 in scratchpad
page4d_adapter.py). RESULT: NULL. The extracted mask is near-constant
(~0.47, std 0.013, raw key_vis range -0.09..0.01) with no contrast even
on real human motion — a uniform gate changes nothing relatively, and
probe deltas confirm (dyn-real -0.0138 -> -0.0130). Conclusion: the
public PAGE-4D checkpoints do not yield a usable per-pixel dynamics map;
the signal may only act as a weak internal attention bias. The
dynamics-gated-R_geo IDEA remains sound but needs a different mask source
(e.g. flow-vs-rigid-flow residuals, or a video segmentation model).
VGGT-Omega (3rd candidate): blocked on gated HF access (CC-BY-NC) — Jan
must request; repo at ~/Code/vggt-omega not yet cloned.

### VGGT-Omega battery (2026-07-22, after Jan got gated access) — mixed, DA3 stays

Repo ~/Code/vggt-omega, ckpt facebook/VGGT-Omega vggt_omega_1b_512.pt
(gated, CC-BY-NC; Jan's HF account has access), adapter scratchpad
`vggtomega_adapter.py` (GEO_BACKBONE=omega). Pure backbone A/B vs
DA3-Large, both with occ+dyn masking, 742 videos + probes:
- Human agreement: Omega score 78.7% vs DA3 75.3% (+6/174 pairs;
  McNemar b=14 c=20, |c-b|=6 < 11.7 -> NOT significant). Best nominal
  score-agreement of any config, though.
- BUT worse anti-hacking metrics: morph gap +0.230 vs +0.272, shuffle
  gap +0.314 vs +0.333, motion slope -0.173 vs -0.141, rho(motion)
  -0.71 vs -0.64. And 3.3 vs 2.4 s/video, NC license.
DECISION: DA3-Large stays default. Omega's nominal agreement edge is
n.s. and trades away corruption discrimination — the property that
resists Goodharting under GRPO — plus adds license risk. Backbone
question now CLOSED barring canary-run evidence: 6 backbones tested,
all within noise on human agreement (the reward's residual error is not
geometry accuracy).

### 5e. Research backlog (no deadline)

Simmering at long horizons (t, t+24+; drift accumulates, estimator noise
doesn't), first-vs-last-frame identity term, regime-aware handling of
legitimate non-rigid motion (`geoflow/regime_classifier.py` exists but is
unused by the server), higher `process_res`.

## 6. Gotchas that cost time — don't rediscover these

- `warp_image_batch(img, flow)` samples at `x + flow(x)` — it shifts content
  *against* the flow. To align src→tgt pairs, warp the TARGET with the
  forward flow. The repo's own `test_constant_flow_shifts_image` documents
  the convention.
- DA3 extrinsics are world-to-camera (verified); `compute_relative_poses_*`
  assumes exactly that.
- `compute_pair_rewards` takes per-pair tensors (`depth_tgt`, `feats_src`,
  `conf_pair`, …) since the refactor — old chain-indexed call sites
  (`depths[1:]`) no longer exist; don't reintroduce them.
- Training clients consume `result["score"]`; `mean_R` is adjacent-pairs-only
  diagnostics. Scale changed vs the old reward (~2× less negative on real
  videos) — reward curves across the fix are not comparable.
- Probe scenes/videos are small samples (3 scenes, 20 videos/set) — treat
  single-exemplar percentile shifts as noise; look at the aggregate gaps.
- The session scratchpad (`/var/tmp/claude-*/...`) is ephemeral: result
  JSONs and `score_generated.py` from the 2026-07-03 sessions may be gone.
  Both harnesses regenerate everything in minutes.
- Persistent notes also live in the Claude memory dir for this project
  (`geoflow-reward-findings`, `geoflow-reward-probe-setup`) — they load
  automatically in new sessions but this file is the authoritative handoff.

## 7. Definition of done

The task is complete when: (1) pairwise accuracy vs Jan's ratings is
reported for old vs current reward and beats the old one convincingly;
(2) the operational fixes in 5b are merged; (3) a canary GRPO run with the
motion floor shows stable `mean_flow_px` and improving scores without
collapse; (4) whatever config wins is committed with the validation numbers
in the commit message, and the reward server default flags match what
training actually uses.
