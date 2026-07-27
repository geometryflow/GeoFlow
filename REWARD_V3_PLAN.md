# GeoFlow Reward v3 — Deformation-Centric Improvement Plan

Status: rev 3 — full-review response applied (2026-07-27). See
`REWARD_V3_CODEX_REVIEW.md` (review) and `REWARD_V3_RESPONSE.md`
(point-by-point response, all 11 findings). Previously: rev 2 against a
summary of the review. Author: Claude (with Jan).
Review response: see git history / conversation; all nine findings adjudicated
(7 agree, 2 partially agree). Major changes in rev 2: P0 hardening now blocks
everything; locked-holdout + non-inferiority protocol added; P3 restructured
into P3a (D4RT visibility, first) and P3b (fixed multi-scale chord graph,
contingent on a track-sensitivity gate); stability-clustering removed as
circular; "camera-invariant by construction" claim retracted (track noise is
motion-correlated — measured: D4RT wander 0.0027 on real camera motion vs
0.0012 static).
Reviewer: this document is written to be critiqued by another model/person
without access to our conversation history — context is summarized below.
Companion docs: `HANDOFF.md` (full project state), commit history on `main`.

## 1. Context: what the reward is and where it stands

`geoflow/reward_server.py` scores generated videos for 3D/temporal
consistency; it is the sole reward for GRPO-training video models (Wan 2.1).
Current form, per consecutive frame pair:

- `R_geo`: agreement between predicted optical flow (WAFT) and rigid flow
  derived from estimated depth+pose (DA3-Large), times a warped-depth
  consistency factor. Occlusion-masked (fwd-bwd flow, coverage-floored),
  dynamic-content-masked (coherent flow-vs-rigid residual blobs are excused
  — legitimate object motion is not penalized; floors prevent mask abuse).
- `R_dino`: cosine distance between DINOv2 features of the target frame
  backward-warped onto the source vs source features.
- Long-range pairs (t, t+8) with DA3-rigid warp, DINO gated to low-flow
  patches — slow-drift detector.
- Video score = 0.7·mean(all pairs) + 0.3·min(adjacent pairs), optional
  motion-floor hinge.

Validation assets (all reusable, minutes per config):
- Probe suite: real DL3DV videos vs static/shuffle/flicker/noise/
  dynamic-object/morph corruptions + motion sweep (real footage = pure
  estimator-bias measurement).
- 500 human pairwise judgments by Jan over 5 rounds (cross-model,
  within-model seeds, geometry-stress prompts, two model scales 1.3B/14B,
  two resolutions), plus a test-retest re-rating round.

## 2. Evidence motivating v3 (key measured facts)

1. **Backbone plateau.** Six geometry/flow backbones (DA3-Large/Giant, Pi3,
   PAGE-4D×2, VGGT-Ω; RAFT vs WAFT) all land within statistical noise on
   human agreement (73–79%, all McNemar n.s.); cross-backbone score
   correlation 0.77–0.89. Estimator accuracy is NOT the bottleneck.
2. **Frontier degradation.** On 14B (better model) pairs, reward-human
   agreement drops (≈65–70%) and the margin→accuracy gradient flattens.
   Caveat: test-retest showed frontier decisive labels are ~50% soft
   (dissolve to ties on re-viewing), so these numbers understate the
   reward; the reward's own tie-band *predicted* which labels would
   dissolve. Still, margins compress near the frontier.
3. **The residual failure class is deformation.** Confirmed hard failures
   are slow shape changes of persistent structures: object contours
   bending (bicycle frame), appliances morphing ("simmering" kitchen),
   architectural elements re-arranging — often at low motion, below the
   current perceptual floor (DINOv2 14-px patches at ~504 px; depth at
   504 px; EPE normalizer `epe/(|f1|+|f2|+5)` crushes small-flow signal).
4. **Trajectory blindness.** All current terms compare frames pairwise
   (adjacent or t→t+8). A deformation accumulating ~ε per frame passes
   every pairwise check; the violated invariant is *same object, same
   shape across the whole clip*. Long-range DINO pairs partially address
   this but sit inside feature noise for the confirmed simmering cases.
5. **Anti-motion neutrality is fragile capital.** After the warp-direction
   fix + dynamic masking, the reward is motion-neutral where humans and
   motion disagree (57% on confirmed anti-motion pairs vs met3r 39%, old
   reward 46%). Any new term must not reintroduce a motion tax — this is
   the property that prevents GRPO motion collapse (observed in an
   epipolar-reward-trained checkpoint: 2.5× motion reduction).

## 3. Proposals

Ordered by (expected value ÷ effort). Each must pass the standard battery
(probe suite + confirmed-label human agreement) with NO regression on:
real−shuffle gap, real−morph gap, real−static gap, motion slope on real
footage, anti-motion accuracy.

### P0. Operational hardening  [BLOCKING — before anything below]
Error sentinel: /score returns -1.0 into GRPO groups on failure — replace
with skip marker + client-side drop. Client retry 1000 -> 3, fail loudly.
Unblock the async dispatcher (queue.put can stall the event loop). Remove
the accepted-but-unused `fps` request parameter (F4). Freeze a
reproducible v2 baseline: see §7 Canary configuration.

### P0b. Locked holdout + non-inferiority tolerances  [before any v3 eval]
The 500 labels and 3 probe scenes have been reused across many config
decisions (valid Codex criticism: forking paths). Lock NOW: stratified 40%
of test-retest-confirmed decisive pairs + all tie controls + 2 fresh DL3DV
scenes, used only at ship decisions (one look per proposal, logged here).
Proposed tolerances (Jan to ratify): corruption gaps -0.02 abs max, motion
slope +0.02 max, holdout agreement -2 pairs max, confirmed anti-motion
accuracy no decrease.

### P1'. Graded-warp generator  [prerequisite for the matrix]
Promoted from P5: slowly-accumulating TPS/elastic warps of parametric
amplitude on clean DL3DV clips. Standard sensitivity measurement for every
candidate: report minimum detectable amplitude (px) at each camera-motion
stride. Doubles later as P5 training data.

### P1. Surface-normal consistency term  [afternoon]
Compute normal maps from the DA3 depth we already have (finite differences
+ intrinsics), warp source normals to target with the rigid transform
(rotating normals by R_rel), compare to target normals. Rationale:
deformations change local surface *shape*; normals are depth derivatives
and amplify high-frequency geometric change that absolute depth smooths
over. Integration: an extra factor in `geo_quality` or a third term.
Codex point (accepted): NOT independent information — same depth map,
different frequency weighting; also adds an R_rel error channel via the
normal rotation. Ship criterion is therefore INCREMENTAL: graded-warp
detection curves for depth-only vs depth+normals; drop unless minimum
detectable amplitude improves at equal motion slope.
Risks: derivative noise amplification; motion-coupled R_rel error.
Implementation constraints (F5, adopted): separate weighted term — never a
factor multiplied into geo_quality; smooth depth before differentiation;
erode masks at depth discontinuities and occlusion boundaries; rotate
source normals into the target camera frame; report motion slope and
resolution dependence explicitly.
Complementarity: normals are curvature-sensitive — the natural detector
for bending-without-stretching, which P3b's local distances miss (see F3).

### P2. Worst-region (spatial percentile) aggregation  [afternoon]
Failures at the frontier are local; the spatial mean dilutes them (the
min-blend only fixes temporal dilution). Replace/augment per-pair spatial
mean with a "worst k% of patches" statistic (e.g., mean of the worst 5%
patch scores), which is locality-sensitive but noise-bounded (unlike a
pixel min). Risks: raises variance on legitimate hard content (thin
structures); tune k on the probe suite.
Mask interaction (Codex, accepted in part): dyn_mask gates GEO only
(reward_server.py:391) — the DINO channel cannot be blinded by it.
Rule: percentiles computed post-mask, per term, on 1-patch-ERODED masks
(kills boundary artifacts). New mandatory probe: "corrupted dynamic
object" — translating patch whose content morphs; dyn excuses its geo
term, the DINO tail must still catch it, else P2 ships DINO-only.
F6 (full review), adopted: P2 is a BLENDED patch-level CVaR (mean + tail;
never a replacement for the mean), with a minimum valid-patch count and
coverage-aware normalization; probes on legitimate thin structures and
depth boundaries. Sharper exploit noted: deformation ON a moving object
produces the same flow-vs-rigid blob the dyn mask excuses from geo — the
DINO channel (structurally unaffected by dyn masking) plus the probe
above is the near-term guard; the principled fix is routing (static
regions -> rigid reward; persistent dynamic regions -> P3a/P3b track
consistency), which is exactly the P3 track's role. P2 addresses spatial
dilution only, not trajectory blindness.

### P3a. D4RT visibility-coverage term  [first track-based experiment]
(Reordered per review: evaluate BEFORE isometry.) In the probe, ALL the
discriminative signal lived in D4RT's visibility/confidence heads (morph
control: 97% of in-frame tracks unexplained-invisible; simmering 3-11.5%
vs clean 0-0.5%), while 3D positions were flat everywhere. Build:
unexplained-invisibility term with a z-buffer occlusion test (D4RT's own
depth) to remove the real-footage confound (21.5% raw), plus track-
coverage floor so tracker collapse is penalized, never excused.

### P3b. Fixed multi-scale chord stability  [contingent]
Rev 2 of the isometry idea, restructured per review:
- NOT "camera-invariant by construction": track noise is motion-
  correlated (measured — D4RT wander 0.0027 real camera motion vs 0.0012
  static, zero true deformation). Requires motion-conditional calibration
  and the motion-sweep gate.
- NO stability clustering (circular: deforming objects fragment into
  internally-stable clusters and escape). Fixed spatial-neighborhood
  graph anchored at t=0; legitimate articulation handled by the existing
  floored dynamic mask, not by clustering.
- MULTI-SCALE chords (near-neighbor edges miss bending, which is locally
  near-isometric; long chords across the object change under bending).
- Statistic (F2, adopted + amended): per fixed edge,
  e_ij = MAD_t( log((d_ij(t)+eps)/(d_ij(t_ref)+eps)) ), with PER-FRAME
  MEDIAN-LOG-RATIO NORMALIZATION subtracted first — monocular scale drift
  is common-mode across all edges and must not read as deformation.
- Pipeline = the review's "simplest promising v3": sparse persistent
  tracks -> fixed reference-frame graph -> local+medium edge-length
  variation -> visibility/coverage floor -> deformation term. Stop early
  if graded-warp detection fails near human-visible amplitude OR a
  material negative motion slope appears on the real-video sweep.
GATE: proceeds only if the P1' sensitivity check shows the track
substrate detects <=8 px accumulated warps at stride-4 motion; else
fall back to 2D tracks + own DA3 depth, or drop.

### P4. Foveated second pass  [conditional; 2–4 days]
F9 (adopted): crop selection by current-reward residuals is circular —
the regions the reward cannot see are the ones it will not crop. Crop set
= fixed fractions of (persistent-dyn regions, RANDOM crops,
residual-ranked crops). Runtime measured, not assumed; crop-pass scores
calibrated separately (resolution shifts scores ~0.025, measured
240p-vs-480p). Remains conditional on P1–P3a leaving confirmed failures
unsolved.
(Original description follows.)
Two-tier scoring: current global pass; then crop top-K suspicious regions
(highest DINO-distance or EPE-residual blobs, or persistent dyn-mask
blobs) at native resolution, re-run the DINO comparison (and optionally
depth) on crops. Effectively 3–4× finer patches where it matters, bounded
cost (K≈4 crops ⇒ ~+30% runtime). Risks: crop selection is itself
gameable (policy hides artifacts outside "suspicious" regions — mitigate
with a random-crop fraction); resolution changes estimator statistics
(calibrate crop-pass scores separately — we measured 240p vs 480p shifts
scores by ~0.025).

### P5. Synthetic-deformation-trained detector  [1–2 weeks + training]
Manufacture unlimited labeled deformations: take clean real videos
(DL3DV), apply slowly-accumulating local warps (thin-plate-spline /
elastic fields drifting over frames — the exact "simmering" signature),
train a small temporal head on frozen features (DINO tokens over time, or
track features) to output a per-region deformation probability. Amplitude
is parametric ⇒ train down to the human perceptual threshold, and the
generator doubles as a graded probe suite for ALL other proposals.
This attacks the perceptual-floor problem directly with supervision,
rather than hoping hand-designed invariants capture it.
Shortcut controls (F8, adopted wholesale — shipping gate):
- identical resampling pipeline on positives AND negatives (negatives
  pass through identity/rigid/affine/camera-consistent warps in the same
  interpolator, so "was resampled" is not a separating feature);
- motion distributions matched between classes;
- entire corruption FAMILIES held out, not just videos;
- evaluation on untouched real generated failures required;
- positive set mixes appearance-preserving deformation with appearance
  corruption.
Detection performance on the generator's own distribution is explicitly
INSUFFICIENT for shipping. As a learned term it is itself Goodhartable —
weight modest, monitored during training; admissibility in the training
reward is an open Jan decision (§6).
Jan's 500 ratings (and future rounds) serve as calibration/validation,
not training data.

### P6. Decision-sharpeners — EVALUATION-ONLY (demoted per F10)
- Motion-conditional calibration: can overcorrect into a motion SUBSIDY
  and encodes the calibration set's content distribution. Training-side
  adoption only if the canary demonstrates residual motion bias that has
  no direct fix, and then in a bounded form.
- Ensemble disagreement: down-weighting makes uncertainty NEUTRAL, and
  neutral beats negative — a penalized policy will steer toward
  estimator-confusing content. If ever used: pessimistic treatment or
  explicit skip with coverage accounting, never silent neutrality.

## 4. Validation protocol (non-negotiable, learned the hard way)

0. EXPERIMENT MATRIX (converged with review): every candidate (P1, P2,
   P3a, P3b) runs all four columns — graded synthetic deformation (P1'
   generator), real-footage motion sweep, confirmed-failure set, and
   corruption resistance (shuffle/morph/static gaps within P0b
   tolerances). Advance rule: min detectable amplitude <= 4 px at
   stride-4 motion; rho(term, motion) <= 0.2 on clean real footage; no
   confirmed-failure regression; corruption gaps within tolerance.
   Dev-set iterations free; ONE locked-holdout look per proposal.

0b. STATISTICS (F3/F11, adopted): dev probe set vs LOCKED holdout with
   unseen scenes AND unseen corruption parameters; bootstrap CIs on every
   axis (scene- and pair-level resampling); primary acceptance metrics
   designated ex ante, everything else diagnostic. Any weight fitting
   against human labels uses prompt+video-GROUPED cross-validation,
   non-negative strongly-regularized weights, probe/anti-hacking metrics
   as hard constraints, and reported weight uncertainty (effective N is
   far below the nominal 500; confirmed anti-motion labels number 28).

1. Probe suite must not regress on ANY axis (each past improvement broke
   an axis on the first attempt: occlusion masking forgave shuffle until
   floored; long pairs re-taxed motion until flow-gated).
2. Human agreement measured on **test-retest-confirmed labels only** for
   frontier models (frontier decisive labels are ~50% soft; ties are
   reliable).
3. Synthetic-deformation probes with graded amplitude (from P5's
   generator) become the standard sensitivity measurement: report the
   minimum detectable warp amplitude per config.
4. Any new term ships behind a flag, default off, with a coverage floor
   if it can excuse content and a penalty if a policy can suppress its
   input signal (tracker collapse, mask saturation).
5. Motion neutrality: ρ(score, motion) on real footage must stay ≈0;
   anti-motion confirmed-pair accuracy must not drop.

## 5. Sequence (rev 2)

1. P0 operational hardening — BLOCKING, immediately.
2. P0b lock holdout, Jan ratifies tolerances.
3. P1' graded-warp generator (prerequisite for the matrix).
4. P1 + P2 through the matrix.
5. P3a D4RT visibility term through the matrix.
6. P3b only if its sensitivity gate passes.
7. P4 only if the confirmed-failure set survives P1-P3a.
8. P6 calibration last; P5 detector is the long pole and awaits Jan's
   decision on learned-term admissibility (see §6).
9. Canary GRPO run: after P0 ONLY — does not wait for any v3 term.

## 7. Canary configuration (explicit, per F4)

Server (after P0 lands, at the pinned commit recorded here at launch):
    python -m geoflow.reward_server --num-workers 8 --port 18090 \
        --use-occlusion-masking --use-dynamic-masking --motion-floor-px 1.5
Client env: GEO_REWARD_FPS=8, GEO_REWARD_SOURCE_FPS=16 (stride 2), retry
policy per P0 (3 attempts, fail loudly, failed videos dropped from the
GRPO group — never scored -1).
Logged per rollout batch: score, mean_R, mean_r_geo, mean_r_dino,
mean_flow_px, noc coverage, dyn fraction, within-group margin
distribution (the margin-compression signal is the "reward is spent"
indicator), plus reward-server error/skip counts.
Config changes during the run are prohibited; a new config is a new run.

## 8. Rejected / deferred (with reasons)

- Stability-based track clustering — REJECTED: circular (F2).
- "Camera-invariant by construction" framing for track terms — RETRACTED:
  estimator noise is motion-correlated (measured, F1).
- P6 motion-curve calibration in the training reward — DEFERRED to
  post-canary evidence of residual motion bias (F10).
- P6 ensemble-disagreement down-weighting in the training reward —
  DEFERRED; requires pessimistic formulation (F10).
- PAGE-4D learned dynamics mask as a signal source — REJECTED empirically
  (public checkpoints emit a near-constant map; see HANDOFF).
- Backbone upgrades as a v3 lever — REJECTED: six-backbone plateau
  (HANDOFF); revisit only on training-run evidence.
- P4 foveation as a primary bet — DEFERRED: conditional on P1–P3a
  outcomes; selection circularity and calibration cost (F9).

## 6. Open decisions (Jan)

1. Ratify P0b tolerance values (or tighten).
2. Holdout composition: confirmed-frontier labels only vs all rounds.
3. P5 learned detector: admissible in the TRAINING reward, or eval-only?
4. D4RT in the training loop: ~+2 s/video and +VRAM per worker — budget?
5. Targeted rating round on corrupted-dynamic-object pairs?

## 6b. Original open questions (kept for reference)

- P3: is pairwise-distance dispersion the right robust statistic, or
  should it be a low-rank/Procrustes residual per cluster (fit best rigid
  transform per cluster per frame, penalize residual)? Procrustes is
  cleaner but heavier.
- P5: right feature substrate for the detector — DINO tokens, track
  descriptors, or raw RGB with a small 3D-conv head? And how to prevent
  the detector from keying on warp-boundary artifacts rather than the
  deformation itself?
- P2: percentile-of-patches interacts with excusal masks — should the
  percentile be computed pre- or post-mask? (Current view: post-mask,
  else dynamic objects dominate "worst" regions.)
- Weighting: current R = ½geo + ½dino; with 1–3 new terms, hand-tuned
  weights get fragile — is it time for a small calibration fit against
  confirmed human labels (risk: 500 labels is few; regularize hard)?
- Is there a principled way to make the *aggregation* frontier-adaptive,
  i.e., sharpen automatically as within-group score variance shrinks
  during training (GRPO advantage renormalization interacts here)?
