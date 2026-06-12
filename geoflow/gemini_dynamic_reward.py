"""Gemini Flash video dynamic-degree reward.

Sends evenly-sampled frames to Gemini 2.0 Flash and asks it to rate
how dynamic / full of motion the video is on a 0–10 scale.  The raw
score is normalised to [0, 1] by dividing by 10.

Usage (standalone test):
    GOOGLE_API_KEY=<key> python -m geoflow.gemini_dynamic_reward --input video.mp4
"""

import base64
import logging
import os
import re
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "gemini-2.0-flash"
DEFAULT_NUM_FRAMES = 8
DEFAULT_MAX_RESOLUTION = 512
MAX_RETRIES = 3
RETRY_DELAY = 2.0  # seconds

# Rate limiting: total QPS across ALL processes (env GEMINI_QPS, default 2.0)
# Each process will sleep (num_procs / qps) seconds between calls.
DEFAULT_QPS = 2.0
_last_call_time = 0.0  # module-level timestamp for per-process throttle

DYNAMIC_PROMPT = """\
You are a video quality evaluator specialising in motion quality. You are \
given {n_frames} frames sampled evenly from a generated video. The original \
prompt for the video was: "{prompt}"

Rate the **motion quality** of this video on a scale from 0.0 to 10.0 \
(one decimal place). You should reward videos that have meaningful motion \
AND maintain visual quality during that motion. Heavily penalise any \
motion-induced errors or artefacts.

Scoring rubric:
  0.0 = Severe motion-induced distortions (objects warp, deform, or dissolve \
during movement; faces morph; limbs distort; heavy flickering)
  2.0 = Significant motion artefacts (noticeable warping or morphing during \
movement, objects losing shape, inconsistent geometry)
  4.0 = Some motion artefacts present (occasional distortion during fast \
movement, slight object deformation, minor flickering)
  5.0 = Mostly static with no artefacts, OR moderate motion with minor issues
  7.0 = Clear motion present with good consistency (objects maintain shape \
and identity while moving, smooth transitions)
  9.0 = Highly dynamic with excellent consistency (fast or complex motion \
with no visible artefacts, stable objects, physically plausible movement)
  10.0 = Perfect — significant, complex motion that is completely clean and \
physically plausible

Key criteria (in order of importance):
1. Do moving objects maintain their shape, structure, and identity? \
(Heavily penalise warping, morphing, melting, or dissolving)
2. Are there distortions at motion boundaries? (ghosting, smearing, tearing)
3. Is the motion physically plausible? (no impossible deformations)
4. How much meaningful motion is present? (more motion = higher ceiling, \
but only if clean)

A static video with no artefacts should score around 5.0. \
A dynamic video with artefacts should score BELOW 5.0. \
A dynamic video without artefacts should score ABOVE 5.0.

Respond with ONLY a single number between 0.0 and 10.0 (one decimal place). \
Nothing else."""


# ---------------------------------------------------------------------------
# Helpers (shared with gemini_reward.py pattern)
# ---------------------------------------------------------------------------

def _sample_frames(video_path, num_frames=DEFAULT_NUM_FRAMES,
                   max_resolution=DEFAULT_MAX_RESOLUTION):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return None
    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        h, w = frame.shape[:2]
        if max(h, w) > max_resolution:
            scale = max_resolution / max(h, w)
            frame = cv2.resize(frame, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    return frames if frames else None


def _frames_from_tensor(video_tensor):
    import torch
    if isinstance(video_tensor, torch.Tensor):
        if video_tensor.dim() == 4 and video_tensor.shape[1] == 3:
            video_tensor = video_tensor.permute(0, 2, 3, 1)
        video_np = (video_tensor * 255).round().clamp(0, 255).to(
            torch.uint8).cpu().numpy()
    else:
        video_np = video_tensor
    total = video_np.shape[0]
    if total <= DEFAULT_NUM_FRAMES:
        indices = list(range(total))
    else:
        indices = np.linspace(0, total - 1, DEFAULT_NUM_FRAMES, dtype=int).tolist()
    return [video_np[i] for i in indices]


def _frame_to_base64_jpeg(frame, quality=85):
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(".jpg", frame_bgr,
                          [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _call_gemini(client, frames, prompt, model=DEFAULT_MODEL, min_interval=0.0):
    """Call Gemini with rate limiting.
    
    Args:
        min_interval: minimum seconds between consecutive calls (per-process).
    """
    global _last_call_time
    from google.genai import types

    # --- rate limiter ---
    if min_interval > 0:
        elapsed = time.time() - _last_call_time
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)

    parts = []
    for frame in frames:
        jpeg_b64 = _frame_to_base64_jpeg(frame)
        parts.append(types.Part.from_bytes(
            data=base64.b64decode(jpeg_b64), mime_type="image/jpeg",
        ))

    text_prompt = DYNAMIC_PROMPT.format(n_frames=len(frames), prompt=prompt)
    parts.append(types.Part.from_text(text=text_prompt))

    for attempt in range(MAX_RETRIES):
        try:
            resp = client.models.generate_content(
                model=model, contents=parts,
                config=types.GenerateContentConfig(temperature=0.0),
            )
            _last_call_time = time.time()
            raw_text = resp.text.strip()
            match = re.search(r"(\d{1,2}(?:\.\d)?)", raw_text)
            if match:
                score = max(0.0, min(10.0, float(match.group(1))))
                return score / 10.0, score, raw_text
            else:
                logger.warning("Could not parse score: %s", raw_text)
                return 0.0, 0.0, raw_text
        except Exception as e:
            logger.warning("Gemini call failed (attempt %d/%d): %s",
                           attempt + 1, MAX_RETRIES, e)
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY * (attempt + 1))

    return 0.0, 0.0, ""


# ---------------------------------------------------------------------------
# Factory for rewards.py integration
# ---------------------------------------------------------------------------

def gemini_dynamic_score(device):
    """Factory matching the video-align reward pattern.

    Returns _fn(images, prompts, metadata) → (scores, details).
    """
    import torch
    from google import genai

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        logger.error("GOOGLE_API_KEY not set — gemini_dynamic reward will "
                      "return 0.0 for all videos.")
    client = genai.Client(api_key=api_key) if api_key else None

    # Rate limiting: GEMINI_QPS = total desired QPS across all processes
    total_qps = float(os.environ.get("GEMINI_QPS", str(DEFAULT_QPS)))
    num_procs = int(os.environ.get("WORLD_SIZE", "1"))
    per_proc_interval = num_procs / total_qps if total_qps > 0 else 0.0
    logger.info("Gemini rate limit: %.1f total QPS, %d procs → %.2fs between calls per process",
                total_qps, num_procs, per_proc_interval)

    def _fn(images, prompts, metadata):
        scores = []
        details = {"raw_scores": [], "model_responses": []}

        for i, prompt in enumerate(prompts):
            video = images[i] if i < len(images) else None

            if video is None or client is None:
                scores.append(0.0)
                details["raw_scores"].append(0)
                details["model_responses"].append(
                    "" if video is None else "no_api_key"
                )
                continue

            if isinstance(video, str):
                frames = _sample_frames(video)
            elif isinstance(video, torch.Tensor):
                frames = _frames_from_tensor(video)
            elif isinstance(video, np.ndarray):
                total = video.shape[0]
                indices = np.linspace(0, total - 1, DEFAULT_NUM_FRAMES, dtype=int)
                frames = [video[j] for j in indices]
            else:
                scores.append(0.0)
                details["raw_scores"].append(0)
                details["model_responses"].append("")
                continue

            if not frames:
                scores.append(0.0)
                details["raw_scores"].append(0)
                details["model_responses"].append("")
                continue

            score, raw, response = _call_gemini(
                client, frames, prompt, min_interval=per_proc_interval,
            )
            scores.append(score)
            details["raw_scores"].append(raw)
            details["model_responses"].append(response)

        return scores, details

    return _fn


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Test Gemini Flash video dynamic-degree reward")
    parser.add_argument("--input", required=True, help="Path to video file")
    parser.add_argument("--prompt", default="A video.")
    parser.add_argument("--num-frames", type=int, default=DEFAULT_NUM_FRAMES)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    from google import genai
    key = args.api_key or os.environ.get("GOOGLE_API_KEY")
    client = genai.Client(api_key=key)

    frames = _sample_frames(args.input, args.num_frames)
    if frames:
        score, raw, response = _call_gemini(client, frames, args.prompt,
                                            args.model)
        print(f"\n{'='*50}")
        print(f"Video:          {args.input}")
        print(f"Dynamic (0-1):  {score:.3f}")
        print(f"Raw score:      {raw:.1f}/10.0")
        print(f"Frames used:    {len(frames)}")
        print(f"Model response: {response}")
        print(f"{'='*50}")
    else:
        print("Failed to load video frames.")
