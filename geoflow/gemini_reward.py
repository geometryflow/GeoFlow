"""Gemini Flash video consistency reward.

Sends evenly-sampled frames from a video to Gemini 2.0 Flash and asks
it to rate the temporal/visual consistency on a 1–10 scale.  The raw
score is normalised to [0, 1] by dividing by 10.

Usage (standalone test):
    GOOGLE_API_KEY=<key> python -m geoflow.gemini_reward --input videos/0/0.mp4
"""

import base64
import io
import logging
import os
import re
import time
from dataclasses import dataclass, field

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

CONSISTENCY_PROMPT = """\
You are a video quality evaluator. You are given {n_frames} frames sampled \
evenly from a generated video. The original prompt for the video was: \
"{prompt}"

Rate the **temporal and visual consistency** of this video on a scale from \
0.0 to 10.0 (one decimal place), where:
  0.0 = Completely broken (random noise, no coherent content)
  2.0 = Very inconsistent (heavy flickering, morphing objects)
  5.0 = Moderate consistency (some flickering or object deformation)
  8.0 = Good consistency (minor artifacts, mostly smooth)
  10.0 = Perfectly consistent (smooth motion, stable objects, no artifacts)

Consider:
- Do objects maintain their shape and identity across frames?
- Is the motion smooth and physically plausible?
- Are there any sudden jumps, flickering, or morphing artifacts?
- Is the lighting consistent across frames?

Respond with ONLY a single number between 0.0 and 10.0 (one decimal place). \
Nothing else."""


# ---------------------------------------------------------------------------
# Frame sampling
# ---------------------------------------------------------------------------

@dataclass
class GeminiResult:
    """Per-video Gemini scoring result."""
    video_path: str = ""
    score: float = 0.0
    raw_score: float = 0.0
    model_response: str = ""
    num_frames_used: int = 0
    details: dict = field(default_factory=dict)


def _sample_frames(
    video_path: str,
    num_frames: int = DEFAULT_NUM_FRAMES,
    max_resolution: int = DEFAULT_MAX_RESOLUTION,
) -> list[np.ndarray] | None:
    """Sample evenly-spaced frames from a video file.

    Returns:
        List of (H, W, 3) uint8 RGB frames, or None on failure.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.warning("Cannot open video: %s", video_path)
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
        # Resize if needed
        h, w = frame.shape[:2]
        if max(h, w) > max_resolution:
            scale = max_resolution / max(h, w)
            frame = cv2.resize(frame, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
        # BGR → RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()
    return frames if frames else None


def _frames_from_tensor(video_tensor) -> list[np.ndarray]:
    """Convert a video tensor to a list of (H, W, 3) uint8 RGB frames.

    Handles (T, C, H, W) or (T, H, W, C) layouts.
    """
    import torch

    if isinstance(video_tensor, torch.Tensor):
        if video_tensor.dim() == 4 and video_tensor.shape[1] == 3:
            # (T, C, H, W) → (T, H, W, C)
            video_tensor = video_tensor.permute(0, 2, 3, 1)
        video_np = (video_tensor * 255).round().clamp(0, 255).to(
            torch.uint8
        ).cpu().numpy()
    else:
        video_np = video_tensor

    num_frames = DEFAULT_NUM_FRAMES
    total = video_np.shape[0]
    if total <= num_frames:
        indices = list(range(total))
    else:
        indices = np.linspace(0, total - 1, num_frames, dtype=int).tolist()

    return [video_np[i] for i in indices]


# ---------------------------------------------------------------------------
# Frame → base64 JPEG for the Gemini API
# ---------------------------------------------------------------------------

def _frame_to_base64_jpeg(frame: np.ndarray, quality: int = 85) -> str:
    """Encode an RGB uint8 frame as base64 JPEG."""
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(".jpg", frame_bgr,
                          [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("utf-8")


# ---------------------------------------------------------------------------
# Gemini API call
# ---------------------------------------------------------------------------

def _call_gemini(
    client,
    frames: list[np.ndarray],
    prompt: str,
    model: str = DEFAULT_MODEL,
) -> GeminiResult:
    """Send frames to Gemini and extract a consistency score."""
    from google.genai import types

    # Build content parts: images then text prompt
    parts = []
    for frame in frames:
        jpeg_b64 = _frame_to_base64_jpeg(frame)
        parts.append(types.Part.from_bytes(
            data=base64.b64decode(jpeg_b64),
            mime_type="image/jpeg",
        ))

    text_prompt = CONSISTENCY_PROMPT.format(
        n_frames=len(frames), prompt=prompt
    )
    parts.append(types.Part.from_text(text=text_prompt))

    result = GeminiResult(num_frames_used=len(frames))

    for attempt in range(MAX_RETRIES):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=parts,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                ),
            )
            raw_text = resp.text.strip()
            result.model_response = raw_text

            # Extract float score (e.g. "7.3" or "10.0" or "5")
            match = re.search(r"(\d{1,2}(?:\.\d)?)" , raw_text)
            if match:
                score = float(match.group(1))
                score = max(0.0, min(10.0, score))
                result.raw_score = score
                result.score = score / 10.0
                return result
            else:
                logger.warning(
                    "Could not parse score from Gemini response: %s", raw_text
                )
                result.score = 0.0
                return result

        except Exception as e:
            logger.warning(
                "Gemini API call failed (attempt %d/%d): %s",
                attempt + 1, MAX_RETRIES, e,
            )
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY * (attempt + 1))

    logger.error("Gemini API call failed after %d retries", MAX_RETRIES)
    result.score = 0.0
    return result


# ---------------------------------------------------------------------------
# Public scoring API
# ---------------------------------------------------------------------------

def score_video_gemini(
    video_path: str,
    prompt: str = "",
    num_frames: int = DEFAULT_NUM_FRAMES,
    max_resolution: int = DEFAULT_MAX_RESOLUTION,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
) -> GeminiResult:
    """Score a single video for consistency using Gemini Flash.

    Args:
        video_path: Path to video file.
        prompt: The text prompt used to generate the video.
        num_frames: Number of frames to sample.
        max_resolution: Max dimension for frame resizing.
        model: Gemini model name.
        api_key: Google API key. Falls back to GOOGLE_API_KEY env var.

    Returns:
        GeminiResult with score in [0, 1].
    """
    from google import genai

    key = api_key or os.environ.get("GOOGLE_API_KEY")
    if not key:
        logger.error("No GOOGLE_API_KEY set — cannot call Gemini")
        return GeminiResult(video_path=video_path, score=0.0)

    client = genai.Client(api_key=key)

    frames = _sample_frames(video_path, num_frames, max_resolution)
    if frames is None:
        logger.warning("Failed to sample frames from %s", video_path)
        return GeminiResult(video_path=video_path, score=0.0)

    result = _call_gemini(client, frames, prompt, model)
    result.video_path = video_path
    return result


# ---------------------------------------------------------------------------
# Factory for rewards.py integration
# ---------------------------------------------------------------------------

def gemini_consistency_score(device):
    """Factory matching the video-align reward pattern.

    Returns _fn(images, prompts, metadata) → (scores, details).
    """
    import tempfile
    import torch
    from google import genai

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        logger.error(
            "GOOGLE_API_KEY not set — gemini_consistency reward will "
            "return 0.0 for all videos."
        )

    client = genai.Client(api_key=api_key) if api_key else None

    def _fn(images, prompts, metadata):
        scores = []
        details = {"raw_scores": [], "model_responses": []}

        for i, prompt in enumerate(prompts):
            video = images[i] if i < len(images) else None

            if video is None:
                scores.append(0.0)
                details["raw_scores"].append(0)
                details["model_responses"].append("")
                continue

            # Get frames from video
            if isinstance(video, str):
                # Video file path
                frames = _sample_frames(video)
            elif isinstance(video, torch.Tensor):
                # Video tensor
                frames = _frames_from_tensor(video)
            elif isinstance(video, np.ndarray):
                # Numpy video array
                total = video.shape[0]
                indices = np.linspace(
                    0, total - 1, DEFAULT_NUM_FRAMES, dtype=int
                )
                frames = [video[j] for j in indices]
            else:
                logger.warning("Unsupported video type: %s", type(video))
                scores.append(0.0)
                details["raw_scores"].append(0)
                details["model_responses"].append("")
                continue

            if frames is None or len(frames) == 0:
                scores.append(0.0)
                details["raw_scores"].append(0)
                details["model_responses"].append("")
                continue

            if client is None:
                scores.append(0.0)
                details["raw_scores"].append(0)
                details["model_responses"].append("no_api_key")
                continue

            result = _call_gemini(client, frames, prompt)
            scores.append(result.score)
            details["raw_scores"].append(result.raw_score)
            details["model_responses"].append(result.model_response)

        return scores, details

    return _fn


# ---------------------------------------------------------------------------
# CLI for standalone testing
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Test Gemini Flash video consistency reward"
    )
    parser.add_argument("--input", required=True, help="Path to video file")
    parser.add_argument("--prompt", default="A video.",
                        help="Text prompt for the video")
    parser.add_argument("--num-frames", type=int, default=DEFAULT_NUM_FRAMES)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    result = score_video_gemini(
        video_path=args.input,
        prompt=args.prompt,
        num_frames=args.num_frames,
        model=args.model,
        api_key=args.api_key,
    )

    print(f"\n{'='*50}")
    print(f"Video:          {result.video_path}")
    print(f"Score (0-1):    {result.score:.3f}")
    print(f"Raw score:      {result.raw_score:.1f}/10.0")
    print(f"Frames used:    {result.num_frames_used}")
    print(f"Model response: {result.model_response}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
