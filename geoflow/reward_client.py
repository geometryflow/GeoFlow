#!/usr/bin/env python3
"""
Client for the GeoFlow reward server.

Sends a video (or directory of frames) to the reward server and prints
the returned scores.  Useful for smoke-testing a freshly launched server.

Usage:
    # Score a single video
    python -m geoflow.reward_client --video path/to/video.mp4

    # Score a directory of frames
    python -m geoflow.reward_client --video path/to/frames/

    # Custom server URL and FPS
    python -m geoflow.reward_client --video path/to/video.mp4 \
        --server http://10.0.0.5:18090 --fps 4.0
"""

import argparse
import os
import pickle
import time

import cv2
import numpy as np
import requests


def video_to_png_frames(path: str, fps: float = 2.0) -> list[bytes]:
    """Convert a video file or image directory to a list of PNG-encoded bytes."""
    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

    if os.path.isdir(path):
        # Directory of images
        files = sorted([
            os.path.join(path, f)
            for f in os.listdir(path)
            if os.path.splitext(f)[1].lower() in IMAGE_EXTS
        ])
        frames = []
        for f in files:
            img = cv2.imread(f)
            if img is not None:
                _, buf = cv2.imencode(".png", img)
                frames.append(buf.tobytes())
        print(f"Loaded {len(frames)} frames from directory: {path}")
        return frames

    ext = os.path.splitext(path)[1].lower()
    if ext not in VIDEO_EXTS:
        raise ValueError(f"Unsupported file type: {ext}")

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(1, int(round(video_fps / fps)))

    frames = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % frame_interval == 0:
            _, buf = cv2.imencode(".png", frame)
            frames.append(buf.tobytes())
        idx += 1
    cap.release()
    print(f"Extracted {len(frames)} frames from {path} at ~{fps} FPS")
    return frames


def main():
    parser = argparse.ArgumentParser(description="Test the reward server")
    parser.add_argument("--video", required=True,
                        help="Path to video file or directory of frames")
    parser.add_argument("--server", default="http://localhost:18090",
                        help="Server URL (default: http://localhost:18090)")
    parser.add_argument("--fps", type=float, default=2.0)
    args = parser.parse_args()

    # Health check
    print(f"Checking server at {args.server}...")
    try:
        r = requests.get(f"{args.server}/health", timeout=5)
        info = r.json()
        print(f"  Status: {info['status']}, Workers: {info['workers_alive']}/{info['workers_total']}")
        print(f"  Pose: {info.get('pose_model', '?')}, Flow: {info.get('flow_model', '?')}")
    except Exception as e:
        print(f"  ❌ Server unreachable: {e}")
        return

    # Encode video as PNG frames
    frames = video_to_png_frames(args.video, fps=args.fps)
    if len(frames) < 2:
        print("Need at least 2 frames")
        return

    total_bytes = sum(len(f) for f in frames)
    print(f"Sending {len(frames)} frames ({total_bytes/1e6:.1f} MB) to server...")

    # Send to server
    payload = pickle.dumps({"videos": [frames], "fps": args.fps})
    t0 = time.time()
    r = requests.post(
        f"{args.server}/score",
        data=payload,
        headers={"Content-Type": "application/octet-stream"},
        timeout=600,
    )
    elapsed = time.time() - t0

    result = pickle.loads(r.content)
    score = result["scores"][0]
    detail = result["details"][0]

    print(f"\n{'='*50}")
    print(f"  Mean R:     {score:.4f}")
    print(f"  R_geo:      {detail.get('mean_r_geo', '?'):.4f}")
    print(f"  R_dino:     {detail.get('mean_r_dino', '?'):.4f}")
    print(f"  Pairs:      {detail.get('num_pairs', '?')}")
    print(f"  Server time: {detail.get('elapsed', '?'):.1f}s")
    print(f"  Round-trip:  {elapsed:.1f}s")
    print(f"{'='*50}")

    # Per-pair breakdown
    if "pairs" in detail:
        print(f"\n  Per-pair breakdown:")
        for i, p in enumerate(detail["pairs"]):
            print(f"    Pair {i}: R={p['R']:.4f}  "
                  f"[geo={p['r_geo']:.3f} dino={p['r_dino']:.3f}]  "
                  f"rigid={p['rigid_ratio']:.0%}")


if __name__ == "__main__":
    main()
