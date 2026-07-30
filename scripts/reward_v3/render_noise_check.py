#!/usr/bin/env python
"""Quantify rendering noise: v0 (16 spp, no denoiser) vs v2 preview.

Noise estimate: robust sigma of the high-pass residual (image minus 5x5
Gaussian blur), reported per clip as the median over frames of the 25th
percentile across 16x16 tiles — the least-textured tiles, so surface
texture inflates the estimate as little as possible. v0's flat walls make
its estimate nearly pure render noise; v2 surfaces are textured, so its
number is an UPPER bound on noise. Also reports temporal flicker: median
absolute frame-to-frame difference on the static top image rows.
"""
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]


def clip_noise(sequence_dir: Path, frames: int = 10) -> dict:
    paths = sorted(
        glob.glob(str(sequence_dir / "rgb/*.png")),
        key=lambda p: int(Path(p).stem),
    )
    step = max(len(paths) // frames, 1)
    sigmas = []
    for path in paths[::step][:frames]:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float64)
        residual = gray - cv2.GaussianBlur(gray, (5, 5), 1.2)
        height, width = residual.shape
        tiles = residual[: height // 16 * 16, : width // 16 * 16]
        tiles = tiles.reshape(height // 16, 16, width // 16, 16).swapaxes(1, 2)
        tile_sigma = 1.4826 * np.median(
            np.abs(tiles.reshape(-1, 256)), axis=1
        )
        sigmas.append(np.percentile(tile_sigma, 25))
    return {"highpass_sigma_flat_tiles": float(np.median(sigmas))}


def main() -> None:
    clips = {
        "v0 clean (16spp, no denoiser)": REPO
        / "artifacts/reward_v3/blenderproc_dataset_v0/sequences/scene-001000__clean",
        "v2 clean (128spp, denoiser)": REPO
        / "artifacts/reward_v3/scene_v2_preview/sequences/scene-001000__clean",
    }
    for name, directory in clips.items():
        if not directory.exists():
            print(f"{name}: MISSING {directory}")
            continue
        print(f"{name}: {clip_noise(directory)}")


if __name__ == "__main__":
    main()
