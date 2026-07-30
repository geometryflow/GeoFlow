#!/usr/bin/env python
"""Build a local web gallery of the frozen mixed/static-probe clips.

Encodes each protocol sequence to H.264 (plain + target-mask outline
overlay) and writes one index.html grouped by scene, with the raw and
calibrated MonST3R background scores under every clip. Serve with:

  python scripts/reward_v3/clip_browser.py serve   # port 8791
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import subprocess
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bp_eval_lib import load_results  # noqa: E402
from geometry_backbone_bake import manifest_rows  # noqa: E402

DATASET = REPO / "artifacts/reward_v3/blenderproc_dataset_v0"
CAL = REPO / "artifacts/reward_v3/geometry_background_calibration"
OUTPUT = REPO / "artifacts/reward_v3/clip_browser"
FPS = 16
PORT = 8791
MIXED_FAMILIES = ("clean", "rigid_translate", "moving_bend")
STATIC_SEVERITIES = (1, 4, 16)


PREVIEW = REPO / "artifacts/reward_v3/scene_v2_preview/sequences"


def sequence_dir_of(row: dict) -> Path:
    if "_seq_dir" in row:
        return Path(row["_seq_dir"])
    return DATASET / Path(row["geometry_gt"]).parent


def preview_rows() -> list[dict]:
    rows = []
    for directory in sorted(PREVIEW.glob("*")) if PREVIEW.exists() else []:
        metadata_path = directory / "metadata.json"
        if not metadata_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text())
        rows.append(
            {
                "sequence_id": f"v2__{directory.name}",
                "scene_id": "preview",
                "family": metadata["family"],
                "achieved_projected_p90_px": metadata["achieved_projected_p90_px"],
                "_seq_dir": str(directory),
            }
        )
    return rows


def frame_paths(row: dict) -> list[str]:
    paths = glob.glob(str(sequence_dir_of(row) / "rgb/*.png"))
    return sorted(paths, key=lambda p: int(Path(p).stem))


def target_masks(row: dict, count: int) -> list[np.ndarray] | None:
    sequence_dir = sequence_dir_of(row)
    with (sequence_dir / "metadata.json").open() as handle:
        instance_id = int(json.load(handle)["target_instance_id"])
    masks = []
    for frame in range(count):
        with h5py.File(sequence_dir / f"hdf5/{frame}.hdf5", "r") as handle:
            masks.append(handle["instance_segmaps"][()] == instance_id)
    return masks


def encode(frames: list[np.ndarray], destination: Path) -> None:
    height, width = frames[0].shape[:2]
    process = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(destination),
        ],
        stdin=subprocess.PIPE,
    )
    for frame in frames:
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {destination}")


def outline(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    edge = mask & ~cv2.erode(
        mask.astype(np.uint8), np.ones((3, 3), np.uint8)
    ).astype(bool)
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    out = frame.copy()
    out[edge] = (0, 0, 255)
    return out


def build_videos(rows: list[dict], force: bool) -> None:
    videos = OUTPUT / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows, start=1):
        plain = videos / f"{row['sequence_id']}.mp4"
        overlaid = videos / f"{row['sequence_id']}__mask.mp4"
        if plain.exists() and overlaid.exists() and not force:
            continue
        paths = frame_paths(row)
        frames = [cv2.imread(path) for path in paths]
        encode(frames, plain)
        masks = target_masks(row, len(frames))
        encode(
            [outline(frame, mask) for frame, mask in zip(frames, masks)],
            overlaid,
        )
        print(f"[{index}/{len(rows)}] {row['sequence_id']}", flush=True)


def load_scores() -> dict[str, dict[str, float]]:
    scores: dict[str, dict[str, float]] = {}
    for protocol in ("mixed", "static_probe"):
        rows, _ = load_results(
            CAL / "monst3r_global_100" / protocol,
            f"monst3r_global_100_{protocol}_calibration_development",
        )
        for sequence_id, row in rows.items():
            scores[sequence_id] = {
                "raw": row["variants"]["raw"]["structure"]["mean"],
                "calibrated": row["variants"]["static_pnp_depth_scale"][
                    "structure"
                ]["mean"],
            }
    return scores


def clip_cell(row: dict, scores: dict) -> str:
    sequence_id = row["sequence_id"]
    severity = float(row.get("achieved_projected_p90_px") or 0)
    label = row["family"] + (f" @ {severity:.0f}px" if severity else "")
    score = scores.get(sequence_id)
    score_line = (
        f"raw {score['raw']:.4f} &middot; calibrated {score['calibrated']:.4f}"
        if score
        else "no scores"
    )
    return f"""
    <figure>
      <video preload="metadata" muted loop controls playsinline
             data-plain="videos/{sequence_id}.mp4"
             data-mask="videos/{sequence_id}__mask.mp4"
             src="videos/{sequence_id}.mp4"></video>
      <figcaption><b>{html.escape(label)}</b><br>
      <span class="sid">{html.escape(sequence_id)}</span><br>
      <span class="score">{score_line}</span></figcaption>
    </figure>"""


def build_page(mixed: list[dict], probe: list[dict], scores: dict) -> None:
    scenes = sorted({row["scene_id"] for row in mixed})
    preview = preview_rows()

    def select(rows, scene, family, severity=None):
        return [
            row
            for row in rows
            if row["scene_id"] == scene
            and row["family"] == family
            and (
                severity is None
                or round(float(row["achieved_projected_p90_px"] or 0)) == severity
            )
        ]

    sections = []
    if preview:
        cells = "".join(clip_cell(row, scores) for row in preview)
        sections.append(
            "<h2>SCENE V2 PREVIEW — closed textured room, 128 spp + denoiser "
            "(same seed/trajectory as scene-001000)</h2>"
            f"<div class='grid'>{cells}</div>"
        )
    for scene in scenes:
        cells = []
        for family in ("clean", "rigid_translate"):
            cells += [clip_cell(r, scores) for r in select(mixed, scene, family)]
        for severity in (1, 2, 4, 8, 16):
            cells += [
                clip_cell(r, scores)
                for r in select(mixed, scene, "moving_bend", severity)
            ]
        sections.append(
            f"<h2>{scene} — mixed (clean / rigid control / moving+deforming)</h2>"
            f"<div class='grid'>{''.join(cells)}</div>"
        )
        cells = [clip_cell(r, scores) for r in select(probe, scene, "clean")]
        for severity in STATIC_SEVERITIES:
            cells += [
                clip_cell(r, scores)
                for r in select(probe, scene, "bend", severity)
            ]
        sections.append(
            f"<h2>{scene} — static probe (no motion, deformation only)</h2>"
            f"<div class='grid'>{''.join(cells)}</div>"
        )

    page = f"""<!doctype html>
<meta charset="utf-8">
<title>GeoFlow benchmark clip browser</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 1.5rem; background: #111; color: #eee; }}
  h1 {{ font-size: 1.3rem; }}
  h2 {{ font-size: 1.05rem; margin: 2rem 0 .5rem; color: #9cf; }}
  .grid {{ display: flex; flex-wrap: wrap; gap: 10px; }}
  figure {{ margin: 0; width: 320px; }}
  video {{ width: 320px; border-radius: 4px; background: #000; }}
  figcaption {{ font-size: .78rem; line-height: 1.35; margin-top: 2px; }}
  .sid {{ color: #888; }}
  .score {{ color: #fc6; }}
  .bar {{ position: sticky; top: 0; background: #111; padding: .6rem 0; z-index: 2; }}
  button {{ font-size: .9rem; padding: .35rem .8rem; margin-right: .6rem; }}
  .hint {{ color: #888; font-size: .85rem; }}
</style>
<div class="bar">
  <h1>Frozen development protocol — 35 mixed + 20 static-probe clips</h1>
  <button id="mask">Show target-mask outline</button>
  <button id="playall">Play all in view</button>
  <span class="hint">Scores: MonST3R-100 background structure (routed for mixed,
  whole-frame for static probe), raw vs pnp+depth-scale calibrated. Lower = more
  consistent. Deformation severity is the projected p90 displacement.</span>
</div>
{''.join(sections)}
<script>
  let masked = false;
  document.getElementById('mask').onclick = () => {{
    masked = !masked;
    document.getElementById('mask').textContent =
      masked ? 'Hide target-mask outline' : 'Show target-mask outline';
    for (const v of document.querySelectorAll('video')) {{
      const t = v.currentTime, playing = !v.paused;
      v.src = masked ? v.dataset.mask : v.dataset.plain;
      v.currentTime = t;
      if (playing) v.play();
    }}
  }};
  document.getElementById('playall').onclick = () => {{
    for (const v of document.querySelectorAll('video')) {{
      const r = v.getBoundingClientRect();
      if (r.top < innerHeight && r.bottom > 0) v.play(); else v.pause();
    }}
  }};
</script>
"""
    (OUTPUT / "index.html").write_text(page)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("build", "serve"), nargs="?", default="build")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    if args.command == "serve":
        import http.server
        import functools

        handler = functools.partial(
            http.server.SimpleHTTPRequestHandler,
            directory=str(OUTPUT),
        )
        print(f"http://localhost:{args.port}  (forward the port if remote)")
        http.server.ThreadingHTTPServer(("0.0.0.0", args.port), handler).serve_forever()
        return

    mixed = manifest_rows("mixed")
    probe = manifest_rows("static_probe")
    build_videos(mixed + probe + preview_rows(), args.force)
    build_page(mixed, probe, load_scores())
    print(f"done: {OUTPUT / 'index.html'}")


if __name__ == "__main__":
    main()
