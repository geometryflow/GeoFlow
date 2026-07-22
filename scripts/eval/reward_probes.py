#!/usr/bin/env python
"""Empirical probes for the GeoFlow reward (geoflow/reward_server.py).

Runs FastRewardWorker directly (no HTTP) on controlled videos built from
DL3DV-10K real scenes (static scenes, moving camera) and corrupted variants.

Experiments:
  1. ordering  — real vs static/shuffle/reverse/flicker/noise/dynamic-object/morph
  2. motion    — same scene at frame stride 1/2/4/8
  3. dino_dir  — R_dino as implemented (warp src by fwd flow) vs corrected
                 (warp tgt by fwd flow) vs no-warp baseline
"""
import glob
import json
import os
import random
import sys
import time
import traceback

import cv2
import numpy as np
import torch

REPO = "/home/janackermann/Code/GeoFlow"
sys.path.insert(0, REPO)

from geoflow.reward_server import FastRewardWorker, warp_image_batch  # noqa: E402
from geoflow.waft_loader import WAFT_DIR  # noqa: E402

DATA = "/home/janackermann/Data/DL3DV-10K-Benchmark"
OUT = os.environ.get(
    "PROBE_OUT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_results.json"),
)
SKIP_DINO_DIR = os.environ.get("PROBE_SKIP_DINO_DIR", "0") == "1"
USE_OCC = os.environ.get("PROBE_OCC", "0") == "1"
USE_CONF = os.environ.get("PROBE_CONF", "0") == "1"
USE_DYN = os.environ.get("PROBE_DYN", "0") == "1"

N_FRAMES = 16
BASE_STRIDE = 4
START = 60


def list_scenes(k=3):
    scenes = []
    for d in sorted(os.listdir(DATA)):
        img_dir = os.path.join(DATA, d, "nerfstudio", "images_4")
        if os.path.isdir(img_dir) and len(os.listdir(img_dir)) >= START + N_FRAMES * 8:
            scenes.append(d)
        if len(scenes) == k:
            break
    return scenes


def load_frames(scene, n=N_FRAMES, stride=BASE_STRIDE, start=START):
    files = sorted(glob.glob(os.path.join(DATA, scene, "nerfstudio", "images_4", "*.png")))
    sel = files[start : start + n * stride : stride]
    assert len(sel) == n, f"{scene}: only {len(sel)} frames"
    return [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in sel]


def enc(frames):
    out = []
    for f in frames:
        ok, buf = cv2.imencode(".png", cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        assert ok
        out.append(buf.tobytes())
    return out


# ---------------------------------------------------------------- variants

def make_variants(base, other_scene_frame):
    H, W = base[0].shape[:2]
    v = {"real": base}

    v["static"] = [base[0].copy() for _ in range(len(base))]

    rng = random.Random(0)
    sh = list(base)
    rng.shuffle(sh)
    v["shuffle"] = sh

    v["reverse"] = base[::-1]

    v["flicker"] = [
        np.clip(f.astype(np.float32) * (1.0 + 0.12 * (-1) ** i), 0, 255).astype(np.uint8)
        for i, f in enumerate(base)
    ]

    g = np.random.RandomState(0)
    v["noise"] = [
        np.clip(f.astype(np.float32) + g.normal(0, 12, f.shape), 0, 255).astype(np.uint8)
        for f in base
    ]

    # A textured square patch translating across an otherwise real video —
    # legitimate object motion on top of rigid camera motion.
    patch = other_scene_frame[100:196, 100:196].copy()
    dyn = []
    for i, f in enumerate(base):
        f2 = f.copy()
        x = 60 + i * 22
        y = 180 + i * 6
        if y + 96 < H and x + 96 < W:
            f2[y : y + 96, x : x + 96] = patch
        dyn.append(f2)
    v["dynamic_object"] = dyn

    # Semantic morph: crossfade scene A -> scene B (smooth appearance drift,
    # no coherent 3D interpretation at the midpoint).
    fb = cv2.resize(other_scene_frame, (W, H))
    v["morph"] = [
        np.clip(
            (1 - i / (len(base) - 1)) * base[i].astype(np.float32)
            + (i / (len(base) - 1)) * fb.astype(np.float32),
            0, 255,
        ).astype(np.uint8)
        for i in range(len(base))
    ]
    return v


# ---------------------------------------------------------------- dino A/B

def dino_direction_test(worker, frames_rgb):
    """Compare R_dino constructions on one clip.

    implemented : dino(warp(src, flow))  vs feats[1:]   (what the server does)
    corrected   : dino(warp(tgt, flow))  vs feats[:-1]  (standard backward warp)
    unwarped    : feats[:-1]             vs feats[1:]   (no alignment at all)

    Returns mean masked cosine distance for each (lower = better aligned).
    """
    TF = worker.TF
    device = worker.device
    H, W = frames_rgb[0].shape[:2]
    scale = 504.0 / max(H, W)
    H_proc = int(H * scale) // 8 * 8
    W_proc = int(W * scale) // 8 * 8

    frames = torch.stack([
        worker.TVF.resize(
            torch.from_numpy(f).permute(2, 0, 1).float() / 255.0,
            [H_proc, W_proc], antialias=True,
        )
        for f in frames_rgb
    ]).to(device)

    src, tgt = frames[:-1], frames[1:]
    flow = worker._waft_flow_batch(src, tgt)
    feats, ph, pw = worker._dino_extract_batch(frames)
    feats_n = torch.nn.functional.normalize(feats, dim=-1)

    P = len(src)
    ones = torch.ones(P, 1, H_proc, W_proc, device=device)
    valid = TF.interpolate(
        warp_image_batch(ones, flow, device), size=(ph, pw),
        mode="bilinear", align_corners=False,
    )[:, 0] > 0.5

    def masked_cos(warped_imgs, ref_feats_n):
        wf, _, _ = worker._dino_extract_batch(warped_imgs)
        wf_n = torch.nn.functional.normalize(wf, dim=-1)
        cd = 1.0 - (wf_n * ref_feats_n).sum(-1)
        return float((cd * valid).sum() / valid.sum().clamp(min=1))

    implemented = masked_cos(warp_image_batch(src, flow, device), feats_n[1:])
    corrected = masked_cos(warp_image_batch(tgt, flow, device), feats_n[:-1])
    cd_unwarped = 1.0 - (feats_n[:-1] * feats_n[1:]).sum(-1)
    unwarped = float((cd_unwarped * valid).sum() / valid.sum().clamp(min=1))
    flow_mag = float(torch.sqrt((flow ** 2).sum(1)).mean())

    return {
        "implemented": implemented,
        "corrected": corrected,
        "unwarped": unwarped,
        "mean_flow_px": flow_mag,
    }


# ---------------------------------------------------------------- main

def main():
    results = {"ordering": {}, "motion": {}, "dino_dir": {}}
    scenes = list_scenes(3)
    print(f"Scenes: {scenes}", flush=True)

    worker = FastRewardWorker(
        device="cuda",
        model_dir=os.environ.get("GEO_MODEL_DIR", "depth-anything/DA3-LARGE-1.1"),
        process_res=504,
        waft_cfg=os.path.join(WAFT_DIR, "config", "a1", "tar-c-t.json"),
        waft_ckpt=os.path.join(REPO, "checkpoints", "waft", "tar-c-t.pth"),
        dino_model="facebook/dinov2-base",
        use_confidence_gating=USE_CONF,
        use_occlusion_masking=USE_OCC,
        use_dynamic_masking=USE_DYN,
    )
    print(f"use_occlusion_masking={USE_OCC} out={OUT}", flush=True)

    def save():
        with open(OUT, "w") as f:
            json.dump(results, f, indent=2)

    # ---- 1. ordering probes
    for si, scene in enumerate(scenes):
        base = load_frames(scene)
        other = load_frames(scenes[(si + 1) % len(scenes)], n=1, stride=1)[0]
        results["ordering"][scene] = {}
        for name, frames in make_variants(base, other).items():
            t0 = time.time()
            try:
                r = worker.score_video(enc(frames), fps=8.0)
                results["ordering"][scene][name] = {
                    k: r[k] for k in
                    ("mean_R", "mean_r_geo", "mean_r_dino", "min_R", "std_R", "score", "mean_R_long", "mean_r_geo_long", "mean_r_dino_long")
                }
                print(f"[ordering] {scene[:8]} {name:16s} "
                      f"R={r['mean_R']:+.4f} geo={r['mean_r_geo']:+.4f} "
                      f"dino={r['mean_r_dino']:+.4f} ({time.time()-t0:.0f}s)",
                      flush=True)
            except Exception:
                traceback.print_exc()
                results["ordering"][scene][name] = {"error": traceback.format_exc()}
            save()

    # ---- 2. motion sweep (real clips only, varying stride)
    for scene in scenes:
        results["motion"][scene] = {}
        for stride in (1, 2, 4, 8):
            frames = load_frames(scene, stride=stride)
            try:
                r = worker.score_video(enc(frames), fps=8.0)
                results["motion"][scene][f"stride{stride}"] = {
                    k: r[k] for k in ("mean_R", "mean_r_geo", "mean_r_dino", "score", "mean_R_long", "mean_r_geo_long", "mean_r_dino_long")
                }
                print(f"[motion] {scene[:8]} stride={stride} "
                      f"R={r['mean_R']:+.4f} geo={r['mean_r_geo']:+.4f} "
                      f"dino={r['mean_r_dino']:+.4f}", flush=True)
            except Exception:
                traceback.print_exc()
                results["motion"][scene][f"stride{stride}"] = {"error": "failed"}
            save()

    # ---- 3. dino warp-direction A/B
    for scene in scenes if not SKIP_DINO_DIR else []:
        results["dino_dir"][scene] = {}
        for stride in (1, 2, 4, 8):
            frames = load_frames(scene, stride=stride)
            try:
                with torch.no_grad():
                    d = dino_direction_test(worker, frames)
                results["dino_dir"][scene][f"stride{stride}"] = d
                print(f"[dino_dir] {scene[:8]} stride={stride} "
                      f"impl={d['implemented']:.4f} corr={d['corrected']:.4f} "
                      f"unwarped={d['unwarped']:.4f} flow={d['mean_flow_px']:.1f}px",
                      flush=True)
            except Exception:
                traceback.print_exc()
                results["dino_dir"][scene][f"stride{stride}"] = {"error": "failed"}
            save()

    print("DONE", flush=True)
    save()


if __name__ == "__main__":
    main()
