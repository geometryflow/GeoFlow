#!/usr/bin/env python
"""Reward v3 Phase 1: export spatial diagnostic maps for selected videos.

Runs the current reward (occ+dyn masking) with export_maps=True and writes
per-pair PNG overlays + raw arrays + a summary JSON, per
REWARD_V3_EXECUTION_PLAN.md Phase 1. Diagnostic only — scores unchanged.

Usage:
    CUDA_VISIBLE_DEVICES=0 python scripts/reward_v3/export_maps.py \
        [--out artifacts/reward_v3/maps]
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)

from geoflow.reward_server import FastRewardWorker  # noqa: E402
from geoflow.waft_loader import WAFT_DIR  # noqa: E402

GEN = "/home/janackermann/Code/flow_grpo/generations"
DL3DV = "/home/janackermann/Data/DL3DV-10K-Benchmark"

MAP_KEYS = ["epe_norm", "depth_rel_err", "geo_quality", "cos_dist",
            "dyn_mask", "noc_mask", "flow_valid_patches", "conf"]


def load_mp4(path, stride=2, max_frames=41):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 16
    stride = stride if fps >= 12 else 1
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % stride == 0:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        i += 1
        if len(frames) >= max_frames:
            break
    cap.release()
    return frames


def dl3dv_scenes(k):
    out = []
    for d in sorted(os.listdir(DL3DV)):
        if os.path.isdir(os.path.join(DL3DV, d, "nerfstudio", "images_4")):
            out.append(d)
        if len(out) == k:
            break
    return out


def dl3dv_frames(scene, n=41, stride=2, start=60):
    files = sorted(glob.glob(os.path.join(DL3DV, scene, "nerfstudio", "images_4", "*.png")))
    sel = files[start : start + n * stride : stride]
    return [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in sel]


def build_inputs():
    """Video name -> frame list, per the execution plan's Phase-1 inputs."""
    scenes = dl3dv_scenes(2)
    real = dl3dv_frames(scenes[0])
    other = dl3dv_frames(scenes[1], n=1, stride=1)[0]
    H, W = real[0].shape[:2]
    fb = cv2.resize(other, (W, H)).astype(np.float32)
    T = len(real)
    import random
    rng = random.Random(0)
    shuffled = list(real)
    rng.shuffle(shuffled)
    morph = [np.clip((1 - t / (T - 1)) * real[t].astype(np.float32)
                     + (t / (T - 1)) * fb, 0, 255).astype(np.uint8) for t in range(T)]
    patch = other[100:196, 100:196].copy()
    dyn = []
    for i, f in enumerate(real):
        f2 = f.copy()
        x, y = 60 + i * 12, 180 + i * 3
        if y + 96 < H and x + 96 < W:
            f2[y : y + 96, x : x + 96] = patch
        dyn.append(f2)

    inputs = {
        "simmer_va12": load_mp4(f"{GEN}/videoalign/12.mp4"),
        "simmer_va18": load_mp4(f"{GEN}/videoalign/18.mp4"),
        # matched controls: same prompts, different models (not simmering)
        "control_wan12": load_mp4(f"{GEN}/vanilla_wan/12.mp4"),
        "control_wan18": load_mp4(f"{GEN}/vanilla_wan/18.mp4"),
        "control_videorepa": load_mp4(sorted(glob.glob(f"{GEN}/videorepa/dl3dv/*.mp4"))[2]),
        "real_dl3dv": real,
        "probe_static": [real[0].copy() for _ in range(T)],
        "probe_shuffle": shuffled,
        "probe_morph": morph,
        "probe_dynobj": dyn,
    }
    return inputs


def enc(frames):
    return [cv2.imencode(".png", cv2.cvtColor(f, cv2.COLOR_RGB2BGR))[1].tobytes()
            for f in frames]


def colorize(m, vmin=None, vmax=None):
    m = m.astype(np.float32)
    vmin = np.nanmin(m) if vmin is None else vmin
    vmax = np.nanmax(m) if vmax is None else vmax
    n = np.clip((m - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    return cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def overlay(frame_chw, heat_bgr, alpha=0.55):
    img = (np.transpose(frame_chw, (1, 2, 0)) * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    heat = cv2.resize(heat_bgr, (img.shape[1], img.shape[0]))
    return cv2.addWeighted(img, 1 - alpha, heat, alpha, 0)


def stats(m, valid=None):
    m = m.astype(np.float64)
    v = m[valid > 0.5] if valid is not None and valid.shape == m.shape else m.ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    v_sorted = np.sort(v)
    return {
        "mean": float(v.mean()),
        "worst5_mean": float(v_sorted[-max(1, v.size // 20):].mean()),
        "worst10_mean": float(v_sorted[-max(1, v.size // 10):].mean()),
        "spatial_var": float(v.var()),
        "n": int(v.size),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(_REPO, "artifacts", "reward_v3", "maps"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    worker = FastRewardWorker(
        device="cuda",
        waft_cfg=os.path.join(WAFT_DIR, "config", "a1", "tar-c-t.json"),
        waft_ckpt=os.path.join(_REPO, "checkpoints", "waft", "tar-c-t.pth"),
        use_occlusion_masking=True,
        use_dynamic_masking=True,
    )

    summary = {}
    for name, frames in build_inputs().items():
        r = worker.score_video(enc(frames), fps=8.0, export_maps=True)
        maps = r["maps"]
        P = maps["epe_norm"].shape[0]
        # export every 8th pair plus the worst adjacent pair
        worst = int(np.argmin([p["R"] for p in r["pairs"]]))
        sel = sorted(set(list(range(0, P, 8)) + [worst]))

        vid_summary = {"score": r["score"], "mean_R": r["mean_R"],
                       "worst_pair": worst, "pairs": {}}
        for p in sel:
            pdir = os.path.join(args.out, name, f"pair{p:03d}")
            os.makedirs(pdir, exist_ok=True)
            raw = {}
            pair_stats = {}
            for k in MAP_KEYS:
                m = maps.get(k)
                if m is None:
                    continue
                arr = m[p] if m.ndim >= 3 and m.shape[0] in (P, P + 1) else m
                raw[k] = arr
                # valid-region stats: geo maps validated by geo_weights, dino by dino_weights
                valid = None
                if k in ("epe_norm", "depth_rel_err", "geo_quality"):
                    valid = maps["geo_weights"][p]
                elif k == "cos_dist":
                    valid = maps["dino_weights"][p]
                pair_stats[k] = stats(arr, valid)
                hi = 1.0 if k != "epe_norm" else 0.5
                cv2.imwrite(os.path.join(pdir, f"{k}.png"),
                            overlay(maps["frames"][p], colorize(arr, 0, hi)))
            np.savez_compressed(os.path.join(pdir, "raw_maps.npz"), **raw)
            pair_stats["valid_coverage"] = float((maps["geo_weights"][p] > 0).mean())
            pair_stats["dyn_coverage"] = (float(maps["dyn_mask"][p].mean())
                                          if maps.get("dyn_mask") is not None else 0.0)
            vid_summary["pairs"][f"pair{p:03d}"] = pair_stats
        # long-pair spatial maps: same stats, keyed by source frame
        if maps.get("long_cos_dist") is not None:
            L = maps["long_cos_dist"].shape[0]
            vid_summary["long_pairs"] = {}
            for li in range(0, L, 3):
                src = int(maps["long_pair_srcs"][li])
                ldir = os.path.join(args.out, name, f"long{src:03d}")
                os.makedirs(ldir, exist_ok=True)
                lstats = {}
                for k in ("cos_dist", "depth_rel_err", "geo_quality"):
                    arr = maps[f"long_{k}"][li]
                    valid = maps["long_dino_weights"][li] if k == "cos_dist" else maps["long_geo_weights"][li]
                    lstats[k] = stats(arr, valid)
                    cv2.imwrite(os.path.join(ldir, f"{k}.png"),
                                overlay(maps["frames"][src], colorize(arr, 0, 1.0)))
                vid_summary["long_pairs"][f"long{src:03d}"] = lstats
        summary[name] = vid_summary
        print(f"{name:20s} score={r['score']:+.4f} worst_pair={worst} exported {len(sel)} pairs", flush=True)

    with open(os.path.join(os.path.dirname(args.out), "phase1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
