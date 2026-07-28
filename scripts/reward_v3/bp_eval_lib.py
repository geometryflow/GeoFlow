"""Shared helpers for BlenderProc reward evaluation (Reward v3 Step 2-3).

Kept import-light and CPU-only so the unit tests run without GPU/models.
"""
import json
import os

import numpy as np

CONTROL_OF = {
    "bend": "clean",
    "twist": "clean",
    "bulge": "clean",
    "uniform_scale": "clean",
    "moving_bend": "rigid_translate",
    "wall_bend": "wall_clean",
}
ERROR_MAPS = ("epe_norm", "depth_rel_err", "cos_dist")
QUALITY_MAPS = ("geo_quality",)


def load_manifest(root, split=None):
    out = []
    for line in open(os.path.join(root, "manifest.jsonl")):
        m = json.loads(line)
        if split is None or m["split"] == split:
            out.append(m)
    return out


def control_sequence_id(manifest, seq):
    """Matched control sequence id for a deformation sequence (same scene)."""
    ctrl_family = CONTROL_OF.get(seq["family"])
    if ctrl_family is None:
        return None
    for m in manifest:
        if m["scene_id"] == seq["scene_id"] and m["family"] == ctrl_family:
            return m["sequence_id"]
    return None


def tail_stats(arr, valid, kind, fracs=(0.05, 0.10)):
    """Weighted tail statistics with the correct direction per map kind.

    Error maps: the worst tail is the LARGEST values.
    Quality maps: the worst tail is the SMALLEST values.
    `valid` is a same-shape weight array (fractional weights allowed).
    """
    a = np.asarray(arr, dtype=np.float64).ravel()
    w = np.asarray(valid, dtype=np.float64).ravel()
    keep = np.isfinite(a) & (w > 0)
    a, w = a[keep], w[keep]
    if a.size == 0 or w.sum() <= 0:
        return None
    descending = kind in ERROR_MAPS
    order = np.argsort(-a if descending else a)
    a, w = a[order], w[order]
    cw = np.cumsum(w)
    total = cw[-1]
    out = {"mean": float((a * w).sum() / total), "weight": float(total)}
    for f in fracs:
        k = np.searchsorted(cw, f * total) + 1
        sl = slice(0, min(k, a.size))
        out[f"worst{int(f*100)}"] = float((a[sl] * w[sl]).sum() / w[sl].sum())
    return out


def mask_to_pixel(mask, h, w):
    """Nearest-neighbour resize of a binary mask to a pixel-map grid."""
    import cv2
    return cv2.resize(mask.astype(np.uint8), (w, h),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def mask_to_patch_occupancy(mask, ph, pw):
    """Area-pooled fractional occupancy of a binary mask on a patch grid.

    A small target must not vanish: occupancy is the exact mean of mask
    pixels falling in each patch cell (values in [0, 1]).
    """
    m = np.asarray(mask, dtype=np.float64)
    H, W = m.shape
    ys = (np.arange(H) * ph // H).astype(np.int64)
    xs = (np.arange(W) * pw // W).astype(np.int64)
    occ = np.zeros((ph, pw), dtype=np.float64)
    cnt = np.zeros((ph, pw), dtype=np.float64)
    np.add.at(occ, (ys[:, None].repeat(W, 1), xs[None, :].repeat(H, 0)), m)
    np.add.at(cnt, (ys[:, None].repeat(W, 1), xs[None, :].repeat(H, 0)), 1.0)
    return occ / np.maximum(cnt, 1.0)


def inside_outside(arr, weights, target, kind):
    """Inside/outside-target statistics for one map.

    target: same-shape float array in [0,1] (binary for pixel maps,
    fractional occupancy for patch maps). weights: validity weights.
    """
    w_in = weights * target
    w_out = weights * (1.0 - target)
    s_in = tail_stats(arr, w_in, kind)
    s_out = tail_stats(arr, w_out, kind)
    out = {"inside": s_in, "outside": s_out}
    if s_in and s_out:
        gap = (s_in["mean"] - s_out["mean"]) if kind in ERROR_MAPS else (s_out["mean"] - s_in["mean"])
        out["gap"] = float(gap)
        denom = abs(s_out["mean"]) + 1e-9
        out["ratio"] = float((s_in["mean"] + 1e-9) / denom) if kind in ERROR_MAPS else \
                       float((s_out["mean"] + 1e-9) / (abs(s_in["mean"]) + 1e-9))
    return out


# ---------------------------------------------------------------- F8 plumbing

import hashlib


def config_hash(config: dict) -> str:
    return hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


class ResultWriter:
    """Config-safe, resumable JSONL result writer (review finding F8).

    Refuses to append to a result set produced under a different config;
    resume key is (config_hash, sequence_id); readers dedup + verify.
    """

    def __init__(self, out_dir, name, config: dict, shard=0):
        os.makedirs(out_dir, exist_ok=True)
        self.h = config_hash(config)
        cfg_path = os.path.join(out_dir, f"{name}.config.json")
        if os.path.exists(cfg_path):
            existing = json.load(open(cfg_path))
            if existing["config_hash"] != self.h:
                raise RuntimeError(
                    f"Config mismatch for {name}: existing "
                    f"{existing['config_hash']} vs new {self.h}. "
                    "Use a new name or delete the stale result set.")
        else:
            with open(cfg_path, "w") as f:
                json.dump({"config_hash": self.h, "config": config}, f, indent=2)
        self.path = os.path.join(out_dir, f"{name}.shard{shard}.jsonl")
        self.done = set()
        if os.path.exists(self.path):
            for line in open(self.path):
                r = json.loads(line)
                if r.get("_config_hash") == self.h:
                    self.done.add(r["sequence_id"])
        self._f = open(self.path, "a")

    def write(self, row: dict):
        row["_config_hash"] = self.h
        self._f.write(json.dumps(row) + "\n")
        self._f.flush()
        self.done.add(row["sequence_id"])

    def close(self):
        self._f.close()


def load_results(out_dir, name):
    """Read all shards of a result set; dedup by sequence_id; verify hash."""
    cfg = json.load(open(os.path.join(out_dir, f"{name}.config.json")))
    h = cfg["config_hash"]
    rows = {}
    import glob as _glob
    for p in sorted(_glob.glob(os.path.join(out_dir, f"{name}.shard*.jsonl"))):
        for line in open(p):
            r = json.loads(line)
            if r.get("_config_hash") != h:
                raise RuntimeError(f"Foreign config row in {p}")
            rows[r["sequence_id"]] = r
    return rows, cfg["config"]
