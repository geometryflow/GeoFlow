#!/usr/bin/env python
"""Reward v3: GT-formulation study (offline, dev split only).

Question: which statistic separates deformation from matched controls given
PERFECT inputs (GT depth, pose, flow)? Establishes the formulation upper
bound before any estimator enters the picture.

Candidates, all computed from chained GT flow:
  acc_residual@k : ||chained position - rigid-predicted position|| at
                   horizon k (temporal integration of the deformation field)
  strain@k       : local non-rigidity of the accumulated displacement field
                   (|log singular values| of the Jacobian) — per-point,
                   immune to spatial dilution
  isometry       : fixed frame-0 neighbor graph (short edges + medium
                   chords), per-edge MAD of median-normalized log distance
                   ratios of 3D-lifted tracks (full-clip horizon)
  normal_change@k: angular change of GT normals along tracks

Inside/outside uses frame-0 instance support (valid for controls too).
Shard with SHARD/NSHARD; resumable.
"""
import glob
import json
import os
import sys
import time

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as TF

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bp_eval_lib import load_manifest  # noqa: E402

DATASET = os.path.join(_REPO, "artifacts", "reward_v3", "blenderproc_dataset_v0")
OUT = os.path.join(_REPO, "artifacts", "reward_v3", "gt_formulation")
H, W = 480, 832
HORIZONS = (8, 20, 40)
GL_FLIP = np.diag([1.0, -1.0, -1.0])
DEV = "cuda"


def load_gt(seq_dir, n):
    depth, poses, fflow, bflow, inst, normals = [], [], [], [], [], []
    K = None
    for i in range(n):
        with h5py.File(os.path.join(seq_dir, "hdf5", f"{i}.hdf5"), "r") as f:
            d = np.array(f["depth"]); depth.append(np.where(d > 1e6, 0, d))
            K = np.array(f["camera_intrinsics"])
            c2w = np.array(f["camera_poses"]); c2w[:3, :3] = c2w[:3, :3] @ GL_FLIP
            poses.append(c2w)
            fflow.append(np.array(f["forward_flow"]))
            bflow.append(np.array(f["backward_flow"]))
            inst.append(np.array(f["instance_segmaps"]))
            normals.append(np.array(f["normals"]))
    return (np.stack(depth).astype(np.float32), K,
            np.stack(poses).astype(np.float64),
            np.stack(fflow).astype(np.float32), np.stack(bflow).astype(np.float32),
            np.stack(inst), np.stack(normals).astype(np.float32))


def sample(field_t, pos):
    """Bilinear-sample (H,W,C) tensor at positions (H,W,2) in pixel coords."""
    g = pos.clone()
    g[..., 0] = 2 * g[..., 0] / (W - 1) - 1
    g[..., 1] = 2 * g[..., 1] / (H - 1) - 1
    out = TF.grid_sample(field_t.permute(2, 0, 1)[None], g[None],
                         mode="bilinear", align_corners=True)
    return out[0].permute(1, 2, 0)


def chain_flow(fflow, bflow, t0, k):
    """Chain forward flow from t0 over k steps with fwd-bwd validity.

    Returns final positions (H,W,2) and validity (H,W)."""
    ys, xs = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32),
                            torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")
    pos = torch.stack([xs, ys], -1)
    valid = torch.ones(H, W, device=DEV, dtype=torch.bool)
    for t in range(t0, t0 + k):
        f = sample(fflow[t], pos)
        newpos = pos + f
        b = sample(bflow[t + 1], newpos)
        fb = torch.linalg.norm(f + b, dim=-1)
        valid &= (fb < 1.0) & (newpos[..., 0] >= 0) & (newpos[..., 0] <= W - 1) \
                 & (newpos[..., 1] >= 0) & (newpos[..., 1] <= H - 1)
        pos = newpos
    return pos, valid


def rigid_predict(depth0, K, pose0, posek):
    """Rigid (camera-only) predicted positions of frame-t0 pixels at t0+k."""
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    pix = np.stack([xs, ys, np.ones_like(xs)], 0).reshape(3, -1).astype(np.float64)
    rays = np.linalg.inv(K) @ pix
    pts_c0 = rays * depth0.reshape(1, -1)
    w2c_k = np.linalg.inv(posek)
    T = (w2c_k @ pose0)
    pts_ck = T[:3, :3] @ pts_c0 + T[:3, 3:4]
    proj = K @ pts_ck
    z = np.maximum(proj[2], 1e-6)
    return np.stack([proj[0] / z, proj[1] / z], -1).reshape(H, W, 2).astype(np.float32), \
           (depth0 > 0)


def lift_3d(pos, depth_t, K, pose_t):
    """3D world points of tracked positions (torch, (H,W,2)->(H,W,3)).

    Depth is sampled NEAREST (bilinear bleeds across object boundaries and
    creates phantom 3D outliers); returns an extra edge-validity mask that
    rejects points on strong depth discontinuities."""
    g = pos.clone()
    g[..., 0] = 2 * g[..., 0] / (W - 1) - 1
    g[..., 1] = 2 * g[..., 1] / (H - 1) - 1
    d = TF.grid_sample(depth_t[None, None], g[None], mode="nearest",
                       align_corners=True)[0, 0]
    gy, gx = torch.gradient(depth_t)
    gmag = torch.sqrt(gy ** 2 + gx ** 2)
    edge = TF.grid_sample(gmag[None, None], g[None], mode="nearest",
                          align_corners=True)[0, 0]
    lift_3d.edge_ok = edge < 0.05  # <5cm/px depth gradient
    x = (pos[..., 0] - K[0, 2]) / K[0, 0] * d
    y = (pos[..., 1] - K[1, 2]) / K[1, 1] * d
    pts_c = torch.stack([x, y, d], -1)
    R = torch.tensor(pose_t[:3, :3], dtype=torch.float32, device=DEV)
    t = torch.tensor(pose_t[:3, 3], dtype=torch.float32, device=DEV)
    return pts_c @ R.T + t, d


def stats_io(arr, valid, support):
    """inside/outside means of an error map given validity + target support."""
    inside = valid & support
    outside = valid & ~support
    r = {}
    r["inside"] = float(arr[inside].mean()) if inside.any() else None
    r["outside"] = float(arr[outside].mean()) if outside.any() else None
    if r["inside"] is not None and r["outside"] is not None:
        r["gap"] = r["inside"] - r["outside"]
    return r


def main():
    shard = int(os.environ.get("SHARD", 0))
    nshard = int(os.environ.get("NSHARD", 1))
    os.makedirs(OUT, exist_ok=True)
    manifest = load_manifest(DATASET, split="development")
    jobs = sorted(manifest, key=lambda m: m["sequence_id"])[shard::nshard]
    out_path = os.path.join(OUT, f"gt_shard{shard}.jsonl")
    done = {json.loads(l)["sequence_id"] for l in open(out_path)} if os.path.exists(out_path) else set()

    fout = open(out_path, "a")
    for m in jobs:
        if m["sequence_id"] in done:
            continue
        t_start = time.time()
        seq_dir = os.path.join(DATASET, os.path.dirname(m["geometry_gt"]))
        meta = json.load(open(os.path.join(seq_dir, "metadata.json")))
        target_id = meta["target_instance_id"]
        N = m["frames"]
        depth, K, poses, fflow, bflow, inst, normals = load_gt(seq_dir, N)
        fflow_t = torch.from_numpy(fflow).to(DEV)
        bflow_t = torch.from_numpy(bflow).to(DEV)
        depth_t = torch.from_numpy(depth).to(DEV)
        support0 = torch.from_numpy(inst[0] == target_id).to(DEV)

        row = {"sequence_id": m["sequence_id"], "family": m["family"],
               "scene_id": m["scene_id"], "is_deformation": bool(m["is_deformation"]),
               "severity_px": m.get("achieved_projected_p90_px"), "cands": {}}

        # ---- acc_residual + strain + normal_change at each horizon, from t0=0
        # and t0 = N-1-k (late window, deformation near max rate)
        for k in HORIZONS:
            for t0 in (0, N - 1 - k):
                pos, valid = chain_flow(fflow_t, bflow_t, t0, k)
                rigid, dvalid = rigid_predict(depth[t0], K, poses[t0], poses[t0 + k])
                rigid_t = torch.from_numpy(rigid).to(DEV)
                res = torch.linalg.norm(pos - rigid_t, dim=-1)
                v = valid & torch.from_numpy(dvalid).to(DEV)
                sup = support0 if t0 == 0 else torch.from_numpy(inst[t0] == target_id).to(DEV)
                key = f"acc_residual@{k}_t{t0}"
                row["cands"][key] = stats_io(res.cpu().numpy(), v.cpu().numpy(), sup.cpu().numpy())

                # strain of accumulated displacement (Jacobian non-rigidity)
                U = (pos - torch.stack(torch.meshgrid(
                    torch.arange(H, device=DEV, dtype=torch.float32),
                    torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")[::-1], -1))
                Ux = torch.gradient(U, dim=1)[0]
                Uy = torch.gradient(U, dim=0)[0]
                J11, J12 = 1 + Ux[..., 0], Uy[..., 0]
                J21, J22 = Ux[..., 1], 1 + Uy[..., 1]
                # singular values of 2x2 J
                a = J11**2 + J12**2 + J21**2 + J22**2
                det = J11 * J22 - J12 * J21
                tmp = torch.sqrt(torch.clamp(a + 2 * det, min=0))
                tmp2 = torch.sqrt(torch.clamp(a - 2 * det, min=0))
                s1, s2 = (tmp + tmp2) / 2, torch.abs(tmp - tmp2) / 2
                strain = torch.abs(torch.log(torch.clamp(s1, 1e-3))) + \
                         torch.abs(torch.log(torch.clamp(s2, 1e-3)))
                # smooth to suppress single-pixel gradient noise at edges
                strain = TF.avg_pool2d(strain[None, None], 5, 1, 2)[0, 0]
                row["cands"][f"strain@{k}_t{t0}"] = stats_io(
                    strain.cpu().numpy(), v.cpu().numpy(), sup.cpu().numpy())

                # normal change along tracks (world frame)
                n0 = torch.from_numpy(normals[t0]).to(DEV)
                nk = sample(torch.from_numpy(normals[t0 + k]).to(DEV), pos)
                R0 = torch.tensor(poses[t0][:3, :3], dtype=torch.float32, device=DEV)
                Rk = torch.tensor(poses[t0 + k][:3, :3], dtype=torch.float32, device=DEV)
                n0w = n0 @ R0.T
                nkw = nk @ Rk.T
                cosang = torch.clamp((n0w * nkw).sum(-1) /
                                     (torch.linalg.norm(n0w, dim=-1) * torch.linalg.norm(nkw, dim=-1) + 1e-6), -1, 1)
                ang = torch.rad2deg(torch.arccos(cosang))
                row["cands"][f"normal_change@{k}_t{t0}"] = stats_io(
                    ang.cpu().numpy(), v.cpu().numpy(), sup.cpu().numpy())

        # ---- isometry over full clip: sparse grid tracks, 3D lift, fixed graph
        step = 8
        ys, xs = np.meshgrid(np.arange(0, H, step), np.arange(0, W, step), indexing="ij")
        pos = torch.stack([torch.from_numpy(xs).float(), torch.from_numpy(ys).float()], -1).to(DEV)
        gh, gw = pos.shape[:2]
        valid = torch.ones(gh, gw, dtype=torch.bool, device=DEV)
        pts_seq = []
        edge_ok = torch.ones(gh, gw, dtype=torch.bool, device=DEV)
        p = pos.clone()
        for t in range(N):
            pts, d = lift_3d(p, depth_t[t], K, poses[t])
            pts_seq.append(pts)
            valid &= d > 0
            edge_ok &= lift_3d.edge_ok
            if t < N - 1:
                f = sample(fflow_t[t], p)
                newp = p + f
                b = sample(bflow_t[t + 1], newp)
                valid &= (torch.linalg.norm(f + b, dim=-1) < 1.0)
                valid &= (newp[..., 0] >= 0) & (newp[..., 0] <= W - 1) & \
                         (newp[..., 1] >= 0) & (newp[..., 1] <= H - 1)
                p = newp
        pts_seq = torch.stack(pts_seq)         # (N, gh, gw, 3)
        sup_g = support0[::step, ::step].to(DEV)
        vflat = valid.reshape(-1)
        eflat = edge_ok.reshape(-1)
        pts = pts_seq.reshape(N, -1, 3)
        supf = sup_g.reshape(-1)
        # fixed frame-0 edges: 4-neighbor short + random medium chords (2-5 cells)
        idx = torch.arange(gh * gw, device=DEV).reshape(gh, gw)
        edges = []
        edges.append(torch.stack([idx[:, :-1].reshape(-1), idx[:, 1:].reshape(-1)], 1))
        edges.append(torch.stack([idx[:-1, :].reshape(-1), idx[1:, :].reshape(-1)], 1))
        g = torch.Generator(device="cpu").manual_seed(0)
        for d in (3, 5):
            edges.append(torch.stack([idx[:, :-d].reshape(-1), idx[:, d:].reshape(-1)], 1))
            edges.append(torch.stack([idx[:-d, :].reshape(-1), idx[d:, :].reshape(-1)], 1))
        E = torch.cat(edges, 0)
        ev = vflat[E[:, 0]] & vflat[E[:, 1]]
        E = E[ev]
        d_t = torch.linalg.norm(pts[:, E[:, 0]] - pts[:, E[:, 1]], dim=-1)  # (N, E)
        logr = torch.log(torch.clamp(d_t, 1e-4) / torch.clamp(d_t[0:1], 1e-4))
        logr = logr - logr.median(dim=1, keepdim=True).values  # common-mode removal
        mad = (logr - logr.median(dim=0, keepdim=True).values).abs().median(dim=0).values
        e_inside = supf[E[:, 0]] & supf[E[:, 1]]
        e_outside = ~supf[E[:, 0]] & ~supf[E[:, 1]]
        row["cands"]["isometry"] = {
            "inside": float(mad[e_inside].mean()) if e_inside.any() else None,
            "outside": float(mad[e_outside].mean()) if e_outside.any() else None,
        }
        if row["cands"]["isometry"]["inside"] is not None and row["cands"]["isometry"]["outside"] is not None:
            row["cands"]["isometry"]["gap"] = row["cands"]["isometry"]["inside"] - row["cands"]["isometry"]["outside"]
        row["n_target_edges"] = int(e_inside.sum())

        # ---- local Procrustes residual: per-window rigid fit (Kabsch) of
        # frame-0 -> frame-k 3D tracks; residual = deformation that no local
        # rigid transform explains. Translation/rotation-invariant by
        # construction (absorbs rigid object motion).
        k = 40
        t0k = N - 1 - k
        p0 = pts_seq[t0k].reshape(-1, 3)
        pk = pts_seq[t0k + k].reshape(-1, 3)
        win = 5  # 5x5 grid cells = 40x40 px windows
        res_map = torch.full((gh, gw), float("nan"), device=DEV)
        for wy in range(0, gh - win + 1, 2):
            for wx in range(0, gw - win + 1, 2):
                sel = idx[wy:wy+win, wx:wx+win].reshape(-1)
                ok_ = vflat[sel] & eflat[sel]
                if ok_.sum() < 8:
                    continue
                a = p0[sel][ok_]; b = pk[sel][ok_]

                def kabsch_resid(a, b):
                    ac, bc = a - a.mean(0), b - b.mean(0)
                    U, S, Vt = torch.linalg.svd(ac.T @ bc)
                    d = torch.sign(torch.det(Vt.T @ U.T))
                    Dm = torch.diag(torch.tensor([1.0, 1.0, float(d)], device=DEV))
                    Rm = Vt.T @ Dm @ U.T
                    return torch.linalg.norm((Rm @ ac.T).T - bc, dim=1)

                r1 = kabsch_resid(a, b)
                keep = r1 <= torch.quantile(r1, 0.7)   # trim worst 30%, refit
                if keep.sum() < 6:
                    continue
                r2 = kabsch_resid(a[keep], b[keep])
                res_map[wy + win//2, wx + win//2] = r2.median()
        valid_r = ~torch.isnan(res_map)
        supw = sup_g & valid_r
        outw = (~sup_g) & valid_r
        row["cands"]["procrustes@40"] = {
            "inside": float(res_map[supw].mean()) if supw.any() else None,
            "outside": float(res_map[outw].mean()) if outw.any() else None,
        }
        c = row["cands"]["procrustes@40"]
        if c["inside"] is not None and c["outside"] is not None:
            c["gap"] = c["inside"] - c["outside"]
        row["elapsed"] = time.time() - t_start
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        iso = row["cands"]["isometry"]["inside"]
        print(f"[shard {shard}] {m['sequence_id']} iso_in={iso if iso is None else round(iso,5)} "
              f"({row['elapsed']:.0f}s)", flush=True)
    fout.close()
    print(f"[shard {shard}] DONE", flush=True)


if __name__ == "__main__":
    main()
