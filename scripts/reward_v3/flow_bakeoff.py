#!/usr/bin/env python
"""Reward v3: long-baseline flow-model bakeoff on the BlenderProc benchmark.

Question: is there a better flow source than direct WAFT for the
long-horizon deformation formulations?

Models: waft (incumbent), raft_tv (torchvision RAFT-Large), roma (RoMa
dense matcher). Per sequence and horizon k in {8, 20, 40} (late window):
  - masked EPE vs the exact GT correspondence (chained GT flow, valid where
    fwd-bwd consistent) — global and inside-target
  - strain_direct separation statistics (the shipping-relevant signal)
Dev split, severities {1,4,16} + controls. SHARD/NSHARD; resumable.
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as TF

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bp_eval_lib import load_manifest  # noqa: E402
import gt_formulation_study as G  # noqa: E402
from degradation_ladder import strain_at  # noqa: E402

DATASET = os.path.join(_REPO, "artifacts", "reward_v3", "blenderproc_dataset_v0")
OUT = os.path.join(_REPO, "artifacts", "reward_v3", "flow_bakeoff")
H, W = 480, 832
SEVERITIES = (1.0, 4.0, 16.0)
HORIZONS = (8, 20, 40)
DEV = "cuda"


class WaftFlow:
    name = "waft"

    def __init__(self):
        from geoflow.reward_server import FastRewardWorker
        from geoflow.waft_loader import WAFT_DIR
        self.w = FastRewardWorker(
            device=DEV,
            waft_cfg=os.path.join(WAFT_DIR, "config", "a1", "tar-c-t.json"),
            waft_ckpt=os.path.join(_REPO, "checkpoints", "waft", "tar-c-t.pth"))

    def flow(self, imA_t, imB_t):
        with torch.no_grad():
            return self.w._waft_flow_batch(imA_t[None], imB_t[None])[0]


class RaftTV:
    name = "raft_tv"

    def __init__(self):
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        self.m = raft_large(weights=Raft_Large_Weights.C_T_SKHT_K_V2).to(DEV).eval()

    def flow(self, imA_t, imB_t):
        with torch.no_grad():
            out = self.m((imA_t[None] * 2 - 1), (imB_t[None] * 2 - 1))
        return out[-1][0]


class RomaFlow:
    name = "roma"

    def __init__(self):
        from romatch import roma_outdoor
        # the compiled local_corr kernel is not installed; use torch fallback
        self.m = roma_outdoor(device=DEV, use_custom_corr=False)
        from PIL import Image
        self.Image = Image

    def flow(self, imA_t, imB_t):
        A = self.Image.fromarray((imA_t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        B = self.Image.fromarray((imB_t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        warp, certainty = self.m.match(A, B, device=DEV)
        if warp.dim() == 4:      # batched output
            warp, certainty = warp[0], certainty[0]
        hm, wm = warp.shape[:2]
        # left half of warp grid: A->B correspondence in normalized coords
        wA = warp[:, : wm // 2]
        certainty = certainty[:, : wm // 2]
        coordsB = wA[..., 2:]
        xB = (coordsB[..., 0] + 1) / 2 * (W - 1)
        yB = (coordsB[..., 1] + 1) / 2 * (H - 1)
        ys = torch.linspace(0, H - 1, hm, device=DEV)[:, None].expand(hm, wm // 2)
        xs = torch.linspace(0, W - 1, wm // 2, device=DEV)[None].expand(hm, wm // 2)
        fl = torch.stack([xB - xs, yB - ys], 0)
        fl = TF.interpolate(fl[None], size=(H, W), mode="bilinear", align_corners=True)[0]
        cert = TF.interpolate(certainty[None, None, :, : wm // 2], size=(H, W),
                              mode="bilinear", align_corners=True)[0, 0]
        self.last_cert = cert
        return fl


class AllTrackerFlow:
    name = "alltracker"

    def __init__(self):
        import sys as _sys
        _sys.path.insert(0, "/home/janackermann/Code/alltracker")
        from nets.alltracker import Net
        self.m = Net(seqlen=16)
        sd = torch.hub.load_state_dict_from_url(
            "https://huggingface.co/aharley/alltracker/resolve/main/alltracker.pth",
            map_location="cpu")
        self.m.load_state_dict(sd["model"], strict=True)
        self.m.to(DEV).eval()
        for p_ in self.m.parameters():
            p_.requires_grad_(False)

    def flow_window(self, frames_list):
        """Dense flow anchor->last frame of the window (frames in [0,1])."""
        imgs = torch.stack(frames_list)[None] * 255.0   # (1,T,3,H,W)
        with torch.no_grad():
            full_flows, full_visconfs, _, _ = self.m.forward_sliding(
                imgs, iters=4, sw=None, is_training=False)
        self.last_visconf = full_visconfs[0, -1].to(DEV)
        return full_flows[0, -1].to(DEV)                         # (2,H,W)


def main():
    shard = int(os.environ.get("SHARD", 0))
    nshard = int(os.environ.get("NSHARD", 1))
    model_name = os.environ.get("FLOW_MODEL", "waft")
    os.makedirs(OUT, exist_ok=True)
    manifest = load_manifest(DATASET, split="development")
    jobs = [m for m in sorted(manifest, key=lambda m: m["sequence_id"])
            if (not m["is_deformation"])
            or any(abs(m["achieved_projected_p90_px"] - s) < 0.5 for s in SEVERITIES)]
    jobs = jobs[shard::nshard]
    out_path = os.path.join(OUT, f"{model_name}_shard{shard}.jsonl")
    done = {json.loads(l)["sequence_id"] for l in open(out_path)} if os.path.exists(out_path) else set()

    model = {"waft": WaftFlow, "raft_tv": RaftTV, "roma": RomaFlow, "alltracker": AllTrackerFlow}[model_name]()

    fout = open(out_path, "a")
    for m in jobs:
        if m["sequence_id"] in done:
            continue
        t_start = time.time()
        seq_dir = os.path.join(DATASET, os.path.dirname(m["geometry_gt"]))
        meta = json.load(open(os.path.join(seq_dir, "metadata.json")))
        target_id = meta["target_instance_id"]
        N = m["frames"]
        _, _, _, fflow, bflow, inst, _ = G.load_gt(seq_dir, N)
        fflow_t = torch.from_numpy(fflow).to(DEV)
        bflow_t = torch.from_numpy(bflow).to(DEV)
        files = sorted(glob.glob(os.path.join(seq_dir, "rgb", "*.png")))
        frames = {i: torch.from_numpy(
            cv2.cvtColor(cv2.imread(files[i]), cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().to(DEV) / 255.0
            for i in range(N)}

        row = {"sequence_id": m["sequence_id"], "family": m["family"],
               "scene_id": m["scene_id"], "is_deformation": bool(m["is_deformation"]),
               "severity_px": m.get("achieved_projected_p90_px"), "horizons": {}}
        for k in HORIZONS:
            t0 = N - 1 - k
            t1 = time.time()
            if hasattr(model, "flow_window"):
                fl = model.flow_window([frames[t] for t in range(t0, t0 + k + 1)])
            else:
                fl = model.flow(frames[t0], frames[t0 + k])      # (2, H, W)
            dt = time.time() - t1
            grid = torch.stack(torch.meshgrid(
                torch.arange(H, device=DEV, dtype=torch.float32),
                torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")[::-1], -1)
            pos = grid + fl.permute(1, 2, 0)
            # exact reference correspondence: chained GT flow
            ref_pos, ref_valid = G.chain_flow(fflow_t, bflow_t, t0, k)
            epe = torch.linalg.norm(pos - ref_pos, dim=-1)
            sup = torch.from_numpy(inst[t0] == target_id).to(DEV)
            v = ref_valid
            hrow = {
                "flow_seconds": dt,
                "epe_median": float(epe[v].median()),
                "epe_p90": float(torch.quantile(epe[v].float(), 0.9)),
                "epe_inside_median": float(epe[v & sup].median()) if (v & sup).any() else None,
            }
            ones = torch.ones(H, W, device=DEV, dtype=torch.bool)
            st = strain_at(pos, ones)
            hrow["strain"] = G.stats_io(st.cpu().numpy(), ones.cpu().numpy(), sup.cpu().numpy())
            row["horizons"][str(k)] = hrow
        row["elapsed"] = time.time() - t_start
        fout.write(json.dumps(row) + "\n")
        fout.flush()
        print(f"[{model_name} shard {shard}] {m['sequence_id']} "
              f"epe40={row['horizons']['40']['epe_median']:.2f} ({row['elapsed']:.0f}s)", flush=True)
    fout.close()
    print(f"[{model_name} shard {shard}] DONE", flush=True)


if __name__ == "__main__":
    main()
