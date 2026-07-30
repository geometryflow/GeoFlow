"""Maskless static-route Procrustes TAIL on v1 (Jan's framing: in-place
deformation is part of the static route; catch it with tail statistics)."""
import glob, json, os, sys
import cv2, h5py, numpy as np, torch
import torch.nn.functional as TF
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from flow_bakeoff import RaftTV
from v3_term import batched_procrustes, procrustes_centers
from bp_eval_lib import load_manifest
import gt_formulation_study as G
DS = "artifacts/reward_v3/blenderproc_dataset_v1"
H, W, DEV = 480, 832, "cuda"
FR = (0, 20, 39, 40, 60, 79)
shard, nshard = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARD", 1))
raft = RaftTV()
from geoflow.reward_server import FastRewardWorker
from geoflow.waft_loader import WAFT_DIR
_R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
worker = FastRewardWorker(device=DEV,
    waft_cfg=os.path.join(WAFT_DIR, "config", "a1", "tar-c-t.json"),
    waft_ckpt=os.path.join(_R, "checkpoints", "waft", "tar-c-t.pth"))
rows = [m for m in sorted(load_manifest(DS, split="development"), key=lambda m: m["sequence_id"])
        if m["family"] in ("clean", "rigid_translate", "moving_bend", "bend")]
pys, pxs = procrustes_centers(H, W)
out = open(f"artifacts/reward_v3/object_region_v1/tailsweep_shard{shard}.jsonl", "w")
for m in rows[shard::nshard]:
    sd = os.path.join(DS, os.path.dirname(m["geometry_gt"]))
    fp = sorted(glob.glob(os.path.join(sd, "rgb/*.png")))
    imgs = [cv2.cvtColor(cv2.imread(fp[t]), cv2.COLOR_BGR2RGB) for t in FR]
    with torch.no_grad():
        pred = worker._da3.inference(imgs, export_dir=None,
                                     process_res_method="upper_bound_resize", process_res=504)
    dep = TF.interpolate(torch.from_numpy(pred.depth).float()[None].to(DEV), size=(H, W), mode="nearest")[0]
    sx, sy = W / pred.depth.shape[2], H / pred.depth.shape[1]
    K = pred.intrinsics.copy().astype(np.float64); K[:, 0, :] *= sx; K[:, 1, :] *= sy
    E = np.tile(np.eye(4), (len(FR), 1, 1)); E[:, :3, :] = pred.extrinsics
    c2w = np.linalg.inv(E)
    a, b = 2, 5
    fA = torch.from_numpy(imgs[a]).permute(2,0,1).float().to(DEV)/255
    fB = torch.from_numpy(imgs[b]).permute(2,0,1).float().to(DEV)/255
    fl = raft.flow(fA, fB)
    grid = torch.stack(torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32),
        torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")[::-1], -1)
    pos = grid + fl.permute(1, 2, 0)
    ptsA, dA = G.lift_3d(grid, dep[a], K[a], c2w[a]); eA = G.lift_3d.edge_ok
    ptsB, dB = G.lift_3d(pos, dep[b], K[b], c2w[b]); eB = G.lift_3d.edge_ok
    proc = batched_procrustes(ptsA, ptsB, (dA>0)&(dB>0)&eA&eB).cpu().numpy()
    # static route: exclude GMOS-fired pixels (moving objects); maskless otherwise
    gp = os.path.join("artifacts/reward_v3/motion_masks_v1/gmos_s_default/prob",
                      m["sequence_id"], "00039.png")
    prob = cv2.imread(gp, cv2.IMREAD_GRAYSCALE)
    gmos = np.zeros((H, W), bool)
    if prob is not None:
        if prob.shape != (H, W):
            prob = cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR)
        gmos = (prob >= 128).astype(np.uint8)
    rec = {"sequence_id": m["sequence_id"], "scene_id": m["scene_id"],
           "family": m["family"], "severity_px": float(m.get("achieved_projected_p90_px") or 0)}
    pyc = np.clip(pys.numpy(), 0, H - 1)[:, None]
    pxc = np.clip(pxs.numpy(), 0, W - 1)[None, :]
    for rad in (15, 41, 81, 121):
        ex = cv2.dilate(gmos, np.ones((rad, rad), np.uint8)).astype(bool) \
            if gmos.any() else np.zeros((H, W), bool)
        static_w = ~ex[pyc, pxc]
        vals = np.sort(proc[static_w & np.isfinite(proc)])
        rec[f"r{rad}"] = {
            "n": int(vals.size),
            "p95": float(np.percentile(vals, 95)) if vals.size > 20 else None,
            "p98": float(np.percentile(vals, 98)) if vals.size > 20 else None,
        }
    out.write(json.dumps(rec) + "\n"); out.flush()
print("done", flush=True)
