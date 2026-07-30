"""Object-region Procrustes residual on v1 (static in-place ladder rung)."""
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
out = open(f"artifacts/reward_v3/object_region_v1/proc_{os.environ.get('MASK_SOURCE', 'oracle')}_shard{shard}.jsonl", "w")
for m in rows[shard::nshard]:
    sd = os.path.join(DS, os.path.dirname(m["geometry_gt"]))
    tid = json.load(open(os.path.join(sd, "metadata.json")))["target_instance_id"]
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
    a, b = 2, 5   # frames 39, 79
    fA = torch.from_numpy(imgs[a]).permute(2,0,1).float().to(DEV)/255
    fB = torch.from_numpy(imgs[b]).permute(2,0,1).float().to(DEV)/255
    fl = raft.flow(fA, fB)
    grid = torch.stack(torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32),
        torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")[::-1], -1)
    pos = grid + fl.permute(1, 2, 0)
    ptsA, dA = G.lift_3d(grid, dep[a], K[a], c2w[a]); eA = G.lift_3d.edge_ok
    ptsB, dB = G.lift_3d(pos, dep[b], K[b], c2w[b]); eB = G.lift_3d.edge_ok
    proc = batched_procrustes(ptsA, ptsB, (dA>0)&(dB>0)&eA&eB).cpu().numpy()
    msrc = os.environ.get("MASK_SOURCE", "oracle")
    if msrc == "gmos":
        import glob as _g
        pp = os.path.join("artifacts/reward_v3/motion_masks_v1/gmos_s_default/prob",
                          m["sequence_id"], "00039.png")
        prob = cv2.imread(pp, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        if prob.shape != (480, 832):
            prob = cv2.resize(prob, (832, 480), interpolation=cv2.INTER_LINEAR)
        gmask39 = prob >= 0.5
    with h5py.File(os.path.join(sd, "hdf5/39.hdf5")) as f:
        oracle = np.array(f["instance_segmaps"]) == tid
        base = gmask39 if msrc == "gmos" else oracle
        mask = cv2.erode(base.astype(np.uint8), np.ones((5,5),np.uint8)).astype(bool)
    inm = mask[np.clip(pys.numpy(),0,H-1)[:,None], np.clip(pxs.numpy(),0,W-1)[None,:]]
    vals = proc[inm & np.isfinite(proc)]
    out.write(json.dumps({"sequence_id": m["sequence_id"], "scene_id": m["scene_id"],
        "family": m["family"], "severity_px": float(m.get("achieved_projected_p90_px") or 0),
        "proc_p90": float(np.percentile(vals, 90)) if vals.size >= 8 else None,
        "n": int(vals.size)}) + "\n")
    out.flush()
print("done", flush=True)
