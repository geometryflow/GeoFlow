"""First use of the articulation dataset: current strain + Procrustes, UNTUNED.

Region = oracle arm support (union of link ids, 3px eroded), frames 39->79.
Reports raw scores; no motion matching, no thresholds (per the handoff)."""
import glob, json, os, sys
import cv2, h5py, numpy as np, torch
import torch.nn.functional as TF
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from flow_bakeoff import RaftTV
from v3_term import batched_procrustes, procrustes_centers, strain_map
import gt_formulation_study as G
DS = "artifacts/reward_v3/articulation_dataset_v0"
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
rows = [json.loads(l) for l in open(os.path.join(DS, "manifest.jsonl"))]
rows = sorted([r for r in rows if r["split"] == "development"],
              key=lambda r: r["sequence_id"])
pys, pxs = procrustes_centers(H, W)
out = open(f"artifacts/reward_v3/articulation_dataset_v0/firstuse_shard{shard}.jsonl", "w")
for m in rows[shard::nshard]:
    sd = os.path.join(DS, "sequences", m["sequence_id"])
    meta = json.load(open(os.path.join(sd, "metadata.json")))
    ids = list(meta["part_instance_ids"].values())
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
    st = strain_map(fl)
    grid = torch.stack(torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32),
        torch.arange(W, device=DEV, dtype=torch.float32), indexing="ij")[::-1], -1)
    pos = grid + fl.permute(1, 2, 0)
    ptsA, dA = G.lift_3d(grid, dep[a], K[a], c2w[a]); eA = G.lift_3d.edge_ok
    ptsB, dB = G.lift_3d(pos, dep[b], K[b], c2w[b]); eB = G.lift_3d.edge_ok
    proc = batched_procrustes(ptsA, ptsB, (dA>0)&(dB>0)&eA&eB).cpu().numpy()
    with h5py.File(os.path.join(sd, "hdf5/39.hdf5")) as f:
        seg = np.array(f["instance_segmaps"])
    mask = np.isin(seg, ids)
    core = cv2.erode(mask.astype(np.uint8), np.ones((7,7),np.uint8)).astype(bool)
    sv = st.cpu().numpy()[core]
    inm = core[np.clip(pys.numpy(),0,H-1)[:,None], np.clip(pxs.numpy(),0,W-1)[None,:]]
    pv = proc[inm & np.isfinite(proc)]
    out.write(json.dumps({"sequence_id": m["sequence_id"], "scene_id": m["scene_id"],
        "profile": m["articulation_profile"], "family": m["corruption_family"],
        "severity_px": m["severity_px"],
        "strain_p90": float(np.percentile(sv, 90)) if sv.size > 50 else None,
        "proc_p90": float(np.percentile(pv, 90)) if pv.size >= 8 else None}) + "\n")
    out.flush()
print("done", flush=True)
