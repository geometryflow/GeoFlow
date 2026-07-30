import glob, json, os, sys
import cv2, h5py, numpy as np, torch
sys.path.insert(0, "scripts/reward_v3")
from flow_bakeoff import RaftTV
from v3_term import strain_map
from bp_eval_lib import load_manifest
DS = "artifacts/reward_v3/blenderproc_dataset_v1"
DEV = "cuda"
shard, nshard = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARD", 1))
raft = RaftTV()
rows = [m for m in sorted(load_manifest(DS, split="development"), key=lambda m: m["sequence_id"])
        if m["family"] in ("clean", "rigid_translate", "moving_bend", "bend")]
out = open(f"artifacts/reward_v3/object_region_v1/strain_{os.environ.get('MASK_SOURCE', 'oracle')}_shard{shard}.jsonl", "w")
for m in rows[shard::nshard]:
    sd = os.path.join(DS, os.path.dirname(m["geometry_gt"]))
    tid = json.load(open(os.path.join(sd, "metadata.json")))["target_instance_id"]
    fp = sorted(glob.glob(os.path.join(sd, "rgb/*.png")))
    im = {t: torch.from_numpy(cv2.cvtColor(cv2.imread(fp[t]), cv2.COLOR_BGR2RGB)).permute(2,0,1).float().to(DEV)/255
          for t in (39, 79)}
    fl = raft.flow(im[39], im[79])
    st = strain_map(fl)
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
        mask = torch.from_numpy(gmask39 if msrc == "gmos" else oracle).to(DEV)
    core = torch.from_numpy(cv2.erode(mask.cpu().numpy().astype(np.uint8), np.ones((5,5),np.uint8))).bool().to(DEV)
    vals = st[core]
    out.write(json.dumps({"sequence_id": m["sequence_id"], "scene_id": m["scene_id"],
        "family": m["family"], "severity_px": float(m.get("achieved_projected_p90_px") or 0),
        "strain_p90": float(torch.quantile(vals, 0.9)) if vals.numel() > 50 else None,
        "strain_mean": float(vals.mean()) if vals.numel() > 50 else None}) + "\n")
    out.flush()
print("done", flush=True)
