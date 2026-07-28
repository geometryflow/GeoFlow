#!/usr/bin/env python
"""Q1 region experiment: ANALYSIS PASS (labels join here; CPU only).

Implements exactly the predeclared design (REWARD_V3_RESULTS.md section 13):
robust normalization learned from the 15 dev control sequences only, fixed
unweighted score, D1 pairwise labels at tau in {0.5, 1, 2} px, F1 gates
(AUPRC >= 5x prevalence, top-5 target rank, control FPR at z >= 3).
Horizon slopes are computed as DIAGNOSTICS only.
"""
import json
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bp_eval_lib import CONTROL_OF, load_results  # noqa: E402

OUT = os.path.join(_REPO, "artifacts", "reward_v3", "region_experiment")
DG = os.path.join(_REPO, "artifacts", "reward_v3", "dense_gt")
ANCHORS = (0, 20, 39)
HORIZONS = (8, 20, 40)
TAUS = (0.5, 1.0, 2.0)
LABEL_MIN_PX = 100
Z_FPR = 3.0
D1_GATES = {"support_iou": (0.995, True), "coverage_eroded": (0.99, True),
            "endpoint_median_err": (0.25, False), "endpoint_p95_err": (1.0, False),
            "depth_median_rel_err": (0.02, False)}


def average_precision(labels, scores):
    """AP = mean of precision at each positive, ranked by score desc."""
    order = np.argsort(-scores)
    y = labels[order]
    if y.sum() == 0:
        return None
    cum_tp = np.cumsum(y)
    prec = cum_tp / (np.arange(len(y)) + 1)
    return float(prec[y.astype(bool)].mean())


def d1_pass(gates):
    for k, (thr, ge) in D1_GATES.items():
        if k not in gates:
            continue
        v = gates[k]
        if (ge and v < thr) or (not ge and v > thr):
            return False
    return True


def region_labels(delta_mag, regions, taus):
    """(R, n_tau) counts of pixels >= tau inside each window -> positive flags."""
    ii = {t: np.pad((delta_mag >= t).astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
          for t in taus}
    out = np.zeros((len(regions), len(taus)), bool)
    for ri, (s, x, y) in enumerate(regions):
        for ti, t in enumerate(taus):
            I = ii[t]
            n = I[y + s, x + s] - I[y, x + s] - I[y + s, x] - I[y, x]
            out[ri, ti] = n >= LABEL_MIN_PX
    return out


def main():
    rows, cfg = load_results(OUT, "features")
    print(f"{len(rows)} sequences, feature schema {cfg['schema_version']}")
    d1 = {39: load_results(DG, "pairs_h40")[0],
          0: load_results(DG, "pairs_h40_a0")[0],
          20: load_results(DG, "pairs_h40_a20")[0]}

    data = {}
    regions = None
    for sid, r in sorted(rows.items()):
        z = np.load(os.path.join(_REPO, r["features_npz"]))
        if regions is None:
            regions = z["regions"]
        assert (z["regions"] == regions).all()
        data[sid] = dict(r, features=z["features"])
    scales = regions[:, 0]

    # ---- D1 gate check / exclusions (deformation sequences need labels)
    excluded = []
    for sid, r in data.items():
        for a in ANCHORS:
            g = d1[a].get(sid)
            if g is None or not d1_pass(g["gates"]):
                excluded.append((sid, a, None if g is None else g["gates"]))
    if excluded:
        print(f"EXCLUDED {len(excluded)} (sequence, anchor) label sets failing D1 gates:")
        for e in excluded[:10]:
            print("  ", e[0], "a=", e[1])
    excl_seq = {e[0] for e in excluded}

    # ---- normalization from controls only: per (channel, horizon, scale)
    ctrl = [d for sid, d in data.items() if not d["is_deformation"]]
    assert len(ctrl) == 15, f"expected 15 dev controls, got {len(ctrl)}"
    med = np.zeros((3, 3, len(np.unique(scales))))
    mad = np.zeros_like(med)
    uscales = np.unique(scales)
    for ci in range(3):
        for ki in range(3):
            for si, s in enumerate(uscales):
                v = np.concatenate([d["features"][:, scales == s, ki, ci].ravel()
                                    for d in ctrl])
                v = v[np.isfinite(v)]
                med[ci, ki, si] = np.median(v)
                mad[ci, ki, si] = np.median(np.abs(v - med[ci, ki, si]))

    def zscore(f):
        z = np.full_like(f, np.nan)
        for ci in range(3):
            for ki in range(3):
                for si, s in enumerate(uscales):
                    m = scales == s
                    z[:, m, ki, ci] = (f[:, m, ki, ci] - med[ci, ki, si]) / \
                                      (1.4826 * mad[ci, ki, si] + 1e-6)
        return z

    for d in data.values():
        z = zscore(d["features"])                       # (3, R, 3, 3)
        nf = np.isfinite(z).sum((2, 3))
        score = np.nanmean(np.nanmean(z, axis=3), axis=2)
        score[nf < 5] = np.nan
        d["z"] = z
        d["score"] = score                              # (3 anchors, R)
        # diagnostics: horizon slope per channel (least squares over k)
        ks = np.array(HORIZONS, float)
        d["slope"] = np.full((3, len(regions), 3), np.nan, np.float32)
        for ci in range(3):
            v = d["z"][..., ci]                          # (3, R, 3)
            fin = np.isfinite(v).all(-1)
            if fin.any():
                kc = ks - ks.mean()
                d["slope"][..., ci][fin] = (v[fin] * kc).sum(-1) / (kc ** 2).sum()

    # ---- labels for deformation sequences
    for sid, d in data.items():
        if sid in excl_seq:
            continue
        lab = np.zeros((3, len(regions), len(TAUS)), bool)
        if d["is_deformation"]:
            for ai, a in enumerate(ANCHORS):
                g = d1[a][sid]
                npz = np.load(os.path.join(DG, "pairs_h40" if a == 39 else f"pairs_h40_a{a}",
                                           sid, f"a{g['a']}_b{g['b']}.npz"))
                lab[ai] = region_labels(npz["delta_magnitude_px"], regions, TAUS)
        d["labels"] = lab

    # ---- control FPR (global)
    n_fp = sum(1 for d in ctrl if np.nanmax(d["score"]) >= Z_FPR)
    print(f"\ncontrol FPR gate: {n_fp}/15 controls with max z >= {Z_FPR} "
          f"-> {'PASS' if n_fp == 0 else 'FAIL'}")
    ctrl_max = sorted(round(float(np.nanmax(d['score'])), 2) for d in ctrl)
    print(f"  control per-seq max z: {ctrl_max}")

    # ---- per-family gates
    report = {"excluded": [(s, a) for s, a, _ in excluded], "control_fpr": n_fp,
              "control_max_z": ctrl_max, "families": {}}
    fams = sorted({d["family"] for d in data.values() if d["is_deformation"]})
    for fam in fams:
        defs = {sid: d for sid, d in data.items()
                if d["family"] == fam and sid not in excl_seq}
        ctrl_fam = [d for d in ctrl if d["family"] == CONTROL_OF[fam]]
        pool_s, pool_y = [], []
        for d in list(defs.values()) + ctrl_fam:
            sc = d["score"].ravel()
            ok = np.isfinite(sc)
            lab = d.get("labels")
            y = lab[..., 1].ravel() if (d["is_deformation"] and lab is not None) \
                else np.zeros(len(sc), bool)
            pool_s.append(sc[ok])
            pool_y.append(y[ok])
        S, Y = np.concatenate(pool_s), np.concatenate(pool_y)
        prev = Y.mean()
        ap = average_precision(Y, S)
        g1 = ap is not None and prev > 0 and ap >= 5 * prev

        # top-5 per sequence -> scene -> family
        scene_hits = {}
        for sid, d in defs.items():
            sc = d["score"].ravel()
            lab = d["labels"][..., 1].ravel()
            ok = np.isfinite(sc)
            idx = np.argsort(-sc[ok])[:5]
            hit = bool(lab[ok][idx].any())
            scene_hits.setdefault(d["scene_id"], []).append(hit)
        scenes_pass = {s: sum(h) >= 3 for s, h in scene_hits.items()}
        g2 = sum(scenes_pass.values()) >= 4

        report["families"][fam] = {
            "n_regions": int(len(Y)), "prevalence": float(prev),
            "auprc": ap, "auprc_gate": bool(g1),
            "scene_hits": {s: f"{sum(h)}/{len(h)}" for s, h in scene_hits.items()},
            "top5_gate": bool(g2),
            "passes": bool(g1 and g2 and n_fp == 0),
        }
        print(f"\n{fam}: prev={prev:.4f} AUPRC={ap if ap is None else round(ap,4)} "
              f"(gate {'PASS' if g1 else 'FAIL'}) top5 scenes "
              f"{report['families'][fam]['scene_hits']} (gate {'PASS' if g2 else 'FAIL'}) "
              f"-> {'PASS' if report['families'][fam]['passes'] else 'FAIL'}")

        # diagnostics (reported, not gated)
        for ti, t in enumerate(TAUS):
            ys = np.concatenate([d["labels"][..., ti].ravel()[np.isfinite(d["score"].ravel())]
                                 for d in defs.values()])
            ss = np.concatenate([d["score"].ravel()[np.isfinite(d["score"].ravel())]
                                 for d in defs.values()])
            ap_t = average_precision(ys, ss)
            report["families"][fam][f"auprc_tau{t}_defonly"] = ap_t
        sl_pos = np.concatenate([d["slope"][d["labels"][..., 1]].ravel() for d in defs.values()])
        sl_neg = np.concatenate([d["slope"][~d["labels"][..., 1]].ravel() for d in defs.values()])
        report["families"][fam]["slope_diag"] = {
            "pos_median": float(np.nanmedian(sl_pos)) if sl_pos.size else None,
            "neg_median": float(np.nanmedian(sl_neg))}

    with open(os.path.join(OUT, "gate_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    n_pass = sum(f["passes"] for f in report["families"].values())
    print(f"\n=== VERDICT: {n_pass}/{len(fams)} families pass; "
          f"route ships only at 5/5 ===")


if __name__ == "__main__":
    main()
