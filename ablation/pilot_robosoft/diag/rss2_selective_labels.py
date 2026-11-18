"""Pseudo-label confidence curve on the corrected labels (label level, evaluation only, no training).

For an aligned-label root, per object, rank the aligned frames by (a) render error (the method's gate), (b) a random number,
(c) the true label error (oracle, uses the withheld corrected labels) and report the label quality of the kept frames
(IoU of pred > 0.05 mm vs GT > 0, contact MAE in mm on the GT contact, rotation / translation error of the label pose) for
keep fractions 0.1 ... 1.0.  usage: rss2_selective_labels.py --json out.json root [root ...]
"""
import argparse, glob, json, math, os.path as osp
from collections import defaultdict
import numpy as np

GT = "/media/hdd/ihsuan/gs_blender/real_filtered_kin"
ap = argparse.ArgumentParser(); ap.add_argument("roots", nargs="+"); ap.add_argument("--json", required=True)
a = ap.parse_args()
res = json.load(open(a.json)) if osp.exists(a.json) else {}
for root in a.roots:
    root = root.rstrip("/"); by = defaultdict(list)
    for pj in sorted(glob.glob(f"{root}/*/session_*/sensor_0000/raw_data/*_pose.json")):
        d = json.load(open(pj))
        if not d.get("rc"):
            continue
        gp = osp.join(GT, osp.relpath(pj, root)); g = json.load(open(gp))
        pred = np.load(pj.replace("_pose.json", "_gt.npy")) * 1000; gd = np.load(gp.replace("_pose.json", "_gt.npy")) * 1000
        pm, gm = pred > 0.05, gd > 0
        iou = float((pm & gm).sum() / max(1, (pm | gm).sum())); cmae = float(np.abs(pred - gd)[gm].mean()) if gm.any() else float("nan")
        rot = abs((math.degrees(d["rotation_euler"][2] - g["rotation_euler"][2]) + 180) % 360 - 180)
        tr = (abs(d["sample_x"] - g["sample_x"]) + abs(d["sample_y"] - g["sample_y"])) * 1e3 / 2
        by[d["obj_name"]].append(dict(err=float(d["render_err"]), iou=iou, cmae=cmae, rot=rot, tr=tr))
    rng = np.random.default_rng(0); out = {}
    for rank in ("render_err", "random", "oracle"):
        out[rank] = {}
        for f in [0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]:
            kept = []
            for o, its in by.items():
                key = {"render_err": [i["err"] for i in its], "random": list(rng.random(len(its))),
                       "oracle": [i["cmae"] if not math.isnan(i["cmae"]) else 1e9 for i in its]}[rank]
                order = np.argsort(key); kept += [its[j] for j in order[:int(round(len(its) * f))]]
            out[rank][str(f)] = {m: float(np.nanmean([k[m] for k in kept])) for m in ("iou", "cmae", "rot", "tr")} | dict(n=len(kept))
    allits = [i for v in by.values() for i in v]
    from scipy.stats import spearmanr
    out["spearman_err_vs_cmae"] = float(spearmanr([i["err"] for i in allits], [i["cmae"] for i in allits], nan_policy="omit")[0])
    res[osp.basename(root)] = out; json.dump(res, open(a.json, "w"), indent=1)
    print(osp.basename(root), len(allits), "frames; spearman", round(out["spearman_err_vs_cmae"], 3))
    for f in ("0.25", "0.5", "0.75", "1.0"):
        if f in out["render_err"]:
            print("  keep", f, " ".join(f"{r}: IoU {out[r][f]['iou']:.3f} cMAE {out[r][f]['cmae']:.3f} rot {out[r][f]['rot']:.2f}" for r in ("render_err", "random", "oracle")))
