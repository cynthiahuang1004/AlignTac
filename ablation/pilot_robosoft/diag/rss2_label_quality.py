"""Label quality of pseudo-label roots against the corrected kinematic GT (real_filtered_kin), same metric as
rss2_noise_root.py (IoU of label > 0.05 mm vs GT > 0, contact MAE in mm on the GT contact, pose errors).
For aligned frames ("rc") also reports the label re-rendered with exact rasterization at the same pose
(the GT was built with exact rasterization; the stored pseudo labels use the per-face minimum).
usage: python ablation/pilot_robosoft/diag/rss2_label_quality.py --json out.json root_name ...
"""
import argparse, glob, json, math, os.path as osp, sys
import numpy as np
ROOT = osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))
sys.path.insert(0, osp.join(ROOT, "scripts"))
import build_real_filtered_new as B  # noqa: E402
B.VIEW = 0.017502
G = "/media/hdd/ihsuan/gs_blender"; GT = f"{G}/real_filtered_kin"; CACHE = osp.join(ROOT, "outputs", "zmap_exact_cache")
EX = {}
def exact(o, th, x, y, p):
    if o not in EX:
        c = np.load(osp.join(CACHE, o + ".npz")); EX[o] = (c["z"], c["LO"], c["BB"], float(c["PPM"]), int(c["RS"]))
    keep = B._zmap.get(o); B._zmap[o] = EX[o]
    try:
        return B.gt_depth_mm(o, th, x, y, p)
    finally:
        if keep is None: B._zmap.pop(o)
        else: B._zmap[o] = keep
def quality(pred, gt):
    pm, gm = pred > 0.05, gt > 0
    return float((pm & gm).sum() / max(1, (pm | gm).sum())), float(np.abs(pred - gt)[gm].mean()) if gm.any() else float("nan")
ap = argparse.ArgumentParser(); ap.add_argument("roots", nargs="+"); ap.add_argument("--json", required=True); ap.add_argument("--stride", type=int, default=1)
a = ap.parse_args()
res = json.load(open(a.json)) if osp.exists(a.json) else {}
for r in a.roots:
    rows = {"rc": [], "rc_pose": [], "pseudo": []}
    for pj in sorted(glob.glob(f"{G}/{r}/*/session_*/sensor_0000/raw_data/*_pose.json"))[::a.stride]:
        d = json.load(open(pj)); k = "rc" if d.get("rc") else "rc_pose" if d.get("rc_pose") else "pseudo" if (d.get("pseudo") or d.get("teacher_pose")) else None
        gp = pj.replace(f"{G}/{r}/", f"{GT}/")
        if k is None or not osp.exists(gp):
            continue
        g = json.load(open(gp)); gd = np.load(gp.replace("_pose.json", "_gt.npy")) * 1000
        ld = np.load(pj.replace("_pose.json", "_gt.npy")) * 1000 if osp.exists(pj.replace("_pose.json", "_gt.npy")) else None
        th, x, y, p = d["rotation_euler"][2], d["sample_x"] * 1e3, d["sample_y"] * 1e3, d["sample_z"] * 1e3
        rot = abs((math.degrees(th - g["rotation_euler"][2]) + 180) % 360 - 180)
        tr = (abs(x - g["sample_x"] * 1e3) + abs(y - g["sample_y"] * 1e3)) / 2
        q1 = quality(ld, gd) if ld is not None and ld.shape == gd.shape else (np.nan, np.nan)
        q2 = quality(exact(d["obj_name"], th, x, y, p), gd) if k == "rc" else (np.nan, np.nan)
        rows[k].append(q1 + q2 + (rot, tr))
    out = {}
    for k, v in rows.items():
        if not v: continue
        v = np.array(v)
        out[k] = dict(n=len(v), iou=float(np.nanmean(v[:, 0])), cmae=float(np.nanmean(v[:, 1])), iou_exact=float(np.nanmean(v[:, 2])),
                      cmae_exact=float(np.nanmean(v[:, 3])), rot=float(v[:, 4].mean()), trans=float(v[:, 5].mean()))
        print(f"{r:34s} {k:8s} n={len(v):5d} IoU {out[k]['iou']:.3f} cMAE {out[k]['cmae']:.3f} | exact {out[k]['iou_exact']:.3f} {out[k]['cmae_exact']:.3f} | rot {out[k]['rot']:.2f} trans {out[k]['trans']:.2f}", flush=True)
    res[r] = out; json.dump(res, open(a.json, "w"), indent=1)
