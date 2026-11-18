"""Render-error gate on an existing aligned-mesh label root (no new fitting).

For each object, the aligned frames ("rc": true in the pose json) are ranked by their stored render error
("render_err", the same quantity pseudo_label_rc.py --keep-frac ranks by). The lowest --keep-frac keep their mesh
depth label; the others keep the aligned pose but are marked "rc_pose": true instead of "rc" (data option
real.dense_mask_keys: [rc_pose] then masks their dense loss). True labels and everything else are linked unchanged.
The source root is never modified; the output root must not exist.

--rank random / oracle (controls for the confidence study): rank by a seeded random number, or by the TRUE label error
(contact MAE of the aligned label against --gt, the withheld corrected labels; evaluation-only knowledge, never part of the method).

usage: python ablation/pilot_robosoft/diag/rss2_gate_aligned_root.py --src <al root> --out <new root> [--keep-frac 0.5]
         [--rank render_err|random|oracle] [--seed 0] [--gt /media/hdd/ihsuan/gs_blender/real_filtered_kin]
"""
import argparse, glob, json, os, os.path as osp
# symlink targets are copied as written (not resolved): the disks behind /media/hdd and /media/hdd2 swap across reboots
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--keep-frac", type=float, default=0.5)
ap.add_argument("--rank", default="render_err", choices=["render_err", "random", "oracle"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gt", default="/media/hdd/ihsuan/gs_blender/real_filtered_kin")
a = ap.parse_args()
import numpy as np
rng = np.random.default_rng(a.seed)


def score(d, pj):
    if a.rank == "render_err":
        return float(d["render_err"])
    if a.rank == "random":
        return float(rng.random())
    g = np.load(osp.join(a.gt, osp.relpath(pj, src)).replace("_pose.json", "_gt.npy")); m = g > 0
    return float(np.abs(np.load(pj.replace("_pose.json", "_gt.npy")) - g)[m].mean()) if m.any() else 1e9
src, out = a.src.rstrip("/"), a.out.rstrip("/")
assert osp.isdir(src) and not osp.exists(out), (src, out)

items = defaultdict(list)   # obj -> [(err, pose json path)]
for pj in sorted(glob.glob(osp.join(src, "*", "session_*", "sensor_0000", "raw_data", "*_pose.json"))):
    d = json.load(open(pj))
    if d.get("rc"):
        items[pj.split("/")[-5]].append((score(d, pj), pj))
keep = set()
for o, its in items.items():
    its.sort(key=lambda t: t[0]); keep.update(p for _, p in its[:int(round(len(its) * a.keep_frac))])

n = dict(kept=0, gated=0, other=0)
for root, dirs, files in os.walk(src, followlinks=False):
    rel = osp.relpath(root, src); od = osp.join(out, rel) if rel != "." else out
    os.makedirs(od, exist_ok=True)
    for d in list(dirs):                       # symlinked dirs (rgb, merged sessions) are linked, not walked
        if osp.islink(osp.join(root, d)):
            os.symlink(os.readlink(osp.join(root, d)), osp.join(od, d)); dirs.remove(d)
    for f in files:
        sp = osp.join(root, f); op = osp.join(od, f)
        if f.endswith("_pose.json") and root.endswith("raw_data"):
            d = json.load(open(sp))
            if d.get("rc") and sp not in keep:
                d.pop("rc"); d["rc_pose"] = True; json.dump(d, open(op, "w")); n["gated"] += 1; continue
            n["kept" if d.get("rc") else "other"] += 1
        os.symlink(os.readlink(sp) if osp.islink(sp) else sp, op)   # keep the shim paths (mount points swap across reboots)
json.dump(dict(src=src, keep_frac=a.keep_frac, rank=a.rank, seed=a.seed, **n), open(osp.join(out, "gate_manifest.json"), "w"), indent=1)
print(out, n)
