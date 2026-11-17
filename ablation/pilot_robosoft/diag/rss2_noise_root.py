"""Controlled label-error root: mesh labels at the ground-truth contact state plus known pose noise.

Label-error -> student-error experiment (RSS round 2, D30).  Takes an aligned-label root (default the K = 25 one) and,
for every aligned frame ("rc": true), replaces its label by the mesh depth at the corrected kinematic GT state
(real_filtered_kin, same relative path) perturbed by Gaussian noise: theta + N(0, s_rot deg), x / y + N(0, s_trans mm);
the press depth stays at the GT value.  Labeled, validation and all other files are linked unchanged (shim paths kept),
so the only difference to the AlignTac student is the label error of the pool frames.  With s = 0 this is the
oracle-pose mesh label.  The source root is never modified; the output root must not exist.

usage: python ablation/pilot_robosoft/diag/rss2_noise_root.py --src <al root> --out <new root> --rot 2 --trans 0.5 [--seed 0]
"""
import argparse, glob, json, math, os, os.path as osp, sys
import numpy as np

ROOT = osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))
sys.path.insert(0, osp.join(ROOT, "scripts"))
import build_real_filtered_new as B  # noqa: E402

B.VIEW = 0.017502                       # stored session-1 frames cover the full gel view
B.use_exact_zmap = lambda name: True    # exact rasterization, as rss2_relabel.py built the corrected GT (s = 0 reproduces it)
GT = "/media/hdd/ihsuan/gs_blender/real_filtered_kin"
CACHE = osp.join(ROOT, "outputs", "zmap_exact_cache")   # exact rasterization is a slow per-face loop: compute once per object
_get = B.get_zmap


def get_zmap_cached(name):
    if name not in B._zmap:
        cp = osp.join(CACHE, name + ".npz")
        if osp.exists(cp):
            c = np.load(cp); B._zmap[name] = (c["z"], c["LO"], c["BB"], float(c["PPM"]), int(c["RS"]))
        else:
            r = _get(name); os.makedirs(CACHE, exist_ok=True)
            np.savez(cp + ".tmp.npz", z=r[0], LO=r[1], BB=r[2], PPM=r[3], RS=r[4]); os.replace(cp + ".tmp.npz", cp)
    return B._zmap[name]


B.get_zmap = get_zmap_cached

if len(sys.argv) > 1 and sys.argv[1] == "--precompute":    # usage: rss2_noise_root.py --precompute obj ...
    for o in sys.argv[2:]:
        get_zmap_cached(o); print("cached", o, flush=True)
    sys.exit(0)

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--rot", type=float, required=True, help="noise std, deg")
ap.add_argument("--trans", type=float, required=True, help="noise std per axis, mm")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
src, out = a.src.rstrip("/"), a.out.rstrip("/")
assert osp.isdir(src) and not osp.exists(out), (src, out)
rng = np.random.default_rng(a.seed)


def quality(pred, gt):   # same as pseudo_label_rc.quality: IoU of (pred > 0.05 mm) vs (gt > 0), MAE (mm) on the GT contact
    pm, gm = pred > 0.05, gt > 0
    return float((pm & gm).sum() / max(1, (pm | gm).sum())), float(np.abs(pred - gt)[gm].mean()) if gm.any() else float("nan")


n = dict(noised=0, other=0, missing_gt=0); q = []
for root, dirs, files in os.walk(src, followlinks=False):
    rel = osp.relpath(root, src); od = osp.join(out, rel) if rel != "." else out
    os.makedirs(od, exist_ok=True)
    for d in list(dirs):
        if osp.islink(osp.join(root, d)):
            os.symlink(os.readlink(osp.join(root, d)), osp.join(od, d)); dirs.remove(d)
    done = set()
    for f in sorted(files, key=lambda f: (not f.endswith("_pose.json"), f)):   # pose files first: they decide which depth files are replaced
        if f in done:
            continue
        sp = osp.join(root, f)
        if f.endswith("_pose.json") and root.endswith("raw_data"):
            d = json.load(open(sp))
            gp = osp.join(GT, osp.relpath(sp, src))
            if d.get("rc") and osp.exists(gp):
                g = json.load(open(gp)); obj = d["obj_name"]
                th = g["rotation_euler"][2] + math.radians(rng.normal(0, a.rot)) if a.rot > 0 else g["rotation_euler"][2]
                x = g["sample_x"] * 1e3 + (rng.normal(0, a.trans) if a.trans > 0 else 0.0)
                y = g["sample_y"] * 1e3 + (rng.normal(0, a.trans) if a.trans > 0 else 0.0)
                p = g["sample_z"] * 1e3
                dep = B.gt_depth_mm(obj, th, x, y, p)
                np.save(osp.join(od, f.replace("_pose.json", "_gt.npy")), (dep / 1000).astype(np.float32))
                json.dump({"obj_name": obj, "sample_x": x * 1e-3, "sample_y": y * 1e-3, "sample_z": p * 1e-3,
                           "rotation_euler": [0.0, 0.0, th], "rc": True, "noise": [a.rot, a.trans]}, open(osp.join(od, f), "w"))
                gd = np.load(gp.replace("_pose.json", "_gt.npy")) * 1000
                q.append(quality(dep, gd) + (abs((math.degrees(th - g["rotation_euler"][2]) + 180) % 360 - 180),
                                             (abs(x - g["sample_x"] * 1e3) + abs(y - g["sample_y"] * 1e3)) / 2))
                done.add(f.replace("_pose.json", "_gt.npy")); n["noised"] += 1; continue
            if d.get("rc"):
                n["missing_gt"] += 1
            n["other"] += 1
        os.symlink(os.readlink(sp) if osp.islink(sp) else sp, osp.join(od, f))
qa = np.array(q)
stats = dict(src=src, rot=a.rot, trans=a.trans, seed=a.seed, **n,
             label_iou=float(qa[:, 0].mean()), label_cmae_mm=float(np.nanmean(qa[:, 1])),
             label_rot_deg=float(qa[:, 2].mean()), label_trans_mm=float(qa[:, 3].mean()))
json.dump(stats, open(osp.join(out, "noise_manifest.json"), "w"), indent=1)
print(json.dumps(stats))
