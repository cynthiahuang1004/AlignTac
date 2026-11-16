"""Aligned-mesh label error decomposition: which pose component limits the depth labels? (K given as argv[1])"""
import glob, json, math, os.path as osp, sys, numpy as np
sys.path.insert(0, "scripts"); import build_real_filtered_new as B; B.VIEW = 0.017502
G = "/media/hdd/ihsuan/gs_blender"; K = sys.argv[1]; R = f"{G}/real_pseudo_kin_k{K}_al"; GT = f"{G}/real_filtered_kin"
def cm(p, g):   # contact MAE (mm) over GT contact pixels + IoU, quality() convention (pred > 0.05, gt > 0)
    a, b = p > 0.05, g > 0; return float(np.abs(p - g)[b].mean()) if b.any() else np.nan, float((a & b).sum() / max((a | b).sum(), 1))
rows = []; rep = None; YS = 1
for pj in sorted(glob.glob(f"{R}/*/session_000/sensor_0000/raw_data/*_pose.json"))[::3]:
    a = json.load(open(pj))
    if not a.get("rc"): continue
    rel = pj[len(R):]; g = json.load(open(GT + rel)); obj = a["obj_name"]
    gd = np.load(GT + rel.replace("_pose.json", "_gt.npy")) * 1e3; ld = np.load(pj.replace("_pose.json", "_gt.npy")) * 1e3
    ta, tg = a["rotation_euler"][2], g["rotation_euler"][2]
    xa, ya, za = a["sample_x"] * 1e3, a["sample_y"] * 1e3, a["sample_z"] * 1e3; xg, yg, zg = g["sample_x"] * 1e3, g["sample_y"] * 1e3, g["sample_z"] * 1e3
    if rep is None: rep = float(np.abs(B.gt_depth_mm(obj, tg, xg, YS * yg, zg) - gd).mean()); r2 = float(np.abs(B.gt_depth_mm(obj, ta, xa, ya, za) - ld).mean())
    full = cm(ld, gd); gz = cm(B.gt_depth_mm(obj, ta, xa, ya, zg), gd); gxy = cm(B.gt_depth_mm(obj, tg, xg, yg, za), gd)
    dth = math.degrees(math.atan2(math.sin(ta - tg), math.cos(ta - tg)))
    rows.append([abs(dth), (abs(xa - xg) + abs(ya - yg)) / 2, za - zg, *full, *gz, *gxy])
r = np.array(rows); print(f"K={K}: {len(r)} aligned frames (every 3rd); GT re-render mean err {rep:.2e} mm, label re-render mean err {r2:.2e} mm")
print(f"pose error: |rot| {r[:,0].mean():.2f} deg, trans {r[:,1].mean():.3f} mm, press (aligned - GT) mean {r[:,2].mean():+.3f} mm, |press| {np.abs(r[:,2]).mean():.3f} mm")
print(f"label cMAE / IoU            : {np.nanmean(r[:,3]):.3f} / {r[:,4].mean():.3f}")
print(f"  with the GT press depth   : {np.nanmean(r[:,5]):.3f} / {r[:,6].mean():.3f}")
print(f"  with the GT rot + xy      : {np.nanmean(r[:,7]):.3f} / {r[:,8].mean():.3f}")
