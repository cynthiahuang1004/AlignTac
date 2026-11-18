"""New-object labeling (LOO-3) split on the corrected labels: same rule as make_loo3_split.py, built from real_filtered_kin.

Held-out objects pattern_04_3_lines_angle_2, pattern_31_rod, pattern_33.  Odd frame index = unlabeled pool (pseudo-labeled),
even index = TEST (never trained on).  Writes gs_blender/real_loo3_kin (three objects, all frames), gs_blender/real_loo3_kin_test
(TEST frames with their corrected labels) and ablation/pilot_robosoft/loo3_kin_test_frames.json.  The old-label roots
(real_loo3, real_loo3_test, loo3_test_frames.json) are not touched.  Symlinks keep the shim paths (os.readlink, not realpath).
Output roots must not exist.
"""
import glob, json, os, os.path as osp
G = "/media/hdd/ihsuan/gs_blender"; REAL = f"{G}/real_filtered_kin"
HELD = ["pattern_04_3_lines_angle_2", "pattern_31_rod", "pattern_33"]
os.chdir(osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))))
link = lambda p: os.readlink(p) if osp.islink(p) else p  # noqa: E731


def mirror(root, keep):
    assert not osp.exists(root), root
    n = 0
    for o in HELD:
        for unit in sorted(glob.glob(f"{REAL}/{o}/session_*/sensor_0000")):
            sess = unit.split("/")[-2]; ou = f"{root}/{o}/{sess}/sensor_0000"
            for sub in ("samples", "raw_data", "rgb"):
                os.makedirs(f"{ou}/{sub}", exist_ok=True)
            for name in ("calibration", "id_map.json"):
                if osp.lexists(f"{unit}/{name}"):
                    os.symlink(link(f"{unit}/{name}"), f"{ou}/{name}")
            os.symlink(link(f"{osp.dirname(unit)}/session.json"), f"{root}/{o}/{sess}/session.json")
            for png in sorted(glob.glob(f"{unit}/samples/*.png")):
                idx = osp.basename(png)[:4]
                if not keep(int(idx)):
                    continue
                for src in (f"samples/{idx}.png", f"raw_data/{idx}_gt.npy", f"raw_data/{idx}_pose.json", f"rgb/{idx}.png"):
                    if osp.lexists(f"{unit}/{src}"):
                        os.symlink(link(f"{unit}/{src}"), f"{ou}/{src}")
                n += 1
    return n


n_all = mirror(f"{G}/real_loo3_kin", lambda i: True)
n_test = mirror(f"{G}/real_loo3_kin_test", lambda i: i % 2 == 0)
frames = [f"{o}/{png.split('/')[-4]}/sensor_0000/{int(osp.basename(png)[:4]):04d}"
          for o in HELD for png in sorted(glob.glob(f"{REAL}/{o}/session_*/sensor_0000/samples/*.png")) if int(osp.basename(png)[:4]) % 2 == 0]
json.dump({"root": "merged roots real_kinloo3_merge_*", "rule": "held-out objects: even frame index = TEST (never trained on); odd = unlabeled pool",
           "frames": frames}, open("ablation/pilot_robosoft/loo3_kin_test_frames.json", "w"), indent=0)
print(f"real_loo3_kin: {n_all} frames; real_loo3_kin_test: {n_test} frames; exclude list {len(frames)}")
