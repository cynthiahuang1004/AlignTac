"""Test-time pose refinement with a K-shot aligner on any real root (e.g. sensor B), pose only.

Same refinement as eval_pose_refine.py (model pose at best_pose.pt, press depth = max of the best_depth.pt
prediction, then `iters` aligner steps against the object mesh), but the gel view of the stored frames is a
parameter (sensor B: 0.012 m) and only the given root is evaluated.  Evaluation only; nothing is trained.

usage: python ablation/pilot_robosoft/diag/rss2_ttr_pose.py --view 0.012 --root <root> --fixed-crop 1.0 --json <json> --tag <tag> \
         run:prefix:aligner.pt ...

Per-frame errors go to outputs/rss2_ttr_frames/<prefix><run>__<tag>.npz (obj, signed rot deg and trans mm before / after),
and the JSON entry gets success rates (fraction of frames with |rot| < 1 / 2 / 5 deg, before and after alignment).
--backfill-frames: also evaluate keys already in the JSON whose frame file is missing; their JSON entry is NOT changed
(only the frame file is written, and the recomputed mean is printed next to the stored one as a check).
"""
import argparse, contextlib, copy, io, json, math, os, os.path as osp, sys
import numpy as np, torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))
sys.path.insert(0, ROOT); sys.path.insert(0, osp.join(ROOT, "scripts")); sys.path.insert(0, osp.join(ROOT, "scripts", "tactile_render"))
from pseudo_label_rc import B  # noqa: E402
from train_aligner import Aligner, refine  # noqa: E402
from vistacfusion.data.dataset import SimVisuoTactileDataset  # noqa: E402
from vistacfusion.engine.train import load_checkpoint  # noqa: E402
from vistacfusion.models.model import build_model  # noqa: E402
from vistacfusion.utils.config import merge_configs  # noqa: E402

OUT = osp.join(ROOT, "runs")


@torch.no_grad()
def run_split(mp, md, A, ds, dev, iters):
    rows = []; i0 = 0
    for b in DataLoader(ds, batch_size=32, num_workers=4):
        n = len(b["tactile"]); units = [ds.samples[i0 + j] for j in range(n)]; i0 += n
        x = b["tactile"].to(dev); oid = b["object"].to(dev)
        se2 = mp(x, x, config="tactile", object_ids=oid)["se2"].float().cpu()
        dep = md(x, x, config="tactile", object_ids=oid)["depth"][:, 0].float().clamp(min=0).amax((1, 2)).cpu()
        objs = [u.split("/")[-3] for u, _ in units]
        half = [ds.unit_meta[u]["half"] * 1e3 for u, _ in units]
        img = torch.from_numpy(np.stack([np.array(Image.open(osp.join(u, "samples", f"{s:04d}.png")).convert("RGB"), np.float32).transpose(2, 0, 1) / 127.5 - 1
                                         for u, s in units])).to(dev)
        p0 = torch.tensor([[math.atan2(float(se2[j, 1]), float(se2[j, 0])), float(se2[j, 2]) * half[j], float(se2[j, 3]) * half[j],
                            float(dep[j].clamp(0.3, 1.6))] for j in range(n)], device=dev)
        p1 = refine(A, objs, img, p0.clone(), dev, iters=iters)
        for j, (u, s) in enumerate(units):
            P = json.load(open(osp.join(u, "raw_data", f"{s:04d}_pose.json")))
            g = (P["rotation_euler"][2], P["sample_x"] * 1e3, P["sample_y"] * 1e3)
            def e(p):
                return ((math.degrees(float(p[0]) - g[0]) + 180) % 360 - 180, (abs(float(p[1]) - g[1]) + abs(float(p[2]) - g[2])) / 2)
            rows.append((objs[j],) + e(p0[j]) + e(p1[j]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run:prefix:aligner_path")
    ap.add_argument("--root", required=True)
    ap.add_argument("--view", type=float, required=True)
    ap.add_argument("--fixed-crop", type=float, default=None)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--train-yaml", default="ablation/pilot_robosoft/train_pilot_e50.yaml")
    ap.add_argument("--json", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--frames-dir", default="outputs/rss2_ttr_frames")
    ap.add_argument("--backfill-frames", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT); dev = a.device; B.VIEW = a.view
    res = json.load(open(a.json)) if osp.exists(a.json) else {}
    for spec in a.runs:
        run, prefix, apath = spec.split(":")
        key = f"{prefix}{run}/{a.tag}"
        fp = osp.join(a.frames_dir, f"{prefix}{run}__{a.tag}.npz")
        if key in res and not (a.backfill_frames and not osp.exists(fp)):
            print("skip", key); continue
        import re
        base = re.sub(r'(_seed\d+)+$', '', run)
        cfg = merge_configs("ablation/encoder/tac_sitr_single.yaml", a.train_yaml, f"ablation/pilot_robosoft/data_{base}.yaml")
        with contextlib.redirect_stdout(io.StringIO()):
            old = SimVisuoTactileDataset(cfg, cfg.image_size, augment=False, split="val", data_section="real")
            c2 = copy.deepcopy(cfg); c2["real"]["root"] = a.root; c2["real"]["val_every"] = 1
            c2["real"].pop("test_objects", None); c2["real"].pop("exclude_frames", None)
            if a.fixed_crop is not None:
                c2["fixed_crop"] = a.fixed_crop
            ds = SimVisuoTactileDataset(c2, cfg.image_size, augment=False, split="all", data_section="real", shared_obj_map=old._obj_to_id)
            mp = build_model(cfg).to(dev).eval(); load_checkpoint(osp.join(OUT, prefix + run, "best_pose.pt"), mp, device=dev)
            md = build_model(cfg).to(dev).eval(); load_checkpoint(osp.join(OUT, prefix + run, "best_depth.pt"), md, device=dev)
        A = Aligner().to(dev).eval(); A.load_state_dict(torch.load(apath, map_location=dev))
        for o in sorted({u.split("/")[-3] for u, _ in ds.samples}):
            B.get_zmap(o)
        rows = run_split(mp, md, A, ds, dev, a.iters)
        v = np.array([r[1:] for r in rows], float)
        os.makedirs(a.frames_dir, exist_ok=True)
        np.savez(fp + ".tmp.npz", obj=np.array([r[0] for r in rows]), rot0=v[:, 0], trans0=v[:, 1], rot1=v[:, 2], trans1=v[:, 3])
        os.replace(fp + ".tmp.npz", fp)
        if key in res:   # backfill: frame file only, stored entry untouched
            print(f"{key:50s} frames saved; rot_al stored {res[key]['rot_al']:.3f} recomputed {np.abs(v[:, 2]).mean():.3f}", flush=True)
            continue
        r = dict(n=len(rows), rot=float(np.abs(v[:, 0]).mean()), rot_al=float(np.abs(v[:, 2]).mean()),
                 rot_med=float(np.median(np.abs(v[:, 0]))), rot_med_al=float(np.median(np.abs(v[:, 2]))),
                 trans_mm=float(v[:, 1].mean()), trans_mm_al=float(v[:, 3].mean()), view=a.view, iters=a.iters,
                 **{f"lt{t}{sfx}": float((np.abs(v[:, c]) < t).mean()) for t in (1, 2, 5) for sfx, c in (("", 0), ("_al", 2))}, root=a.root, aligner=apath)
        res[key] = r; json.dump(res, open(a.json, "w"), indent=1)
        print(f"{key:50s} n={r['n']} rot {r['rot']:.2f} -> {r['rot_al']:.2f} (med {r['rot_med']:.2f} -> {r['rot_med_al']:.2f}) "
              f"trans {r['trans_mm']:.2f} -> {r['trans_mm_al']:.2f} mm", flush=True)


if __name__ == "__main__":
    main()
