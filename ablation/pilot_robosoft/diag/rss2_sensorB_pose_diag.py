"""Sensor B (GelSlim 4.0) pose diagnosis: why does rotation stay near 8 deg for every method and budget?

Per-frame pose errors of sensor-B students on a root (default: the paper's test root), written to a JSON:
per object mean / median rotation error, error modulo 180 deg (two-fold symmetry), modulo 90 deg, signed bias,
and translation error in mm.  Same model building and data loading as eval_cross_session.py (pose at the given
checkpoint).  Evaluation only; nothing is trained.

usage: python ablation/pilot_robosoft/diag/rss2_sensorB_pose_diag.py --out <json> [--root R] [--ckpt best_pose.pt] run:prefix ...
"""
import argparse, contextlib, copy, io, json, math, os.path as osp, re, sys
import numpy as np, torch
from torch.utils.data import DataLoader
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from eval_cross_session import OUT, TRAIN
from vistacfusion.data.dataset import SimVisuoTactileDataset
from vistacfusion.engine.train import load_checkpoint
from vistacfusion.models.model import build_model
from vistacfusion.utils.config import merge_configs

HALF_MM = 20.5   # trans_l1 units -> mm (normalized by half the gel view)


def wrap(a, period):
    return np.abs((a + period / 2) % period - period / 2)


@torch.no_grad()
def per_frame(model, ds, device, batch):
    rows = []
    for b in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=4):
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        out = model(b["rgb"], b["tactile"], config="tactile", object_ids=b.get("object"))
        se2, gt = out["se2"].float(), b["pose"].float()
        ang_p = torch.atan2(se2[:, 1], se2[:, 0]); ang_g = torch.atan2(gt[:, 1], gt[:, 0])
        d = torch.rad2deg(torch.atan2(torch.sin(ang_p - ang_g), torch.cos(ang_p - ang_g)))
        te = (se2[:, 2:] - gt[:, 2:]).abs().sum(1) * HALF_MM   # same convention as trans_l1 * 20.5
        for i in range(se2.shape[0]):
            rows.append(dict(obj=int(b["object"][i]), err=float(d[i]), gt_deg=float(torch.rad2deg(ang_g[i])),
                             pred_deg=float(torch.rad2deg(ang_p[i])), trans_mm=float(te[i])))
    return rows


def summarize(rows, id2name):
    e = np.array([r["err"] for r in rows]); t = np.array([r["trans_mm"] for r in rows])
    s = dict(n=len(rows), rot_mean=float(np.abs(e).mean()), rot_med=float(np.median(np.abs(e))),
             rot_mod180=float(wrap(e, 180).mean()), rot_mod90=float(wrap(e, 90).mean()),
             frac_gt30=float((np.abs(e) > 30).mean()), frac_lt5=float((np.abs(e) < 5).mean()),
             rot_trim95=float(np.sort(np.abs(e))[:int(0.95 * len(e))].mean()), trans_mm=float(t.mean()), per_object={})
    for o in sorted({r["obj"] for r in rows}):
        eo = np.array([r["err"] for r in rows if r["obj"] == o]); to = np.array([r["trans_mm"] for r in rows if r["obj"] == o])
        g = np.array([r["gt_deg"] for r in rows if r["obj"] == o])
        s["per_object"][id2name.get(o, str(o))] = dict(
            n=len(eo), rot_mean=float(np.abs(eo).mean()), rot_med=float(np.median(np.abs(eo))), bias=float(np.median(eo)),
            rot_mod180=float(wrap(eo, 180).mean()), rot_mod90=float(wrap(eo, 90).mean()), frac_gt30=float((np.abs(eo) > 30).mean()),
            trans_mm=float(to.mean()), gt_range=[float(g.min()), float(g.max())])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--root", default="/media/hdd/ihsuan/gs_blender/real_gelslim40_test_mesh")
    ap.add_argument("--fixed-crop", type=float, default=1.0)
    ap.add_argument("--ckpt", default="best_pose.pt")
    ap.add_argument("--model", default="ablation/encoder/tac_sitr_single.yaml")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tag", default="test")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.load(open(a.out)) if osp.exists(a.out) else {}
    for spec in a.runs:
        run, prefix = spec.split(":")
        key = f"{prefix}{run}/{a.tag}/{a.ckpt}"
        if key in res:
            print("skip", key); continue
        base = re.sub(r'(_seed\d+)+$', '', run)
        cfg = merge_configs(a.model, TRAIN, f"ablation/pilot_robosoft/data_{base}.yaml")
        with contextlib.redirect_stdout(io.StringIO()):
            old = SimVisuoTactileDataset(cfg, cfg.image_size, augment=False, split="val", data_section="real")
            omap = old._obj_to_id
            c2 = copy.deepcopy(cfg); c2["real"]["root"] = a.root; c2["real"]["val_every"] = 1; c2["fixed_crop"] = a.fixed_crop
            c2["real"].pop("test_objects", None); c2["real"].pop("exclude_frames", None)
            ds = SimVisuoTactileDataset(c2, cfg.image_size, augment=False, split="all", data_section="real", shared_obj_map=omap)
            model = build_model(cfg).to(a.device).eval(); load_checkpoint(osp.join(OUT, prefix + run, a.ckpt), model, device=a.device)
        rows = per_frame(model, ds, a.device, a.batch)
        s = summarize(rows, {v: k for k, v in omap.items()}); s["frames"] = rows
        res[key] = s; json.dump(res, open(a.out, "w"))
        print(f"{key:60s} n={s['n']} rot {s['rot_mean']:.2f} med {s['rot_med']:.2f} mod180 {s['rot_mod180']:.2f} "
              f"mod90 {s['rot_mod90']:.2f} >30deg {100*s['frac_gt30']:.1f}% trim95 {s['rot_trim95']:.2f} trans {s['trans_mm']:.2f}mm", flush=True)


if __name__ == "__main__":
    main()
