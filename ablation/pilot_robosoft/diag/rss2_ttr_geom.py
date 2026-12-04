"""Contact geometry after test-time alignment (TTA): does refining the pose with the aligner also give better depth?

For every frame of a test root, the same TTA as rss2_ttr_pose.py (pose from best_pose.pt, press depth = max of the
best_depth.pt prediction, `iters` aligner steps against the object mesh) gives a refined pose p1 = (theta, x, y, press).
The contact geometry after TTA is the object mesh rendered at p1 (exact rasterization, as the GT), passed through
the dataset's fixed center crop, compared with the GT on the same grid and with the same metrics as
eval_cross_session.py (IoU of depth > 0.05 mm vs GT > 0, per-frame mean; cMAE in mm pooled over GT contact pixels).
Rows per run: the student's own depth prediction (best_depth.pt), the mesh rendered at the student's pose before TTA (p0),
the mesh at the TTA pose (p1), and the mesh at the GT pose (renderer ceiling, should be ~1.0 IoU / ~0 cMAE).
Evaluation only; nothing is trained, existing JSON keys are skipped.

usage: python ablation/pilot_robosoft/diag/rss2_ttr_geom.py --view 0.017502 --root <root> [--fixed-crop 1.0] --json <json> --tag <tag> \
         run:prefix:aligner.pt ...
"""
import argparse, contextlib, copy, io, json, math, os, os.path as osp, re, sys
import numpy as np, torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))
sys.path.insert(0, ROOT); sys.path.insert(0, osp.join(ROOT, "scripts")); sys.path.insert(0, osp.join(ROOT, "scripts", "tactile_render"))
from pseudo_label_rc import B  # noqa: E402
from train_aligner import Aligner, refine  # noqa: E402
from vistacfusion.data.dataset import SimVisuoTactileDataset  # noqa: E402
from vistacfusion.data.transforms import fixed_center_crop  # noqa: E402
from vistacfusion.engine.train import load_checkpoint  # noqa: E402
from vistacfusion.models.model import build_model  # noqa: E402
from vistacfusion.utils.config import merge_configs  # noqa: E402

OUT = osp.join(ROOT, "runs"); CACHE = osp.join(ROOT, "outputs", "zmap_exact_cache"); THR = 0.05
EX = {}


def render_mm(o, th, x, y, p, view):
    """Mesh depth (mm) on the stored 224 grid; same mapping as build_real_filtered_new.gt_depth_mm, exact z-map."""
    if o not in EX:
        c = np.load(osp.join(CACHE, o + ".npz")); EX[o] = (c["z"], c["LO"], c["BB"], float(c["PPM"]), int(c["RS"]))
    zmap, LO, BB, PPM, RS = EX[o]; S = B.S
    cx, cy = x * 1e-3, -y * 1e-3
    wx = -(B.uu - S / 2) * view / S; wy = -(B.vv - S / 2) * view / S
    c, s = math.cos(th), math.sin(th); dx, dy = wx - cx, wy - cy
    mx = (c * dx + s * dy) * 1000 + BB[0]; my = (-s * dx + c * dy) * 1000 + BB[1]
    jx = np.clip(((mx - LO[0]) * PPM).astype(int), 0, RS - 1); jy = np.clip(((my - LO[1]) * PPM).astype(int), 0, RS - 1)
    return np.clip(float(zmap.min()) + p - zmap[jy, jx], 0, None).astype(np.float32)


class Acc:
    def __init__(self):
        self.iou = []; self.ae = 0.0; self.nc = 0

    def add(self, pred, gt):            # mm, same grid
        m = gt > 0; pm = pred > THR
        self.iou.append(float((pm & m).sum() / max(1, (pm | m).sum())))
        self.ae += float(np.abs(pred - gt)[m].sum()); self.nc += int(m.sum())

    def out(self):
        return dict(iou=float(np.mean(self.iou)), cmae=self.ae / max(1, self.nc))


@torch.no_grad()
def run_split(mp, md, A, ds, dev, iters, view, crop):
    acc = {k: Acc() for k in ("student", "mesh_p0", "mesh_tta", "mesh_gt")}; i0 = 0
    for b in DataLoader(ds, batch_size=32, num_workers=4):
        n = len(b["tactile"]); units = [ds.samples[i0 + j] for j in range(n)]; i0 += n
        x = b["tactile"].to(dev); oid = b["object"].to(dev)
        se2 = mp(x, x, config="tactile", object_ids=oid)["se2"].float().cpu()
        dpred = md(x, x, config="tactile", object_ids=oid)["depth"][:, 0].float().cpu()
        dep = dpred.clamp(min=0).amax((1, 2))
        objs = [u.split("/")[-3] for u, _ in units]
        half = [ds.unit_meta[u]["half"] * 1e3 for u, _ in units]
        img = torch.from_numpy(np.stack([np.array(Image.open(osp.join(u, "samples", f"{s:04d}.png")).convert("RGB"), np.float32).transpose(2, 0, 1) / 127.5 - 1
                                         for u, s in units])).to(dev)
        p0 = torch.tensor([[math.atan2(float(se2[j, 1]), float(se2[j, 0])), float(se2[j, 2]) * half[j], float(se2[j, 3]) * half[j],
                            float(dep[j].clamp(0.3, 1.6))] for j in range(n)], device=dev)
        p1 = refine(A, objs, img, p0.clone(), dev, iters=iters)
        for j, (u, s) in enumerate(units):
            gt = b["depth"][j, 0].numpy()                         # mm, cropped grid (dataset)
            P = json.load(open(osp.join(u, "raw_data", f"{s:04d}_pose.json")))
            g = (P["rotation_euler"][2], P["sample_x"] * 1e3, P["sample_y"] * 1e3, P["sample_z"] * 1e3)
            crop_mm = lambda d: fixed_center_crop(d / 1000.0, crop=crop) * 1000.0
            acc["student"].add(dpred[j].numpy(), gt)
            acc["mesh_p0"].add(crop_mm(render_mm(objs[j], *[float(v) for v in p0[j].cpu()], view)), gt)
            acc["mesh_tta"].add(crop_mm(render_mm(objs[j], *[float(v) for v in p1[j].cpu()], view)), gt)
            acc["mesh_gt"].add(crop_mm(render_mm(objs[j], *g, view)), gt)
    return {k: v.out() for k, v in acc.items()}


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
    a = ap.parse_args()
    os.chdir(ROOT); dev = a.device; B.VIEW = a.view
    for spec in a.runs:
        run, prefix, apath = spec.split(":")
        key = f"{prefix}{run}/{a.tag}"
        res = json.load(open(a.json)) if osp.exists(a.json) else {}
        if key in res:
            print("skip", key); continue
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
        r = run_split(mp, md, A, ds, dev, a.iters, a.view, ds.fixed_crop)
        r.update(n=len(ds), view=a.view, crop=ds.fixed_crop, iters=a.iters, root=a.root, aligner=apath)
        res = json.load(open(a.json)) if osp.exists(a.json) else {}
        res[key] = r; tmp = a.json + ".tmp"; json.dump(res, open(tmp, "w"), indent=1); os.replace(tmp, a.json)
        print(f"{key:50s} n={r['n']} " + "  ".join(f"{k} {r[k]['iou']:.3f}/{r[k]['cmae']:.3f}" for k in ("student", "mesh_p0", "mesh_tta", "mesh_gt")), flush=True)


if __name__ == "__main__":
    main()
