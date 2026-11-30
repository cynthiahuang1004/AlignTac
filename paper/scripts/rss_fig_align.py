"""RSS 2027 Stage-1 Fig. 3: aligned pseudo-labels on the corrected labels (sensor A, K = 25) with the confidence-gate decision.

Columns: unlabeled image | teacher depth | mesh at the teacher state | mesh at the aligned state (AlignTac label) | ground truth.
Rows: two touches whose dense label the render-error gate keeps, one touch it keeps for pose only. Kept rows: the median-IoU kept touch of
the object; pose-only row: the lower-quartile pose-only touch (the gate removes the tail of misaligned labels). Writes paper/figures/rss_fig3_align.pdf; the RoboSoft figure (figures/fig3_align.pdf) is not touched.
usage (from the AlignTac root): python paper/scripts/rss_fig_align.py
"""
import json, os.path as osp, sys
import numpy as np
from PIL import Image
sys.path.insert(0, "paper/scripts"); sys.path.insert(0, "scripts")
import make_paper_figs  # noqa: F401  (paper-wide matplotlib style)
import matplotlib.pyplot as plt
import build_real_filtered_new as B

B.VIEW = 0.017502
G = "/media/hdd/ihsuan/gs_blender"; REAL = f"{G}/real_filtered_kin"; K = 25
fits = json.load(open(f"{G}/real_pseudo_kin_k25_al/rc_fits.json"))
gt_of = lambda t: np.load(t.replace("samples", "raw_data").replace(".png", "_gt.npy")) * 1000  # noqa: E731
gate_of = lambda t: json.load(open(t.replace(REAL, f"{G}/real_pseudo_kin_k25_alg").replace("samples", "raw_data").replace(".png", "_pose.json")))  # noqa: E731


def iou_of(t):
    f = fits[t]; o = t.split("/")[-5]; gt = gt_of(t)
    m = B.gt_depth_mm(o, *f["pose"], f["p"]); a, b = m > 0.05, gt > 0
    return (a & b).sum() / max(1, (a | b).sum())


def pick(obj, kept, q=0.5):
    cand = [t for t in sorted(fits) if f"/{obj}/" in t][::5]
    cand = [t for t in cand if bool(gate_of(t).get("rc")) == kept]
    sc = sorted((iou_of(t), t) for t in cand)
    return sc[int(q * (len(sc) - 1))][1]


rows = [(pick("pattern_06_5_lines_angle_1", True), True), (pick("pattern_36", True), True), (pick("pattern_01_2_lines_angle_3", False, 0.25), False)]
fig, axes = plt.subplots(len(rows), 5, figsize=(3.45, 0.64 * len(rows) + 0.24))
titles = ["unlabeled\nimage", "teacher\ndepth", "mesh at\nteacher state", "mesh at aligned\nstate (label)", "ground\ntruth"]
for r, (t, kept) in enumerate(rows):
    f = fits[t]; o = t.split("/")[-5]; tp = f["tp"]
    td = np.load(t.replace(REAL, f"{G}/real_pseudo_kin_k25_ng").replace("samples", "raw_data").replace(".png", "_gt.npy")) * 1000
    m0 = B.gt_depth_mm(o, tp[0], tp[1], tp[2], f["p"]); m1 = B.gt_depth_mm(o, *f["pose"], f["p"])
    for c, im in enumerate([np.array(Image.open(t).convert("RGB")), td, m0, m1, gt_of(t)]):
        ax = axes[r, c]
        ax.imshow(im) if c == 0 else ax.imshow(im, cmap="viridis", vmin=0, vmax=1.2)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if r == 0:
            ax.set_title(titles[c], fontsize=5.5, pad=2, linespacing=1.0)
    axes[r, 3].text(0.03, 0.04, "dense + pose" if kept else "pose only", transform=axes[r, 3].transAxes, fontsize=4.8, color="white",
                    va="bottom", ha="left", bbox=dict(boxstyle="round,pad=0.15", fc="#1baf7a" if kept else "#eb6834", ec="none"))
    print(t, "kept" if kept else "pose-only", f"IoU {iou_of(t):.3f}", f"render_err {gate_of(t).get('render_err'):.4f}")
fig.subplots_adjust(left=0.005, right=0.885, top=0.885, bottom=0.01, wspace=0.03, hspace=0.03)
from matplotlib.cm import ScalarMappable  # noqa: E402
cax = fig.add_axes([0.905, 0.05, 0.016, 0.78])
cb = fig.colorbar(ScalarMappable(norm=plt.Normalize(0, 1.2), cmap="viridis"), cax=cax, orientation="vertical", ticks=[0, 0.4, 0.8, 1.2], extend="max")
cb.ax.tick_params(labelsize=5.5, pad=1, length=2); cb.set_label("Depth [mm]", fontsize=5.5, labelpad=2)
fig.savefig("paper/figures/rss_fig3_align.pdf", dpi=300, bbox_inches="tight", pad_inches=0.01); plt.close(fig)
print("-> paper/figures/rss_fig3_align.pdf")
