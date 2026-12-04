"""RSS 2027 Stage-1 Fig. 4: aligner convergence (sensor A, S1, K = 25), restyled to match rss_fig4_offset_budget.py / rss_fig5_tta.py
(Times 7 pt, STIX math, open top/right spines, light y grid, gray training-range band, blue = AlignTac).
(a) mean / median rotation error vs. aligner updates from the K-shot teacher pose; (b) mean rotation error after n updates vs. the
initial rotation perturbation of the GT pose (with translation and indentation offsets). Data: scripts/aligner_convergence.py output.
Same data as the co-author's original (make_paper_figs.fig_conv); only the style changed. Aspect ratio kept (231 x 90 pt original).
usage (from the AlignTac root): python paper/scripts/rss_fig_conv.py [--data ablation/pilot_robosoft/aligner_convergence.json]
  -> paper/figures/aligner_convergence.pdf
"""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="ablation/pilot_robosoft/aligner_convergence.json")
ap.add_argument("--out", default="paper/figures/aligner_convergence"); a_ = ap.parse_args()
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 7, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "pdf.fonttype": 42})
BLUE, GRAY, INK, SOFT = "#257de0", "#8a8a8a", "#222222", "#6b6b6b"
RAMP = {1: "#9cc5f2", 2: "#5a9de8", 3: "#257de0", 6: "#0b4a94", 10: "#05254d"}   # one hue, light -> dark with more updates

d = json.load(open(a_.data)); N = d["iters"]
fig, (a, b) = plt.subplots(1, 2, figsize=(3.35, 1.31))

# (a) from the teacher pose
t = d["teacher"]["rot"]
a.axvline(6, color="#b5b5b5", lw=0.6, ls=":", zorder=1)
a.plot(range(N + 1), t["mean"], color=BLUE, lw=1.4, marker="o", ms=2.6, mec="white", mew=0.4, zorder=3, label="mean")
a.plot(range(N + 1), t["median"], color=GRAY, lw=1.0, marker="D", ms=2.4, mec="white", mew=0.4, ls=(0, (3, 2)), zorder=2, label="median")
a.set_xlim(-0.4, N + 0.4); a.set_ylim(0, None); a.set_xticks([0, 2, 4, 6, 8, 10])
a.set_xlabel("aligner updates", labelpad=1); a.set_ylabel("rotation error (°)", labelpad=1)
a.set_title("(a) from the teacher pose", fontsize=7, pad=6)
a.legend(fontsize=5.6, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.92), handlelength=1.9, handletextpad=0.5, borderaxespad=0.2, labelspacing=0.25)

# (b) mean rotation error after n updates vs. initial rotation error (log y)
R = sorted(int(r) for r in d["basin"])
b.axvspan(0, 8, color="#dcdcdc", lw=0, zorder=0)
b.text(4.0, 33, "training\nrange", color=SOFT, fontsize=5.3, ha="center", va="top", linespacing=1.0)
b.plot(R, [max(r, 0.3) for r in R], color=GRAY, lw=0.8, ls=(0, (1, 1)), zorder=2)
b.text(30.9, 30, "$n$=0", fontsize=5.8, color=INK, va="center", ha="left", clip_on=False)
# n = 6, 8 and 10 coincide (converged): n = 10 is drawn dashed over n = 6 and both share one label
for it, k, lab in ((1, 1.0, "1"), (2, 1.0, "2"), (3, 1.25, "3"), (6, 0.8, "6, 10"), (10, None, None)):
    y = [d["basin"][str(r)]["rot"]["mean"][it] for r in R]
    if it == 10:
        b.plot(R, y, color=RAMP[it], lw=0.9, ls=(0, (2.5, 1.5)), zorder=4)
    else:
        b.plot(R, y, color=RAMP[it], lw=1.4 if it == 6 else 1.0, marker="o", ms=2.2, mec="white", mew=0.3, zorder=3)
    if lab:
        b.text(30.9, y[-1] * k, lab, fontsize=5.8, color=INK, va="center", ha="left", clip_on=False)
b.set_yscale("log"); b.set_ylim(0.3, 40); b.set_xlim(-0.5, 30.5)
b.set_yticks([0.5, 1, 3, 10, 30]); b.set_yticklabels(["0.5", "1", "3", "10", "30"]); b.minorticks_off()
b.set_xticks([0, 8, 15, 20, 25, 30])
b.set_xlabel("initial rotation error (°)", labelpad=1); b.set_ylabel("rotation error (°)", labelpad=1)
b.set_title("(b) after $n$ updates", fontsize=7, pad=6)

for ax in (a, b):
    ax.grid(True, axis="y", color="#e3e3e3", lw=0.4); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=6, pad=1.5)
fig.subplots_adjust(left=0.1, right=0.96, bottom=0.235, top=0.875, wspace=0.42)
fig.savefig(a_.out + ".pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig(a_.out + ".png", dpi=300, bbox_inches="tight", pad_inches=0.01)
print("->", a_.out + ".pdf")
