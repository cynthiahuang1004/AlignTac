"""RSS 2027 Stage-1 Fig. 4: (a) student contact IoU vs. a constant calibration offset (stale vs. aligned labels; D40),
(b) sensor-B contact-depth error vs. the label budget K (D37/D40). Replaces the former Table III(a) and Table IV (right half).
Colors: categorical slots 1-4 of the dataviz reference palette in fixed order (AlignTac, learned renderer, Blender, stale labels);
Labeled only is a neutral reference. Every series also has its own marker and line style (print / color-vision safe).
usage (from the AlignTac root): python paper/scripts/rss_fig4_offset_budget.py  -> paper/figures/rss_fig4_offset_budget.pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 7, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "pdf.fonttype": 42})
BLUE, ORANGE, AQUA, YELLOW, GRAY, INK, SOFT = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a", "#222222", "#6b6b6b"

fig, (a, b) = plt.subplots(1, 2, figsize=(3.35, 1.42))

# (a) controlled calibration offset, label level (sensor A, K = 25, S1 unlabeled pool, every 3rd touch, offset + 2 deg; D40 + D45 grids, dense 5-10 mm)
off = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10]
stale = [0.807, 0.804, 0.741, 0.659, 0.579, 0.436, 0.321, 0.196, 0.144, 0.117, 0.108, 0.100, 0.093, 0.088, 0.083, 0.078, 0.074, 0.071, 0.068, 0.066]
align = [0.907, 0.907, 0.907, 0.907, 0.907, 0.907, 0.907, 0.906, 0.906, 0.904, 0.888, 0.867, 0.812, 0.745, 0.673, 0.605, 0.525, 0.458, 0.394, 0.346]
a.axvspan(0, 1.5, color="#dcdcdc", lw=0, zorder=0)
a.text(0.45, 0.03, "training range", color=SOFT, fontsize=5.3, rotation=90, ha="center", va="bottom")  # aligner training perturbation (+-1.5 mm)
a.plot(off, align, color=BLUE, lw=1.4, marker="o", ms=2.6, mec="white", mew=0.4, zorder=3)
a.plot(off, stale, color=YELLOW, lw=1.4, marker="s", ms=2.4, mec="white", mew=0.4, ls=(0, (4, 1.5)), zorder=3)
a.text(5.2, 0.95, "AlignTac labels (Ours)", color=INK, fontsize=6.5, va="bottom", ha="center")
a.text(2.9, 0.25, "stale-calibration\nlabels", color=INK, fontsize=6.5, va="bottom", ha="left", multialignment="right", linespacing=1.0)
a.set_xlim(0, 10.3); a.set_ylim(0, 1.06)
a.set_xticks([0, 2, 4, 6, 8, 10]); a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
a.set_xlabel("calibration offset (mm)", labelpad=1); a.set_ylabel("label contact IoU $\\uparrow$", labelpad=1)
a.set_title("(a) robustness to calibration error", fontsize=7, pad=6)

# (b) label budget, sensor B, cMAE (mm), 3 seeds
K = [10, 25, 50, 100]
series = [("Labeled only", [0.181, 0.127, 0.086, 0.067], GRAY, "D", (0, (3, 2))),
          ("Blender (PBR)", [0.190, 0.136, 0.081, 0.059], AQUA, "^", (0, (1, 1))),
          ("Learned renderer", [0.174, 0.116, 0.075, 0.058], ORANGE, "v", (0, (5, 1.5))),
          ("AlignTac (Ours)", [0.130, 0.089, 0.064, 0.057], BLUE, "o", "-")]
for name, y, c, m, ls in series:
    b.plot(K, y, color=c, lw=1.4 if name.startswith("AlignTac") else 1.0, marker=m, ms=3.0, mec="white", mew=0.5, ls=ls,
           zorder=3 if name.startswith("AlignTac") else 2, label=name)
b.set_xscale("log"); b.set_xticks(K); b.set_xticklabels([str(k) for k in K]); b.minorticks_off()
b.set_xlim(8.5, 118); b.set_ylim(0.045, 0.2)
b.set_xlabel("labeled touches per object $K$", labelpad=1); b.set_ylabel("sensor-B cMAE (mm) $\\downarrow$", labelpad=1)
b.set_title("(b) label efficiency", fontsize=7, pad=6)
b.legend(fontsize=5.6, frameon=False, loc="upper right", bbox_to_anchor=(1.08, 0.97), handlelength=1.9, handletextpad=0.5, borderaxespad=0.0, labelspacing=0.25)

for ax in (a, b):
    ax.grid(True, axis="y", color="#e3e3e3", lw=0.4); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=6, pad=1.5)
fig.subplots_adjust(left=0.115, right=0.995, bottom=0.215, top=0.885, wspace=0.42)
fig.savefig("paper/figures/rss_fig4_offset_budget.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig("paper/figures/rss_fig4_offset_budget.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
print("-> paper/figures/rss_fig4_offset_budget.pdf")
