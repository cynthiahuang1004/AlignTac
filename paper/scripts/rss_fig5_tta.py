"""RSS 2027 Stage-1 Fig. 5: pose success (rotation error < 2 deg) of every Table II model before and after test-time alignment (TTA).
K = 25, mean of three seeds; before = the model's own pose prediction (best_pose.pt), after = 6 updates of the same trained
K = 25 AlignTac aligner started from that prediction. Sources: ablation/pilot_robosoft/rss2_kin_success_rates.json (lt2 / lt2_al;
sensor A S1 = testA_ttr, S2 = s2kin_ttr, all 1,813 S2 touches) and rss2_sensorB_ttr.json / rss2_sensorB_ttr_mt.json (sensor B,
seed mean). After TTA solid, model alone light (opaque tint). Colors: dataviz reference palette slots in fixed order; Labeled only is the neutral reference (as in Fig. 4b).
usage (from the AlignTac root): python paper/scripts/rss_fig5_tta.py  -> paper/figures/rss_fig5_tta.pdf
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 7, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "pdf.fonttype": 42, "hatch.linewidth": 0.45})
P = "ablation/pilot_robosoft/"
sr = json.load(open(P + "rss2_kin_success_rates.json"))
sb = {**json.load(open(P + "rss2_sensorB_ttr.json")), **json.load(open(P + "rss2_sensorB_ttr_mt.json"))}

# name, sensor-A run, sensor-B run, color (same per method as Fig. 4b), hatch (texture per method; Labeled only plain = reference)
METHODS = [("Labeled only", "rss2_kin_k25_realonly", "pilot_S_k25_realonly_m", "#8a8a8a", ""),
           ("Self-training", "rss2_kin_k25_st", "rss2_S_k25_semipm_m", "#ee7fac", "xxxx"),
           ("Mean teacher", "rss2_kin_k25_mt_w1", "rss2_S_k25_mt_w1_m", "#6a4ce2", "----"),
           ("Blender (PBR)", "rss2_kin_k25_blender", "rss2_S_k25_blender_m", "#00b894", "\\\\\\\\"),
           ("Learned renderer", "rss2_kin_k25_gank", "rss2_S_k25_gan40m", "#f47230", "...."),
           ("AlignTac (Ours)", "rss2_kin_k25_rfgls", "rss2_S_k25_maplnrgls_m", "#257de0", "////")]


def v(x):
    return x[0] if isinstance(x, list) else x


def sensor_b(run):
    e = sr.get(f"{run}/sensorB_mesh_ttr")
    if e:
        return v(e["lt2"]), v(e["lt2_al"])
    rows = [sb[k] for k in sb if k.split("/")[0] in (run, run + "_seed1", run + "_seed2") and k.endswith("/sensorB_mesh_ttr") and "lt2" in sb[k]]
    assert len(rows) == 3, (run, len(rows))
    return sum(r["lt2"] for r in rows) / 3, sum(r["lt2_al"] for r in rows) / 3


def tint(c, a=0.35):
    """Opaque light version of c (c blended with white), so it reads light even when drawn over the solid bar."""
    r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return (1 - a * (1 - r), 1 - a * (1 - g), 1 - a * (1 - b))


GROUPS = ["Sensor A, S1", "Sensor A, S2 (remounted)", "Sensor B"]
data = {}   # method -> [(before, after) per group]
for name, a, b, _, _ in METHODS:
    data[name] = [(v(sr[f"{a}/testA_ttr"]["lt2"]), v(sr[f"{a}/testA_ttr"]["lt2_al"])),
                  (v(sr[f"{a}/s2kin_ttr"]["lt2"]), v(sr[f"{a}/s2kin_ttr"]["lt2_al"])),
                  sensor_b(b)]
    print(f"{name:17s} " + "  ".join(f"{x:.3f}->{y:.3f}" for x, y in data[name]))

fig, ax = plt.subplots(figsize=(3.82, 1.18))
n, w, gap = len(METHODS), 0.125, 0.25
for g in range(len(GROUPS)):
    x0 = g * (n * w + gap)
    for i, (name, _, _, c, h) in enumerate(METHODS):
        x = x0 + i * w
        before, after = data[name][g]
        ax.bar(x, after, w * 0.86, facecolor=c, edgecolor="white", hatch=h, lw=0, zorder=2)      # after TTA (solid, white texture)
        ax.bar(x, before, w * 0.86, facecolor=tint(c), edgecolor=c, hatch=h, lw=0, zorder=3)     # model alone (light, texture in the method color)
ax.set_xticks([g * (n * w + gap) + (n - 1) * w / 2 for g in range(len(GROUPS))])
ax.set_xticklabels(GROUPS)
ax.tick_params(axis="x", length=0, pad=2)
ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlim(-w, (len(GROUPS) - 1) * (n * w + gap) + n * w)
ax.set_ylabel("pose success (<2°) $\\uparrow$", labelpad=1)
ax.grid(True, axis="y", color="#e3e3e3", lw=0.4); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.tick_params(axis="y", labelsize=6, pad=1.5)
handles = [Patch(facecolor=c, edgecolor="white", hatch=h, lw=0, label=name) for name, _, _, c, h in METHODS]
handles += [Patch(color=tint("#555555"), label="model alone"), Patch(color="#555555", label="+ TTA (Ours)")]
ax.legend(handles=handles, ncol=4, fontsize=5.6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
          handlelength=1.0, handletextpad=0.4, columnspacing=0.9, borderaxespad=0.2, labelspacing=0.25)
fig.savefig("paper/figures/rss_fig5_tta.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig("paper/figures/rss_fig5_tta.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
print("-> paper/figures/rss_fig5_tta.pdf")
