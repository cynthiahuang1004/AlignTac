"""Success-rate table from the per-frame TTA errors (outputs/rss2_ttr_frames/*.npz): fraction of frames with |rot| < 1 / 2 / 5 deg
before and after test-time alignment, mean +- std over seeds.  usage: rss2_success_table.py [--json out.json] [--filter REGEX]"""
import argparse, glob, json, os, re
from collections import defaultdict
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--json", default=None); ap.add_argument("--filter", default="."); a = ap.parse_args()
g = defaultdict(list)
for f in sorted(glob.glob("outputs/rss2_ttr_frames/*.npz")):
    run, tag = os.path.basename(f)[:-4].split("__"); z = np.load(f)
    r0, r1 = np.abs(z["rot0"]), np.abs(z["rot1"])
    g[(tag, re.sub(r"_seed\d+$", "", run))].append({**{f"lt{t}": float((r0 < t).mean()) for t in (1, 2, 5)},
                                                   **{f"lt{t}_al": float((r1 < t).mean()) for t in (1, 2, 5)},
                                                   "mean_al": float(r1.mean()), "n": len(r1)})
out = {}
for (tag, run), L in sorted(g.items()):
    if not re.search(a.filter, f"{run}/{tag}"):
        continue
    s = {k: [float(np.mean([x[k] for x in L])), float(np.std([x[k] for x in L]))] for k in L[0] if k != "n"}
    s["seeds"] = len(L); s["n"] = L[0]["n"]; out[f"{run}/{tag}"] = s
    print(f"{tag:18s} {run:34s} s={len(L)} <2 before {s['lt2'][0]:.3f}  after {s['lt2_al'][0]:.3f}±{s['lt2_al'][1]:.3f}  <5 after {s['lt5_al'][0]:.3f}  mean {s['mean_al'][0]:.2f}")
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)
