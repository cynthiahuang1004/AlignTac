"""Backfill per-frame TTA errors for every entry already in the TTA JSONs (evaluation only, JSON entries untouched).

Groups the stored keys by (json, tag, root, view, aligner) and calls rss2_ttr_pose.py --backfill-frames, which writes
outputs/rss2_ttr_frames/<prefix><run>__<tag>.npz and prints the recomputed mean next to the stored one.
K = 25 and K = 100 groups first.  Waits for a GPU with >= 8 GB free.
usage: python ablation/pilot_robosoft/diag/rss2_ttr_backfill.py [--workers 2]
"""
import argparse, json, os, os.path as osp, re, subprocess, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

ROOT = osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))
P = "ablation/pilot_robosoft"
JS = [f"{P}/rss2_kin_ttr_results.json", f"{P}/rss2_sensorB_ttr.json"]
FR = "outputs/rss2_ttr_frames"
os.chdir(ROOT)
ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=2); a = ap.parse_args()

groups = defaultdict(list)
for jf in JS:
    for k, v in json.load(open(jf)).items():
        run_full, tag = k.split("/", 1)
        pre = "pilot_" if run_full.startswith("pilot_") else "rss2_"
        run = run_full[len(pre):]
        if osp.exists(osp.join(FR, f"{run_full}__{tag}.npz")):
            continue
        groups[(jf, tag, v["root"], v["view"], v["aligner"])].append(f"{run}:{pre}:{v['aligner']}")
order = sorted(groups, key=lambda g: (not re.search(r"k(25|100)", g[4]), g[0], g[1]))
print(len(order), "groups,", sum(len(groups[g]) for g in order), "entries", flush=True)


def gpu():
    while True:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        i, f = max((tuple(map(int, l.split(","))) for l in out.strip().splitlines()), key=lambda t: t[1])
        if f >= 8000:
            return i
        time.sleep(120)


def go(g):
    jf, tag, root, view, al = g
    cmd = ["conda", "run", "--no-capture-output", "-n", "vistacfusion", "python", "-u", f"{P}/diag/rss2_ttr_pose.py", "--backfill-frames",
           "--view", str(view), "--root", root, "--json", jf, "--tag", tag] + (["--fixed-crop", "1.0"] if abs(view - 0.012) < 1e-6 else []) + groups[g]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu()), PYTHONPATH=ROOT, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    for l in r.stdout.splitlines():
        if "frames saved" in l or " n=" in l:
            print(l, flush=True)
    if r.returncode:
        print("FAILED", g, r.stderr[-800:], flush=True)
    time.sleep(30)   # let the next worker see this job's memory before picking a GPU


with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(go, order))
print("BACKFILL_DONE", flush=True)
