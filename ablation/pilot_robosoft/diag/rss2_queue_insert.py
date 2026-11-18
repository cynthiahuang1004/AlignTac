"""Insert job lines into a queue tsv just before an anchor job (atomic replace; the queue re-reads the file every loop).

Lines whose job name is already in the file are skipped.  Lines come from stdin ("name<TAB>command" per line).
usage: printf 'rss2_x\tcmd\n' | python3 rss2_queue_insert.py --jobs outputs/rss_logs/rss2_jobs_kin.tsv --before rss2_S_k25_blender_m_seed1
"""
import argparse, os, sys
ap = argparse.ArgumentParser(); ap.add_argument("--jobs", required=True); ap.add_argument("--before", required=True); a = ap.parse_args()
L = open(a.jobs).read().splitlines(True)
names = {l.split("\t")[0] for l in L}
new = [l.rstrip("\n") + "\n" for l in sys.stdin if l.strip() and l.split("\t")[0] not in names]
if not new:
    print("nothing to insert"); sys.exit(0)
idx = [i for i, l in enumerate(L) if l.split("\t")[0] == a.before]
i = idx[0] if idx else len(L)
out = L[:i] + new + L[i:]
tmp = os.path.join(os.path.dirname(os.path.abspath(a.jobs)), "." + os.path.basename(a.jobs) + ".tmp")
open(tmp, "w").write("".join(out)); os.chmod(tmp, os.stat(a.jobs).st_mode); os.replace(tmp, a.jobs)
print(f"inserted {len(new)} before {a.before if idx else 'END'}:", " ".join(l.split(chr(9))[0] for l in new))
