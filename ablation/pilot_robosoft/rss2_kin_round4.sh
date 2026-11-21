#!/bin/bash
# RSS round 2, D39: follow-ups after the D35-D38 review (old roots / runs untouched; new names only).
#   po  K = 10 / 25 / 50 / 100: rfgls with the pseudo-labels on pose only (data key real.dense_true_only, dense heads see the
#       labeled frames + the learned-renderer frames, like the GAN baseline) -> kin_k<K>_rfglspo x 3.  Goal: GAN-level contact
#       depth (cMAE) with AlignTac's pose.
#   r2 <K>  second labeling round: teacher = the round-1 AlignTac student rss2_kin_k<K>_rfgls (much better pose than the Labeled-only
#       teacher, so more presses start inside the aligner's basin) -> real_pseudo_kin_k<K>_r2_{ng,al,alg} -> kin_k<K>_r2gls x 3
#       (same config as rfgls, root changed).  Goal: close the K = 10 gap.
# usage: setsid nohup bash ablation/pilot_robosoft/rss2_kin_round4.sh po | r2 10 &   (r2 runs as a queue job with QUEUED=1: uses the queue's GPU)
PART=$1; K=$2
cd /media/hdd/ihsuan/VisTacFusion/AlignTac; export PYTHONPATH=/media/hdd/ihsuan/VisTacFusion/AlignTac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=/media/hdd/ihsuan/gs_blender; L=outputs/rss_logs; P=ablation/pilot_robosoft; S=scripts/tactile_render; J=$L/rss2_jobs_kin.tsv
PY="conda run --no-capture-output -n vistacfusion python -u"; R=$G/real_filtered_kin
step() { echo "$(date '+%m-%d %H:%M') [round4 $PART $K] $*" >> $L/rss2_kin_round4.log; }
fail() { step "FAILED: $*"; exit 1; }
exec 9> $L/rss2_kin_round4_$PART$K.lock; flock -n 9 || { step "another instance is running, leaving"; exit 0; }
gpu() { [ -n "$QUEUED" ] && return; while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -nr | head -1) -lt 16000 ]; do sleep 300; done
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1); }
line() { printf 'rss2_%s\tbash %s/rss2_train.sh rss2_ %s kin >> %s/rss2_train.log 2>&1\n' "$1" $P "$1" $L; }
app() {  # append job lines from stdin (atomic; names already in the file are skipped)
  JOBS="$(cat)" python3 - "$J" <<'PYEOF' >> $L/rss2_kin_round4.log   # the heredoc is python's stdin, so the lines go through $JOBS
import sys, os, shutil
J = sys.argv[1]; old = open(J).read(); have = {l.split("\t")[0] for l in old.splitlines()}
new = [l + "\n" for l in os.environ["JOBS"].splitlines() if l.strip() and l.split("\t")[0] not in have]
if not old.endswith("\n"): old += "\n"
open(J + ".tmp", "w").write(old + "".join(new)); shutil.copymode(J, J + ".tmp"); os.replace(J + ".tmp", J)
print("appended", [l.split("\t")[0] for l in new])
PYEOF
}

case $PART in
po)
  for k in 25 10 50 100; do D=$P/data_kin_k${k}_rfglspo.yaml
    [ -f $D ] || python3 - $k <<'PYEOF' || fail "config $k"
import sys, yaml
k = sys.argv[1]; P = "ablation/pilot_robosoft"
c = yaml.safe_load(open(f"{P}/data_kin_k{k}_rfgls.yaml")); c["real"]["dense_true_only"] = True
yaml.safe_dump(c, open(f"{P}/data_kin_k{k}_rfglspo.yaml", "w"), sort_keys=False)
PYEOF
    { for s in "" _seed1 _seed2; do line kin_k${k}_rfglspo$s; done; } | app; done
  step "po queued" ;;
r2)
  [ -n "$K" ] || fail "usage: r2 K"; N=kin_k$K; T=${N}_rfgls; GAN=outputs/rss2_tactile_gan_$N; AL=outputs/rss2_aligner_$N
  [ -f runs/rss2_$T/.train_done ] || fail "teacher rss2_$T missing"
  if [ ! -f $G/real_pseudo_${N}_r2_ng/pseudo_manifest.json ]; then gpu; step "teacher labels from rss2_$T (GPU $CUDA_VISIBLE_DEVICES)"
    $PY $S/pseudo_label.py --run $T --prefix rss2_ --k $K --real-root $R --out-root $G/real_pseudo_${N}_r2_ng --device cuda:0 --pose --link-val \
      --iou-thr 0 > $L/rss2_pseudo_${N}_r2_ng.log 2>&1 || fail "teacher labels"; fi
  if [ ! -f $G/real_pseudo_${N}_r2_al/pseudo_manifest.json ]; then gpu; step "aligned labels (GPU $CUDA_VISIBLE_DEVICES)"
    $PY $S/pseudo_label_rc.py --run $T --prefix rss2_ --gan $GAN --aligner $AL/aligner.pt --keep-frac 1.0 --pose-all --eval-gt --device cuda:0 \
      --src-root $G/real_pseudo_${N}_r2_ng --real-root $R --out-root $G/real_pseudo_${N}_r2_al > $L/rss2_pseudo_${N}_r2_al.log 2>&1 || fail "aligned labels"; fi
  step "labels round 2: $(grep -A3 '^labels' $L/rss2_pseudo_${N}_r2_al.log | tr '\n' '|')"
  step "labels round 1: $(grep -A3 '^labels' $L/rss2_pseudo_${N}_al.log | tr '\n' '|')"
  [ -d $G/real_pseudo_${N}_r2_alg ] || $PY $P/diag/rss2_gate_aligned_root.py --src $G/real_pseudo_${N}_r2_al --out $G/real_pseudo_${N}_r2_alg >> $L/rss2_kin_round4.log 2>&1 || fail gate
  D=$P/data_${N}_r2gls.yaml
  [ -f $D ] || sed "s#root: $G/real_pseudo_${N}_alg\$#root: $G/real_pseudo_${N}_r2_alg#" $P/data_${N}_rfgls.yaml > $D
  grep -q "root: $G/real_pseudo_${N}_r2_alg\$" $D || fail "$D does not point at the round-2 root"
  { for s in "" _seed1 _seed2; do line ${N}_r2gls$s; done; } | app
  step "r2 queued" ;;
*) echo "usage: $0 po | r2 K"; exit 1 ;;
esac
