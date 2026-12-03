#!/bin/bash
# RSS round 2, D45: calibration offset beyond 3 mm (user, 2026-12-03: "how much offset can AlignTac tolerate").
#   Label grid T = 3..10 mm, R = 2 deg already run (rss2_drift_s1.py --trans 3,4,5,6,8,10 --rot 2 --student-levels 5,10
#   -> rss2_kin_drift_wide_s1_k25.json, fits in outputs/rss2_fits/kin_s1_k25_drift_wide). This script builds the 5 mm and 10 mm
#   stale / aligner roots exactly as rss2_kin_drift.sh (D40) and appends their students (3 seeds each) to the end of the queue.
cd /media/hdd/ihsuan/VisTacFusion/AlignTac; export PYTHONPATH=/media/hdd/ihsuan/VisTacFusion/AlignTac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=/media/hdd/ihsuan/gs_blender; L=outputs/rss_logs; P=ablation/pilot_robosoft; S=scripts/tactile_render; J=$L/rss2_jobs_kin.tsv
PY="conda run --no-capture-output -n vistacfusion python -u"; FD=outputs/rss2_fits/kin_s1_k25_drift_wide; LV="50 100"
step() { echo "$(date '+%m-%d %H:%M') [kin drift wide] $*" >> $L/rss2_kin_drift_wide_q.log; }
fail() { step "FAILED: $*"; exit 1; }
exec 9> $L/rss2_kin_drift_wide.lock; flock -n 9 || { step "another instance is running, leaving"; exit 0; }
line() { printf 'rss2_%s\tbash %s/rss2_train.sh rss2_ %s kin >> %s/rss2_train.log 2>&1\n' "$1" $P "$1" $L; }
for t in $LV; do for m in al stale; do n=dr${t}_$m; R=$G/real_pseudo_kin_k25_$n; D=$P/data_kin_k25_$n.yaml
  [ -f $FD/fits_$n.json ] || fail "fits $n missing"
  if [ ! -f $R/pseudo_manifest.json ]; then step "root $n"
    $PY $S/pseudo_label_rc.py --src-root $G/real_pseudo_kin_k25_ng --real-root $G/real_filtered_kin --out-root $R \
      --run kin_k25_realonly --prefix rss2_ --gan outputs/rss2_tactile_gan_kin_k25 --fits $FD/fits_$n.json --keep-frac 1.0 --pose-all --eval-gt \
      --device cuda:0 > $L/rss2_pseudo_kin_k25_$n.log 2>&1 || fail "root $n"; fi
  step "labels $n: $(grep -A3 '^labels' $L/rss2_pseudo_kin_k25_$n.log | tr '\n' '|')"
  [ -f $D ] || sed "s#root: $G/real_pseudo_kin_k25_al\$#root: $R#" $P/data_kin_k25_rf.yaml > $D
  grep -q "root: $R\$" $D || fail "$D does not point at $R"
  { for s in "" _seed1 _seed2; do line kin_k25_$n$s; done; } | python3 $P/diag/rss2_queue_insert.py --jobs $J --before END_OF_QUEUE >> $L/rss2_kin_drift_wide_q.log
done; done
step "wide drift students queued"
