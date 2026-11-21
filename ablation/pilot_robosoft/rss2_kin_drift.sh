#!/bin/bash
# RSS round 2, D40: the controlled drift study (D1) re-run on the corrected labels (E1 in the Stage-1 draft; old D1 results untouched).
#   1. rss2_drift_s1.py on the corrected K=25 pool: one rigid offset per object (T mm, R = 2 deg) added to the registered pose;
#      label quality of "stale" (mesh at the drifted pose) vs "aligner" (K=25 corrected-label aligner started from it), full T x R grid
#      -> rss2_kin_drift_s1_k25.json + fits_dr<T>_{stale,al}.json
#   2. roots real_pseudo_kin_k25_dr<T>_{stale,al} (pseudo_label_rc.py --fits, keep 1.0, like real_pseudo_kin_k25_al)
#   3. configs data_kin_k25_dr<T>_<m>.yaml (= data_kin_k25_rf.yaml, root changed) and students kin_k25_dr<T>_<m> x 3 (eval mode kin)
# Runs as a queue job (QUEUED=1: the queue sets CUDA_VISIBLE_DEVICES); students are inserted before rss2_kin_k25_rfglspo.
# usage: QUEUED=1 bash ablation/pilot_robosoft/rss2_kin_drift.sh >> outputs/rss_logs/rss2_kin_drift.out 2>&1
cd /media/hdd/ihsuan/VisTacFusion/AlignTac; export PYTHONPATH=/media/hdd/ihsuan/VisTacFusion/AlignTac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=/media/hdd/ihsuan/gs_blender; L=outputs/rss_logs; P=ablation/pilot_robosoft; S=scripts/tactile_render; J=$L/rss2_jobs_kin.tsv
PY="conda run --no-capture-output -n vistacfusion python -u"; FD=outputs/rss2_fits/kin_s1_k25_drift; LV="05 10 20 30"
step() { echo "$(date '+%m-%d %H:%M') [kin drift] $*" >> $L/rss2_kin_drift.log; }
fail() { step "FAILED: $*"; exit 1; }
exec 9> $L/rss2_kin_drift.lock; flock -n 9 || { step "another instance is running, leaving"; exit 0; }
line() { printf 'rss2_%s\tbash %s/rss2_train.sh rss2_ %s kin >> %s/rss2_train.log 2>&1\n' "$1" $P "$1" $L; }

if [ ! -f $FD/fits_dr30_al.json ] || [ ! -f $P/rss2_kin_drift_s1_k25.json ]; then step "drift fits + label grid (GPU $CUDA_VISIBLE_DEVICES)"
  $PY $P/rss2_drift_s1.py --al-root $G/real_pseudo_kin_k25_al --real-root $G/real_filtered_kin --aligner outputs/rss2_aligner_kin_k25/aligner.pt \
    --fits-dir $FD --out $P/rss2_kin_drift_s1_k25.json --device cuda:0 > $L/rss2_kin_drift_s1.log 2>&1 || fail "rss2_drift_s1.py"; fi
grep '^\[student' $L/rss2_kin_drift_s1.log >> $L/rss2_kin_drift.log
for t in $LV; do for m in stale al; do n=dr${t}_$m; R=$G/real_pseudo_kin_k25_$n; D=$P/data_kin_k25_$n.yaml
  [ -f $FD/fits_$n.json ] || fail "fits $n missing"
  if [ ! -f $R/pseudo_manifest.json ]; then step "root $n"
    $PY $S/pseudo_label_rc.py --src-root $G/real_pseudo_kin_k25_ng --real-root $G/real_filtered_kin --out-root $R \
      --run kin_k25_realonly --prefix rss2_ --gan outputs/rss2_tactile_gan_kin_k25 --fits $FD/fits_$n.json --keep-frac 1.0 --pose-all --eval-gt \
      --device cuda:0 > $L/rss2_pseudo_kin_k25_$n.log 2>&1 || fail "root $n"; fi
  step "labels $n: $(grep -A3 '^labels' $L/rss2_pseudo_kin_k25_$n.log | tr '\n' '|')"
  [ -f $D ] || sed "s#root: $G/real_pseudo_kin_k25_al\$#root: $R#" $P/data_kin_k25_rf.yaml > $D
  grep -q "root: $R\$" $D || fail "$D does not point at $R"
  { for s in "" _seed1 _seed2; do line kin_k25_$n$s; done; } | python3 $P/diag/rss2_queue_insert.py --jobs $J --before rss2_kin_k25_rfglspo >> $L/rss2_kin_drift.log
done; done
step "drift students queued"
