#!/bin/bash
# RSS round 2, D43: image-blind aligner control (does the aligner read the registration from the image, or only from the
# mesh render and the distribution of training states?).
#   1. aligner trained exactly like outputs/rss2_aligner_kin_k25 (K=25, 8000 steps, bs-real 64, no synthetic frames) with
#      ALIGNER_BLIND=1 (tactile image zeroed in Aligner.forward) -> outputs/rss2_aligner_kin_k25_blind
#   2. pseudo-labels from the same teacher start as real_pseudo_kin_k25_al (pseudo_label_rc.py, keep 1.0, --eval-gt)
#      -> real_pseudo_kin_k25_alblind; label metrics comparable to Table II "AlignTac aligner" (0.897 / 0.097 / 0.95)
#   3. students kin_k25_alblind x 3 (= data_kin_k25_rf.yaml with the blind root; comparable to rf 0.913 / 0.085 / 3.12)
# Runs as a queue job (QUEUED=1: the queue sets CUDA_VISIBLE_DEVICES); students are appended at the end of the queue.
# usage: QUEUED=1 bash ablation/pilot_robosoft/rss2_kin_blind.sh >> outputs/rss_logs/rss2_kin_blind.out 2>&1
cd /media/hdd/ihsuan/VisTacFusion/AlignTac; export PYTHONPATH=/media/hdd/ihsuan/VisTacFusion/AlignTac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ALIGNER_BLIND=1
G=/media/hdd/ihsuan/gs_blender; L=outputs/rss_logs; P=ablation/pilot_robosoft; S=scripts/tactile_render; J=$L/rss2_jobs_kin.tsv
PY="conda run --no-capture-output -n vistacfusion python -u"; N=kin_k25; AL=outputs/rss2_aligner_${N}_blind; R=$G/real_pseudo_${N}_alblind
D=$P/data_${N}_alblind.yaml
step() { echo "$(date '+%m-%d %H:%M') [kin blind] $*" >> $L/rss2_kin_blind.log; }
fail() { step "FAILED: $*"; exit 1; }
exec 9> $L/rss2_kin_blind.lock; flock -n 9 || { step "another instance is running, leaving"; exit 0; }
line() { printf 'rss2_%s\tbash %s/rss2_train.sh rss2_ %s kin >> %s/rss2_train.log 2>&1\n' "$1" $P "$1" $L; }

if [ ! -f $AL/aligner.pt ]; then step "blind aligner (GPU $CUDA_VISIBLE_DEVICES)"
  $PY $S/train_aligner.py --k 25 --gan outputs/rss2_tactile_gan_$N --out $AL --steps 8000 --bs-real 64 --bs-sim 0 \
    --real-root $G/real_filtered_kin --device cuda:0 > $L/rss2_aligner_${N}_blind.log 2>&1 || fail "aligner"; fi
step "aligner loss: $(grep '^step' $L/rss2_aligner_${N}_blind.log | tail -1)  (image aligner: $(grep '^step' $L/rss2_aligner_${N}.log | tail -1))"
if [ ! -f $R/pseudo_manifest.json ]; then step "blind-aligned labels"
  $PY $S/pseudo_label_rc.py --run ${N}_realonly --prefix rss2_ --gan outputs/rss2_tactile_gan_$N --aligner $AL/aligner.pt --keep-frac 1.0 \
    --pose-all --eval-gt --src-root $G/real_pseudo_${N}_ng --real-root $G/real_filtered_kin --out-root $R --device cuda:0 \
    > $L/rss2_pseudo_${N}_alblind.log 2>&1 || fail "labels"; fi
step "labels (blind): $(grep -A3 '^labels' $L/rss2_pseudo_${N}_alblind.log | tr '\n' '|')"
step "labels (image): $(grep -A3 '^labels' $L/rss2_pseudo_${N}_al.log | tr '\n' '|')"
[ -f $D ] || sed "s#root: $G/real_pseudo_${N}_al\$#root: $R#" $P/data_${N}_rf.yaml > $D
grep -q "root: $R\$" $D || fail "$D does not point at $R"
{ for s in "" _seed1 _seed2; do line ${N}_alblind$s; done; } | python3 $P/diag/rss2_queue_insert.py --jobs $J --before END_OF_QUEUE >> $L/rss2_kin_blind.log
step "blind students queued"
