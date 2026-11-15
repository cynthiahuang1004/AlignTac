#!/bin/bash
# Label-free cross-session adaptation on the corrected labels for K != 25 (K = 25: rss2_kin_s2adapt.sh, same steps and arguments).
# Needs the session-1 chain of the same K (rss2_kin_chain_k.sh K: renderer, aligner, real_pseudo_kin_k<K>_{ng,al}, data configs);
# waits for it, then: session-2 pool labels (teacher + aligned mesh) -> merged roots real_merge_kin_k<K>_{rf,st}_s2 -> students
# kin_k<K>_{rf,st}_s2 x 3 seeds (eval mode kins2) -> zero-shot rows kin_k<K>_{realonly,st,rf} x 3 seeds on the same test presses
# (after those students have finished). Every step is skipped if already done; nothing existing is overwritten.
# usage: setsid nohup bash ablation/pilot_robosoft/rss2_kin_s2adapt_k.sh 100 &
K=$1; [ -n "$K" ] || { echo "usage: $0 K"; exit 1; }
cd /media/hdd/ihsuan/VisTacFusion/AlignTac; export PYTHONPATH=/media/hdd/ihsuan/VisTacFusion/AlignTac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=/media/hdd/ihsuan/gs_blender; L=outputs/rss_logs; P=ablation/pilot_robosoft; S=scripts/tactile_render; J=$L/rss2_jobs_kin.tsv
PY="conda run --no-capture-output -n vistacfusion python -u"; M=ablation/encoder/tac_sitr_single.yaml
N=kin_k$K; T=${N}_realonly; GAN=outputs/rss2_tactile_gan_$N; AL=outputs/rss2_aligner_$N; POOL=$G/real_s2_kin_pool; JS=$P/rss2_kin_s2adapt_results.json
NG=$G/real_pseudo_kin_s2_k${K}_ng; AA=$G/real_pseudo_kin_s2_k${K}_al
step() { echo "$(date '+%m-%d %H:%M') [kin s2adapt k$K] $*" >> $L/rss2_kin_s2adapt_k$K.log; }
fail() { step "FAILED: $*"; exit 1; }
exec 9> $L/rss2_kin_s2adapt_k$K.lock; flock -n 9 || { step "another instance is running, leaving"; exit 0; }
queue() { for r in "$@"; do grep -q "^rss2_$r	" $J 2>/dev/null || printf 'rss2_%s\tbash %s/rss2_train.sh rss2_ %s kins2 >> %s/rss2_train.log 2>&1\n' $r $P $r $L >> $J; done; step "queued: $*"; }
waitfiles() { while :; do ok=1; for f in "$@"; do [ -f $f ] || ok=0; done; [ $ok = 1 ] && return; sleep 600; done; }

step "waiting for the session-1 K=$K chain (rss2_kin_chain_k.sh $K)"
waitfiles $GAN/G_final.pt $AL/aligner.pt $G/real_pseudo_${N}_ng/pseudo_manifest.json $G/real_pseudo_${N}_al/pseudo_manifest.json $P/data_${N}_rf.yaml $P/data_${N}_st.yaml
[ -d $POOL ] || fail "session-2 pool $POOL missing (rss2_kin_s2_split.py)"
MINFREE=${MINFREE:-16000}
while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -nr | head -1) -lt $MINFREE ]; do sleep 600; done
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
step "start on GPU $CUDA_VISIBLE_DEVICES"
if [ ! -f $NG/pseudo_manifest.json ]; then step "teacher labels + pose, session-2 pool"
  $PY $S/pseudo_label.py --run $T --prefix rss2_ --k $K --real-root $POOL --out-root $NG --device cuda:0 --pose --unlabeled-only --iou-thr 0 > $L/rss2_pseudo_kin_s2_k${K}_ng.log 2>&1 || fail "teacher labels s2"; fi
if [ ! -f $AA/pseudo_manifest.json ]; then step "aligned mesh labels, session-2 pool"
  $PY $S/pseudo_label_rc.py --run $T --prefix rss2_ --gan $GAN --aligner $AL/aligner.pt --keep-frac 1.0 --pose-all --eval-gt --device cuda:0 \
    --src-root $NG --real-root $POOL --out-root $AA > $L/rss2_pseudo_kin_s2_k${K}_al.log 2>&1 || fail "rc s2"; fi
step "labels (session-2 pool): $(grep -A3 '^labels' $L/rss2_pseudo_kin_s2_k${K}_al.log | tr '\n' '|')"
for m in rf:al st:ng; do v=${m%%:*}; s1=$G/real_pseudo_${N}_${m#*:}; s2=$G/real_pseudo_kin_s2_k${K}_${m#*:}; R=$G/real_merge_${N}_${v}_s2
  if [ ! -d $R ]; then for o in $s1/pattern_*; do n=$(basename $o); mkdir -p $R/$n; ln -s $o/session_000 $R/$n/session_000
      for s in $s2/$n/session_*; do [ -d "$s" ] && ln -s $s $R/$n/$(basename $s); done; done; fi
  [ -f $P/data_${N}_${v}_s2.yaml ] || sed "s#root: $s1\$#root: $R#" $P/data_${N}_${v}.yaml > $P/data_${N}_${v}_s2.yaml
  grep -q "root: $R\$" $P/data_${N}_${v}_s2.yaml || fail "data_${N}_${v}_s2.yaml does not point at $R"
  step "merged root ${v}_s2: $(find -L $R -name '*_gt.npy' | wc -l) label files"
done
queue ${N}_rf_s2 ${N}_rf_s2_seed1 ${N}_rf_s2_seed2 ${N}_st_s2 ${N}_st_s2_seed1 ${N}_st_s2_seed2
# zero-shot rows of the same table, on the same test frames (after the K chain's students have finished)
Z=""; for r in ${N}_realonly ${N}_st ${N}_rf; do for sd in "" _seed1 _seed2; do Z="$Z runs/rss2_$r$sd/.train_done"; done; done
step "waiting for the zero-shot students"; waitfiles $Z
has() { python3 -c "import json,os,sys; d=json.load(open('$1')) if os.path.exists('$1') else {}; sys.exit(0 if '$2' in d else 1)"; }
for r in ${N}_realonly ${N}_st ${N}_rf; do for sd in "" _seed1 _seed2; do for r2 in real_s2_kin_testhalf:s2test real_s2_kin_testhalf_c464:s2half; do
  for ck in best_depth.pt best_pose.pt; do t=${r2#*:}; [ $ck = best_pose.pt ] && t=${t}_bp; has $JS "rss2_$r$sd/$t" && continue
    flock $L/eval.lock $PY $P/eval_cross_session.py --device cuda:0 --batch 16 --ckpt $ck --json $JS --root $G/${r2%%:*} --tag $t --model $M $r$sd:rss2_ 2>&1 | grep -v Warning | tail -1 >> $L/rss2_kin_s2adapt_k$K.log
  done; done; done; done
step "zero-shot rows evaluated on the test presses; chain done"
