#!/bin/bash
# Method-independent baselines of Table I / Fig. 4 on the corrected labels (RSS_ROUND2_RESULTS.md D20), K = 10 / 25 / 50 / 100:
#   kin_k<K>_gank    learned renderer (K): sim images rendered by the K-shot corrected-label renderer rss2_tactile_gan_kin_k<K>
#                    (the chain's renderer; no test frame among its pairs) -> renders_v3/*/samples_gkin_k<K>
#   kin_k<K>_blender PBR sim images (unchanged), corrected real labels
#   kin_k<K>_ganfull learned renderer (full): renderer trained on every training pair of real_filtered_kin (testA excluded, as
#                    outputs/tactile_ganT) -> outputs/rss2_tactile_gan_kinT, renders_v3/*/samples_gkinT
# Data configs = data_T_k<K>_{gank,blender,ganfull}.yaml with the real root set to real_filtered_kin and the new sim subdir.
# Students x 3 seeds, eval mode kin. Every step is skipped if done.  usage: setsid nohup bash ablation/pilot_robosoft/rss2_kin_baselines.sh &
cd /media/hdd/ihsuan/VisTacFusion/AlignTac; export PYTHONPATH=/media/hdd/ihsuan/VisTacFusion/AlignTac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=/media/hdd/ihsuan/gs_blender; L=outputs/rss_logs; P=ablation/pilot_robosoft; S=scripts/tactile_render; J=$L/rss2_jobs_kin.tsv
PY="conda run --no-capture-output -n vistacfusion python -u"
step() { echo "$(date '+%m-%d %H:%M') [kin baselines] $*" >> $L/rss2_kin_baselines.log; }
fail() { step "FAILED: $*"; exit 1; }
exec 9> $L/rss2_kin_baselines.lock; flock -n 9 || { step "another instance is running, leaving"; exit 0; }
queue() { for r in "$@"; do grep -q "^rss2_$r	" $J 2>/dev/null || printf 'rss2_%s\tbash %s/rss2_train.sh rss2_ %s kin >> %s/rss2_train.log 2>&1\n' $r $P $r $L >> $J; done; step "queued: $*"; }
mk() {  # mk <K> <variant> <sim subdir or ""> : corrected-label copy of data_T_k<K>_<variant>.yaml
  D=$P/data_kin_k$1_$2.yaml; [ -f $D ] && return
  sed -e "s#^  root: $G/real_filtered\$#  root: $G/real_filtered_kin#" ${3:+-e "s#^  tactile_subdir: .*#  tactile_subdir: $3#"} $P/data_T_k$1_$2.yaml > $D
  grep -q "root: $G/real_filtered_kin\$" $D || fail "$D: real root not replaced"; [ -z "$3" ] || grep -q "tactile_subdir: $3\$" $D || fail "$D: sim subdir not replaced"; }
gpu() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -nr | head -1) -lt 16000 ]; do sleep 600; done
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1); }
# PBR: nothing to render
for K in 10 25 50 100; do mk $K blender ""; queue kin_k${K}_blender kin_k${K}_blender_seed1 kin_k${K}_blender_seed2; done
# learned renderer (K)
for K in 10 25 100 50; do GAN=outputs/rss2_tactile_gan_kin_k$K
  while [ ! -f $GAN/G_final.pt ]; do sleep 600; done          # K = 50: written by rss2_kin_chain_k.sh 50
  if [ ! -f $L/rss2_gen_gkin_k$K.done ]; then gpu; step "render samples_gkin_k$K (GPU $CUDA_VISIBLE_DEVICES)"
    $PY $S/generate_tactile.py --ckpt $GAN/G_final.pt --out-subdir samples_gkin_k$K --device cuda:0 > $L/rss2_gen_gkin_k$K.log 2>&1 || fail "render k$K"; touch $L/rss2_gen_gkin_k$K.done; fi
  mk $K gank samples_gkin_k$K; queue kin_k${K}_gank kin_k${K}_gank_seed1 kin_k${K}_gank_seed2; done
# learned renderer (full)
GF=outputs/rss2_tactile_gan_kinT
if [ ! -f $GF/G_final.pt ]; then gpu; step "full-set renderer (GPU $CUDA_VISIBLE_DEVICES)"
  $PY $S/train_tactile_gan.py --real-root $G/real_filtered_kin --exclude-frames $P/testA_frames.json --device cuda:0 --out $GF > $L/rss2_gan_kinT.log 2>&1 || fail "full renderer"; fi
if [ ! -f $L/rss2_gen_gkinT.done ]; then gpu; step "render samples_gkinT (GPU $CUDA_VISIBLE_DEVICES)"
  $PY $S/generate_tactile.py --ckpt $GF/G_final.pt --out-subdir samples_gkinT --device cuda:0 > $L/rss2_gen_gkinT.log 2>&1 || fail "render full"; touch $L/rss2_gen_gkinT.done; fi
for K in 10 25 50 100; do mk $K ganfull samples_gkinT; queue kin_k${K}_ganfull kin_k${K}_ganfull_seed1 kin_k${K}_ganfull_seed2; done
step "done"
