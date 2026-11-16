#!/bin/bash
# Table IV (renderer baselines on three held-out objects: pattern_04_3_lines_angle_2, pattern_31_rod, pattern_33) on the corrected
# labels (RSS_ROUND2_RESULTS.md D20). Students kinloo_<v> = data_A_<v>.yaml with the real root set to real_filtered_kin and the sim
# subdir rendered by a corrected-label renderer:
#   realonly, blender (PBR, unchanged sim)                       no renderer
#   ganloo, ganloo_9obj  renderer trained without the 3 objects  outputs/rss2_tactile_gan_kinloo     -> samples_gkin_loo
#   bgcondloo            same, background-conditioned (--bg-cond) outputs/rss2_tactile_gan_kinbcloo   -> samples_bckin_loo
#   ganfull              renderer trained on all 12 objects (reference, sees the held-out objects' real pairs)
#                                                                 outputs/rss2_tactile_gan_kinall    -> samples_gkin_all
# x 3 seeds, eval mode loo (eval_masked.py TEST split -> rss2_kinloo_masked.json; pose from history.json). Steps skip if done.
cd /media/hdd/ihsuan/VisTacFusion/AlignTac; export PYTHONPATH=/media/hdd/ihsuan/VisTacFusion/AlignTac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=/media/hdd/ihsuan/gs_blender; L=outputs/rss_logs; P=ablation/pilot_robosoft; S=scripts/tactile_render; J=$L/rss2_jobs_kin.tsv
PY="conda run --no-capture-output -n vistacfusion python -u"; HO="pattern_04_3_lines_angle_2 pattern_31_rod pattern_33"
step() { echo "$(date '+%m-%d %H:%M') [kin loo] $*" >> $L/rss2_kin_loo.log; }
fail() { step "FAILED: $*"; exit 1; }
exec 9> $L/rss2_kin_loo.lock; flock -n 9 || { step "another instance is running, leaving"; exit 0; }
queue() { for r in "$@"; do grep -q "^rss2_$r	" $J 2>/dev/null || printf 'rss2_%s\tbash %s/rss2_train.sh rss2_ %s loo >> %s/rss2_train.log 2>&1\n' $r $P $r $L >> $J; done; step "queued: $*"; }
mk() {  D=$P/data_kinloo_$1.yaml; [ -f $D ] && return
  sed -e "s#^  root: $G/real_filtered\$#  root: $G/real_filtered_kin#" ${2:+-e "s#^  tactile_subdir: .*#  tactile_subdir: $2#"} $P/data_A_$1.yaml > $D
  grep -q "root: $G/real_filtered_kin\$" $D || fail "$D: real root"; [ -z "$2" ] || grep -q "tactile_subdir: $2\$" $D || fail "$D: subdir"; }
gpu() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -nr | head -1) -lt 16000 ]; do sleep 600; done
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1); }
seeds() { echo kinloo_$1 kinloo_$1_seed1 kinloo_$1_seed2; }
mk realonly ""; mk blender ""; queue $(seeds realonly) $(seeds blender)
ren() {  # ren <out> <subdir> <gen flags> -- <train flags>
  local O=$1 SD=$2 GF=$3; shift 4
  if [ ! -f $O/G_final.pt ]; then gpu; step "train $O (GPU $CUDA_VISIBLE_DEVICES)"
    $PY $S/train_tactile_gan.py --real-root $G/real_filtered_kin --device cuda:0 --out $O "$@" > $L/rss2_$(basename $O).log 2>&1 || fail "train $O"; fi
  if [ ! -f $L/rss2_gen_$SD.done ]; then gpu; step "render $SD (GPU $CUDA_VISIBLE_DEVICES)"
    $PY $S/generate_tactile.py --ckpt $O/G_final.pt --out-subdir $SD --device cuda:0 $GF > $L/rss2_gen_$SD.log 2>&1 || fail "render $SD"; touch $L/rss2_gen_$SD.done; fi; }
ren outputs/rss2_tactile_gan_kinloo samples_gkin_loo "" -- --exclude-objects $HO
mk ganloo samples_gkin_loo; mk ganloo_9obj samples_gkin_loo; queue $(seeds ganloo) $(seeds ganloo_9obj)
ren outputs/rss2_tactile_gan_kinbcloo samples_bckin_loo "--bg-cond" -- --exclude-objects $HO --bg-cond
mk bgcondloo samples_bckin_loo; queue $(seeds bgcondloo)
ren outputs/rss2_tactile_gan_kinall samples_gkin_all "" --
mk ganfull samples_gkin_all; queue $(seeds ganfull)
step "done"
