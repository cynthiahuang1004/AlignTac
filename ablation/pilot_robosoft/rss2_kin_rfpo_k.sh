#!/bin/bash
# Session-1 dense-on-true-labels-only variant (rfpo) for a K whose chain is still running: waits for data_kin_k<K>_rf.yaml
# (written by rss2_kin_chain_k.sh K after the labels), then writes data_kin_k<K>_rfpo.yaml (= rf + real.dense_true_only) and
# queues kin_k<K>_rfpo x 3 seeds (eval mode kin).  usage: setsid nohup bash ablation/pilot_robosoft/rss2_kin_rfpo_k.sh 100 &
K=$1; [ -n "$K" ] || { echo "usage: $0 K"; exit 1; }
cd /media/hdd/ihsuan/VisTacFusion/AlignTac; G=/media/hdd/ihsuan/gs_blender; P=ablation/pilot_robosoft; L=outputs/rss_logs; J=$L/rss2_jobs_kin.tsv
step() { echo "$(date '+%m-%d %H:%M') [kin rfpo k$K] $*" >> $L/rss2_kin_rfpo_k$K.log; }
until [ -f $P/data_kin_k${K}_rf.yaml ]; do sleep 600; done
D=$P/data_kin_k${K}_rfpo.yaml
[ -f $D ] || sed "s#^  root: $G/real_pseudo_kin_k${K}_al\$#  root: $G/real_pseudo_kin_k${K}_al\n  dense_true_only: true#" $P/data_kin_k${K}_rf.yaml > $D
grep -q "dense_true_only: true" $D || { step "FAILED: $D has no dense_true_only"; exit 1; }
for r in kin_k${K}_rfpo kin_k${K}_rfpo_seed1 kin_k${K}_rfpo_seed2; do grep -q "^rss2_$r	" $J || printf 'rss2_%s\tbash %s/rss2_train.sh rss2_ %s kin >> %s/rss2_train.log 2>&1\n' $r $P $r $L >> $J; done
step "queued kin_k${K}_rfpo x 3 seeds"
