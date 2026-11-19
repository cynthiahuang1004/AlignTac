#!/bin/bash
# D36 follow-up: wait for the pose-only LOO-3 students (kinloo3_algpo x 3: held-out pool labels train pose only, dense from the
# labeled frames + Blender) and evaluate them on real_loo3_kin_test into rss2_kinloo3_results.json (tags loo3kin / loo3kin_bp).
# usage: setsid nohup bash ablation/pilot_robosoft/rss2_kinloo3_po_eval.sh &
cd /media/hdd/ihsuan/VisTacFusion/AlignTac; export PYTHONPATH=/media/hdd/ihsuan/VisTacFusion/AlignTac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=/media/hdd/ihsuan/gs_blender; L=outputs/rss_logs; P=ablation/pilot_robosoft; PY="conda run --no-capture-output -n vistacfusion python -u"
step() { echo "$(date '+%m-%d %H:%M') [loo3 pose-only] $*" >> $L/rss2_kin_round3.log; }
R="kinloo3_algpo kinloo3_algpo_seed1 kinloo3_algpo_seed2"
for r in $R; do until [ -f runs/rss2_$r/.train_done ]; do sleep 900; done; done
while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -nr | head -1) -lt 16000 ]; do sleep 300; done
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
step "evaluate on real_loo3_kin_test (GPU $CUDA_VISIBLE_DEVICES)"
for ck in best_depth.pt best_pose.pt; do tag=loo3kin; [ $ck = best_pose.pt ] && tag=loo3kin_bp
  $PY $P/eval_cross_session.py --device cuda:0 --batch 16 --ckpt $ck --json $P/rss2_kinloo3_results.json --root $G/real_loo3_kin_test --tag $tag \
    --model ablation/encoder/tac_sitr_single.yaml $(for r in $R; do printf '%s:rss2_ ' $r; done) 2>&1 | grep -v Warning >> $L/rss2_kin_round3.log
done
step "done"
