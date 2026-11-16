#!/bin/bash
# Evaluation-only items (A) of the paper on the corrected labels, K = 25 unless noted (RSS_ROUND2_RESULTS.md D20):
#  1. L1-search labels (Table II "Mesh / L1 search": render-and-compare search without the aligner, keep 1/2, as real_pseudo_k25_rcp)
#  2. label pose errors of the Table II label roots            -> rss2_kin_label_pose_errors.json
#  3. aligner convergence + basin (Fig. 7) on the 530 test frames -> rss2_kin_aligner_convergence.json
#  4. test-time pose refinement (Fig. 8), K = 10 / 25 / 100, Labeled only / AlignTac / AlignTac pose-only -> rss2_kin_pose_refine_results.json
#  5. optimization baselines + basin sweep (session 1) and on the session-2 pool -> rss2_kin_fit_baselines_{k25,s2_k25}.json
# Every step is skipped if its output exists. usage: setsid nohup bash ablation/pilot_robosoft/rss2_kin_evalA.sh &
cd /media/hdd/ihsuan/VisTacFusion/AlignTac; export PYTHONPATH=/media/hdd/ihsuan/VisTacFusion/AlignTac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=/media/hdd/ihsuan/gs_blender; L=outputs/rss_logs; P=ablation/pilot_robosoft; S=scripts/tactile_render; PY="conda run --no-capture-output -n vistacfusion python -u"
step() { echo "$(date '+%m-%d %H:%M') [kin evalA] $*" >> $L/rss2_kin_evalA.log; }
fail() { step "FAILED: $*"; exit 1; }
exec 9> $L/rss2_kin_evalA.lock; flock -n 9 || { step "another instance is running, leaving"; exit 0; }
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
step "start on GPU $CUDA_VISIBLE_DEVICES"
if [ ! -f $G/real_pseudo_kin_k25_rcp/pseudo_manifest.json ]; then step "1. L1-search labels"
  $PY $S/pseudo_label_rc.py --run kin_k25_realonly --prefix rss2_ --gan outputs/rss2_tactile_gan_kin_k25 --keep-frac 0.5 --pose-all --eval-gt --device cuda:0 \
    --src-root $G/real_pseudo_kin_k25_ng --real-root $G/real_filtered_kin --out-root $G/real_pseudo_kin_k25_rcp > $L/rss2_pseudo_kin_k25_rcp.log 2>&1 || fail "rcp labels"; fi
step "rcp labels: $(grep -A5 '^labels' $L/rss2_pseudo_kin_k25_rcp.log | tr '\n' '|')"
[ -f $P/rss2_kin_label_pose_errors.json ] || { step "2. label pose errors"; $PY paper/scripts/label_pose_errors.py --out $P/rss2_kin_label_pose_errors.json \
  --roots ro_tp0=real_pseudo_kin_k25_tp0,rcp=real_pseudo_kin_k25_rcp,ro_al=real_pseudo_kin_k25_al >> $L/rss2_kin_evalA.log 2>&1 || fail "label pose errors"; }
[ -f $P/rss2_kin_aligner_convergence.json ] || { step "3. aligner convergence"; $PY paper/scripts/aligner_convergence.py --device cuda:0 --run kin_k25_realonly --prefix rss2_ \
  --aligner outputs/rss2_aligner_kin_k25/aligner.pt --real-root $G/real_filtered_kin_testA --label-metrics --out $P/rss2_kin_aligner_convergence.json 2>&1 | grep -v Warning | tail -n 4 >> $L/rss2_kin_evalA.log; }
[ -f $P/rss2_kin_pose_refine_results.json ] || { step "4. test-time refinement"; R=""; for K in 10 25 100; do for v in realonly rf rfpo; do R="$R kin_k${K}_$v:rss2_:$K"; done; done
  $PY $P/eval_pose_refine.py --device cuda:0 --aligner-fmt 'outputs/rss2_aligner_kin_k{K}{atag}/aligner.pt' --real-root $G/real_filtered_kin_testA --first-name testA \
    --s2-root $G/real_s2_kin_curated854 --json $P/rss2_kin_pose_refine_results.json $R 2>&1 | grep -v Warning | tail -n 22 >> $L/rss2_kin_evalA.log; }
[ -f $P/rss2_kin_fit_baselines_k25.json ] || { step "5a. optimization baselines, session 1"; $PY $S/fit_baselines.py --al-root $G/real_pseudo_kin_k25_al --real-root $G/real_filtered_kin \
  --aligner outputs/rss2_aligner_kin_k25/aligner.pt --perturb 10,15,20,25,30 --out $P/rss2_kin_fit_baselines_k25.json --device cuda:0 2>&1 | grep -v Warning | tail -n 25 >> $L/rss2_kin_evalA.log; }
[ -f $P/rss2_kin_fit_baselines_s2_k25.json ] || { step "5b. optimization baselines, session-2 pool"; $PY $S/fit_baselines.py --al-root $G/real_pseudo_kin_s2_k25_al --real-root $G/real_s2_kin_pool \
  --aligner outputs/rss2_aligner_kin_k25/aligner.pt --out $P/rss2_kin_fit_baselines_s2_k25.json --device cuda:0 2>&1 | grep -v Warning | tail -n 15 >> $L/rss2_kin_evalA.log; }
step "done"
