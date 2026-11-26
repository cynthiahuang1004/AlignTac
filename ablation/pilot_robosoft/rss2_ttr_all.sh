#!/bin/bash
# Test-time alignment (AlignTac inference: student pose -> 6 aligner steps against the mesh) on every finished student,
# baselines included, so every table row has a "+ alignment" number. Evaluation only (diag/rss2_ttr_pose.py; keys already
# in the JSON are skipped, nothing is overwritten). Same-K aligner for every row of a budget:
#   sensor A: outputs/rss2_aligner_kin_k<K>/aligner.pt, roots testA / s2kin (1,813) / s2half (464) / s2test (904) -> rss2_kin_ttr_results.json
#   sensor B: outputs/aligner_S_k<K>_m/aligner.pt, root real_gelslim40_test_mesh (fixed crop 1.0)          -> rss2_sensorB_ttr.json
# Oracle (all session-1 labels): K = 100 aligner. Loops every 30 min until outputs/rss_logs/rss2_ttr_all.stop exists.
# usage: setsid nohup bash ablation/pilot_robosoft/rss2_ttr_all.sh &
cd /media/hdd/ihsuan/VisTacFusion/AlignTac; export PYTHONPATH=/media/hdd/ihsuan/VisTacFusion/AlignTac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=/media/hdd/ihsuan/gs_blender; L=outputs/rss_logs; P=ablation/pilot_robosoft; PY="conda run --no-capture-output -n vistacfusion python -u"
TTR=$P/diag/rss2_ttr_pose.py; JA=$P/rss2_kin_ttr_results.json; JB=$P/rss2_sensorB_ttr.json
step() { echo "$(date '+%m-%d %H:%M') [ttr] $*" >> $L/rss2_ttr_all.log; }
exec 9> $L/rss2_ttr_all.lock; flock -n 9 || { step "another instance is running, leaving"; exit 0; }
has() { python3 -c "import json,os,sys; d=json.load(open('$1')) if os.path.exists('$1') else {}; sys.exit(0 if '$2' in d else 1)"; }
gpu() { while :; do l=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1)
          [ ${l#*, } -ge 6000 ] && { export CUDA_VISIBLE_DEVICES=${l%%,*}; return; }; sleep 300; done; }
done_run() { [ -f runs/$1/best_pose.pt ] && [ -f runs/$1/best_depth.pt ] || return 1   # finished: marker, final checkpoint, or an old (pilot_) paper run
             [ -f runs/$1/.train_done ] || [ -f runs/$1/final.pt ] || [[ $1 == pilot_* ]]; }
while [ ! -f $L/rss2_ttr_all.stop ]; do
  # ---- sensor A (one call per budget and root; the script skips keys already present) ----
  for K in 10 25 50 100; do A=outputs/rss2_aligner_kin_k$K/aligner.pt; [ -f $A ] || continue
    for rt in real_filtered_kin_testA:testA real_s2_kin_all:s2kin real_s2_kin_testhalf_c464:s2half real_s2_kin_testhalf:s2test; do t=${rt#*:}_ttr; R=""
      for v in realonly st rf rfpo rfg rfsim rfgsim rfgls rfglspo r2gls rcpg blender gank ganfull rf_s2 st_s2 rfpo_s2 rfg_s2 rfgls_s2 icp gd grid mt_w1 rfgrand rfgora rfg_u25 rfg_u50 st_u25 st_u50 nz0 nz05 nz1 nz2 nz4 nz8; do [ -f $P/data_kin_k${K}_$v.yaml ] || continue
        for sd in "" _seed1 _seed2; do r=kin_k${K}_$v$sd; done_run rss2_$r || continue; has $JA rss2_$r/$t || R="$R $r:rss2_:$A"; done; done
      [ -n "$R" ] || continue; gpu
      $PY $TTR --view 0.017502 --root $G/${rt%%:*} --json $JA --tag $t $R 2>&1 | grep -E ' n=' >> $L/rss2_ttr_all.log
    done; done
  if done_run rss2_kin_all_oracle; then for rt in real_filtered_kin_testA:testA real_s2_kin_all:s2kin real_s2_kin_testhalf_c464:s2half real_s2_kin_testhalf:s2test; do
      t=${rt#*:}_ttr; has $JA rss2_kin_all_oracle/$t && continue; gpu
      $PY $TTR --view 0.017502 --root $G/${rt%%:*} --json $JA --tag $t kin_all_oracle:rss2_:outputs/rss2_aligner_kin_k100/aligner.pt 2>&1 | grep -E ' n=' >> $L/rss2_ttr_all.log
    done; fi
  # ---- sensor B ----
  for K in 10 25 50 100; do A=outputs/aligner_S_k${K}_m/aligner.pt; R=""
    for pv in pilot_:realonly_m pilot_:maplnr_m rss2_:maplnrpo_m rss2_:maplnrg_m rss2_:maplnrgls_m rss2_:maplnrg75_m rss2_:realonly_m13 rss2_:blender_m rss2_:gan40m rss2_:semipm_m; do
      pre=${pv%%:*}; v=${pv#*:}; [ -f $P/data_S_k${K}_$v.yaml ] || continue
      for sd in "" _seed1 _seed2; do r=S_k${K}_$v$sd; done_run $pre$r || continue; has $JB $pre$r/sensorB_mesh_ttr || R="$R $r:$pre:$A"; done; done
    [ -n "$R" ] || continue; gpu
    $PY $TTR --view 0.012 --fixed-crop 1.0 --root $G/real_gelslim40_test_mesh --json $JB --tag sensorB_mesh_ttr $R 2>&1 | grep -E ' n=' >> $L/rss2_ttr_all.log
  done
  sleep 1800
done
step "stop file found, leaving"
