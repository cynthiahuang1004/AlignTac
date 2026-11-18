#!/bin/bash
# RSS round 2, D32: the extended-abstract experiment list on the corrected labels (old-label results stay where they are).
#   opt  optimization-based labels on the full K=25 pool (grid / ICP / gradient descent from the teacher pose, as P0-1)
#        -> roots real_pseudo_kin_k25_{grid,icp,gd} (keep 1.0, like real_pseudo_kin_k25_al) -> students kin_k25_{icp,gd,grid} x 3
#   loo  new objects from the mesh only (LOO-3, as P0-4): split real_loo3_kin(_test) -> aligner on the 9 seen objects (all their
#        corrected labels, renderer rss2_tactile_gan_kinloo) -> teacher rss2_kinloo_blender labels -> aligned + gated labels for the
#        held-out pool -> merged root -> students kinloo3_alg x 3 (+ kinloo3_oracle x 1, true labels for the pool) -> evaluation of
#        those and the kinloo_{blender,realonly} references on real_loo3_kin_test -> rss2_kinloo3_results.json
#   loc  single-touch localization on the corrected labels (rss2_localize.py --kin) -> rss2_kin_localize.json
# Jobs are inserted into the queue before the first round-3 job already there (diag/rss2_queue_insert.py, atomic).
# usage: setsid nohup bash ablation/pilot_robosoft/rss2_kin_round3.sh opt|loo|loc &
PART=$1
cd /media/hdd/ihsuan/VisTacFusion/AlignTac; export PYTHONPATH=/media/hdd/ihsuan/VisTacFusion/AlignTac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=/media/hdd/ihsuan/gs_blender; L=outputs/rss_logs; P=ablation/pilot_robosoft; S=scripts/tactile_render; J=$L/rss2_jobs_kin.tsv
PY="conda run --no-capture-output -n vistacfusion python -u"; HO="pattern_04_3_lines_angle_2 pattern_31_rod pattern_33"
step() { echo "$(date '+%m-%d %H:%M') [round3 $PART] $*" >> $L/rss2_kin_round3.log; }
fail() { step "FAILED: $*"; exit 1; }
exec 9> $L/rss2_kin_round3_$PART.lock; flock -n 9 || { step "another instance is running, leaving"; exit 0; }
gpu() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -nr | head -1) -lt 16000 ]; do sleep 300; done
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1); }
line() { printf 'rss2_%s\tbash %s/rss2_train.sh rss2_ %s %s >> %s/rss2_train.log 2>&1\n' "$1" $P "$1" "$2" $L; }
ins() { python3 $P/diag/rss2_queue_insert.py --jobs $J --before rss2_kin_k25_mt_w1 >> $L/rss2_kin_round3.log; }

case $PART in
opt)
  FD=outputs/rss2_fits/kin_s1_k25
  if [ ! -f $FD/fits_gd.json ]; then gpu; step "fit grid / ICP / GD on the full K=25 pool (GPU $CUDA_VISIBLE_DEVICES)"
    $PY $S/fit_baselines.py --al-root $G/real_pseudo_kin_k25_al --real-root $G/real_filtered_kin --aligner outputs/rss2_aligner_kin_k25/aligner.pt \
      --methods grid,icp,gd --step 1 --write-fits $FD --out $P/rss2_kin_fit_s1_k25_full.json --device cuda:0 > $L/rss2_kin_fit_s1_full.log 2>&1 || fail "fit_baselines"; fi
  for m in icp gd grid; do
    if [ ! -f $G/real_pseudo_kin_k25_$m/pseudo_manifest.json ]; then gpu; step "root $m (GPU $CUDA_VISIBLE_DEVICES)"
      $PY $S/pseudo_label_rc.py --src-root $G/real_pseudo_kin_k25_ng --real-root $G/real_filtered_kin --out-root $G/real_pseudo_kin_k25_$m \
        --run kin_k25_realonly --prefix rss2_ --gan outputs/rss2_tactile_gan_kin_k25 --fits $FD/fits_$m.json --keep-frac 1.0 --pose-all --eval-gt \
        --device cuda:0 > $L/rss2_pseudo_kin_k25_$m.log 2>&1 || fail "root $m"; fi
    step "labels $m: $(grep -A3 '^labels' $L/rss2_pseudo_kin_k25_$m.log | tr '\n' '|')"
    { for s in "" _seed1 _seed2; do line kin_k25_$m$s kin; done; } | ins
  done
  step "opt done" ;;
loo)
  [ -f $P/loo3_kin_test_frames.json ] || fail "split missing (diag/rss2_loo3_kin_split.py)"
  AL=outputs/rss2_aligner_kinloo9
  if [ ! -f $AL/aligner.pt ]; then gpu; step "aligner on the 9 seen objects (GPU $CUDA_VISIBLE_DEVICES)"
    $PY $S/train_aligner.py --k 0 --gan outputs/rss2_tactile_gan_kinloo --out $AL --steps 8000 --bs-real 64 --bs-sim 0 --real-root $G/real_filtered_kin \
      --exclude-objects $HO --device cuda:0 > $L/rss2_aligner_kinloo9.log 2>&1 || fail aligner; fi
  if [ ! -f $G/real_pseudo_kinloo3_ng/pseudo_manifest.json ]; then gpu; step "teacher labels, rss2_kinloo_blender (GPU $CUDA_VISIBLE_DEVICES)"
    $PY $S/pseudo_label.py --run kinloo_blender --prefix rss2_ --k 25 --real-root $G/real_loo3_kin --out-root $G/real_pseudo_kinloo3_ng \
      --device cuda:0 --pose --unlabeled-only --iou-thr 0 > $L/rss2_pseudo_kinloo3_ng.log 2>&1 || fail "teacher labels"; fi
  if [ ! -f $G/real_pseudo_kinloo3_al/pseudo_manifest.json ]; then gpu; step "aligned labels (GPU $CUDA_VISIBLE_DEVICES)"
    $PY $S/pseudo_label_rc.py --src-root $G/real_pseudo_kinloo3_ng --real-root $G/real_loo3_kin --run kinloo_blender --prefix rss2_ \
      --gan outputs/rss2_tactile_gan_kinloo --aligner $AL/aligner.pt --out-root $G/real_pseudo_kinloo3_al --keep-frac 1.0 --pose-all --eval-gt \
      --device cuda:0 > $L/rss2_pseudo_kinloo3_al.log 2>&1 || fail "aligned labels"; fi
  step "labels: $(grep -A4 '^labels' $L/rss2_pseudo_kinloo3_al.log | tr '\n' '|')"
  [ -d $G/real_pseudo_kinloo3_alg ] || $PY $P/diag/rss2_gate_aligned_root.py --src $G/real_pseudo_kinloo3_al --out $G/real_pseudo_kinloo3_alg >> $L/rss2_kin_round3.log 2>&1 || fail gate
  merge() {  # merge <held-out root> <out>: 9 seen objects from real_filtered_kin + the 3 held-out objects from $1 (new dirs only)
    [ -e $2 ] && return; for o in $G/real_filtered_kin/pattern_*; do n=$(basename $o); mkdir -p $2/$n
      src=$o; case " $HO " in *" $n "*) src=$1/$n;; esac
      for s in $src/session_*; do [ -d "$s" ] && ln -s $s $2/$n/$(basename $s); done; done; }
  merge $G/real_pseudo_kinloo3_alg $G/real_kinloo3_merge_alg
  merge $G/real_filtered_kin $G/real_kinloo3_merge_oracle
  for v in alg oracle; do D=$P/data_kinloo3_$v.yaml; [ -f $D ] || $PY - "$v" <<'PYEOF' || fail "config $v"
import sys, yaml
v = sys.argv[1]; P = "ablation/pilot_robosoft"
c = yaml.safe_load(open(f"{P}/data_kinloo_blender.yaml"))
c["real"].pop("test_objects", None)
c["real"]["root"] = f"/media/hdd/ihsuan/gs_blender/real_kinloo3_merge_{v}"
c["real"]["exclude_frames"] = f"{P}/loo3_kin_test_frames.json"
if v == "alg":
    c["real"]["dense_mask_keys"] = ["rc_pose"]
yaml.safe_dump(c, open(f"{P}/data_kinloo3_{v}.yaml", "w"), sort_keys=False)
print("wrote", f"{P}/data_kinloo3_{v}.yaml")
PYEOF
  done
  { line kinloo3_alg none; line kinloo3_alg_seed1 none; line kinloo3_alg_seed2 none; line kinloo3_oracle none; } | ins
  step "loo students queued; waiting for them to finish"
  R="kinloo3_alg kinloo3_alg_seed1 kinloo3_alg_seed2 kinloo3_oracle kinloo_blender kinloo_blender_seed1 kinloo_blender_seed2 kinloo_realonly kinloo_realonly_seed1 kinloo_realonly_seed2"
  for r in $R; do until [ -f runs/rss2_$r/.train_done ]; do sleep 900; done; done
  gpu; step "evaluate on real_loo3_kin_test (GPU $CUDA_VISIBLE_DEVICES)"
  for ck in best_depth.pt best_pose.pt; do tag=loo3kin; [ $ck = best_pose.pt ] && tag=loo3kin_bp
    $PY $P/eval_cross_session.py --device cuda:0 --batch 16 --ckpt $ck --json $P/rss2_kinloo3_results.json --root $G/real_loo3_kin_test --tag $tag \
      --model ablation/encoder/tac_sitr_single.yaml $(for r in $R; do printf '%s:rss2_ ' $r; done) 2>&1 | grep -v Warning >> $L/rss2_kin_round3.log
  done
  step "loo done" ;;
loc)
  gpu; step "localization (GPU $CUDA_VISIBLE_DEVICES)"
  $PY $P/rss2_localize.py --kin --device cuda:0 --json $P/rss2_kin_localize.json \
    kin_k25_realonly:rss2_:25 kin_k25_rfg:rss2_:25 kin_k25_blender:rss2_:25 kin_k100_realonly:rss2_:100 kin_k100_rfg:rss2_:100 kin_k100_blender:rss2_:100 \
    kin_k25_rfg_seed1:rss2_:25 kin_k25_rfg_seed2:rss2_:25 kin_k25_realonly_seed1:rss2_:25 kin_k25_realonly_seed2:rss2_:25 \
    kin_k25_blender_seed1:rss2_:25 kin_k25_blender_seed2:rss2_:25 > $L/rss2_kin_localize.log 2>&1 || fail localize
  step "loc done" ;;
*) echo "usage: $0 opt|loo|loc"; exit 1 ;;
esac
