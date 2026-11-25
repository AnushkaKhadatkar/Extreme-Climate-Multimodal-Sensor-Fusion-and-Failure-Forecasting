#!/usr/bin/env bash
# The queue behind the single-sensor reliability sweep (docs/RUN_LOG.md, "plan for the two-failure test and three more
# seed pairs"), run in ONE detached container from a frozen snapshot of the repo mounted at /workspace:
#   1. wait for the reliability sweep to finish (if it makes no progress for 30 min, run its resumable script here)
#   2. two-failure grid on val, seeds 666 111 222
#   3. train + evaluate seed pairs 333, 444, 555 (M5p and M4bp of one seed side by side, as for seeds 111 / 222)
#   4. two-failure grid on val for the new seeds, then on test_clear for all six seeds (the primary endpoints)
# Every step is resumable: start the same container command again and finished work is skipped. A failed step is
# reported and the queue carries on; the last line says how many failed. Needs --gpus all --shm-size 32g.
set -u
OUT=/opt/OpenPCDet/output
Q=$OUT/gate_queue; mkdir -p $Q
TOOLS=/workspace/models/model1/tools
SWEEP=$OUT/reliability_tracking
fails=0
say () { echo "$(date -u +%FT%TZ) QUEUE $*" | tee -a $Q/queue.log; }

# ---- 1. wait for the sweep
say "waiting for the reliability sweep"
while [ ! -f $SWEEP/ece_M4bp_s222_lidar_fog_1.0.json ]; do
  newest=$(find $SWEEP -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -n 1); newest=${newest%.*}
  if [ $(( $(date +%s) - ${newest:-0} )) -gt 1800 ]; then
    say "sweep has made no progress for 30 min: finishing it from the queue"
    bash $TOOLS/run_reliability_tracking.sh >> $Q/sweep_resume.log 2>&1 || fails=$((fails+1))
    break
  fi
  sleep 120
done
sleep 120   # let the last condition finish writing

# ---- 2. two-failure grid on val, old seeds
say "two-failure grid, val, seeds 666 111 222"
SPLIT=val bash $TOOLS/run_two_failure.sh >> $Q/two_failure_val.log 2>&1 || { say "FAILED two-failure val (old seeds)"; fails=$((fails+1)); }

# ---- 3. three more seed pairs
mkdir -p /opt/OpenPCDet/tools/cfgs/model1
cp /workspace/models/model1/configs/stf_multimodal_dataset.yaml /opt/OpenPCDet/tools/cfgs/dataset_configs/
cp /workspace/models/model1/configs/model1_*.yaml /opt/OpenPCDet/tools/cfgs/model1/
sed -i 's/USE_AMP: True/USE_AMP: False/' /opt/OpenPCDet/tools/cfgs/model1/model1_*.yaml

train_one () {   # label cfgname tag seed
  label=$1; cfgname=$2; tag=$3; seed=$4
  done_marker=$OUT/model1/$cfgname/$tag/model1_logs/ece_test_dense_fog.json
  if [ -f $done_marker ]; then say "skip $label (already complete)"; return 0; fi
  # A resumed run must score ALL checkpoints on val again: OpenPCDet's --eval_all skips the ones its record lists, and
  # the new eval_all_val.log would then hold only the rest, so "best on val" would silently pick from a subset.
  rm -rf $OUT/model1/$cfgname/$tag/eval/eval_all_default
  say "start $label seed $seed; $(grep -n -E 'USE_AMP|USE_CAMERA|GATE_ENABLED|GATE_R_FLOOR' /opt/OpenPCDet/tools/cfgs/model1/$cfgname.yaml | tr '\n' ' ')"
  PYTHONPATH=/workspace/models/model1 MODEL1_CFG=cfgs/model1/$cfgname.yaml EXTRA_TAG=$tag \
    ENTRY_SCRIPT=openpcdet_entry_seed.py M1_SEED=$seed bash $TOOLS/train_and_eval.sh >> $Q/train_${label}.log 2>&1
  rc=$?
  say "finished $label exit=$rc"
  return $rc
}

for s in 333 444 555; do
  train_one M5p_s$s  model1_lidar_rgb_photo        m5p_floor0.1_photo_fp32_seed$s $s & p1=$!
  sleep 90                                                   # stagger the start-up (dataset infos, numba cache)
  train_one M4bp_s$s model1_lidar_rgb_nogate_photo m4bp_nogate_photo_fp32_seed$s  $s & p2=$!
  wait $p1 || fails=$((fails+1))
  wait $p2 || fails=$((fails+1))
done

# ---- 4. the grid for the new seeds on val, then the primary endpoints on test_clear for all six
NEW="M5p_s333 M4bp_s333 M5p_s444 M4bp_s444 M5p_s555 M4bp_s555"
ALL="M5p_s666 M4bp_s666 M5p_s111 M4bp_s111 M5p_s222 M4bp_s222 $NEW"
say "two-failure grid, val, new seeds"
SPLIT=val MODELS="$NEW" bash $TOOLS/run_two_failure.sh >> $Q/two_failure_val.log 2>&1 || { say "FAILED two-failure val (new seeds)"; fails=$((fails+1)); }
say "two-failure grid, test_clear, all six seeds"
SPLIT=test_clear MODELS="$ALL" bash $TOOLS/run_two_failure.sh >> $Q/two_failure_test_clear.log 2>&1 || { say "FAILED two-failure test_clear"; fails=$((fails+1)); }
say "QUEUE_DONE failed_steps=$fails"
exit $fails
