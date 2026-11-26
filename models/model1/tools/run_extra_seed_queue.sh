#!/usr/bin/env bash
# One more M5p / M4bp seed pair behind the main queue (docs/RUN_LOG.md, "Amendment 2": seed 777, 7 pairs in total).
# Waits for run_gate_queue.sh to finish cleanly, then does for the new seed exactly what that queue does for seeds
# 333-555: train + evaluate both configs side by side, then the two-failure grid on val and on test_clear.
#
# Run in its own detached container with the SAME frozen repo snapshot at /workspace as the main queue and this file
# mounted at /q/run_extra_seed_queue.sh. Resumable like the main queue. Needs --gpus all --shm-size 32g.
set -u
OUT=/opt/OpenPCDet/output
Q=$OUT/gate_queue; mkdir -p $Q
TOOLS=/workspace/models/model1/tools
SEED=${SEED:-777}
fails=0
say () { echo "$(date -u +%FT%TZ) EXTRA $*" | tee -a $Q/queue_extra.log; }

say "seed $SEED waiting for the main queue to finish without failed steps"
while ! grep -q "QUEUE_DONE failed_steps=0" $Q/queue.log 2>/dev/null; do sleep 120; done

mkdir -p /opt/OpenPCDet/tools/cfgs/model1
cp /workspace/models/model1/configs/stf_multimodal_dataset.yaml /opt/OpenPCDet/tools/cfgs/dataset_configs/
cp /workspace/models/model1/configs/model1_*.yaml /opt/OpenPCDet/tools/cfgs/model1/
sed -i 's/USE_AMP: True/USE_AMP: False/' /opt/OpenPCDet/tools/cfgs/model1/model1_*.yaml

train_one () {   # label cfgname tag      (identical to run_gate_queue.sh)
  label=$1; cfgname=$2; tag=$3
  done_marker=$OUT/model1/$cfgname/$tag/model1_logs/ece_test_dense_fog.json
  if [ -f $done_marker ]; then say "skip $label (already complete)"; return 0; fi
  rm -rf $OUT/model1/$cfgname/$tag/eval/eval_all_default
  say "start $label seed $SEED; $(grep -n -E 'USE_AMP|USE_CAMERA|GATE_ENABLED|GATE_R_FLOOR' /opt/OpenPCDet/tools/cfgs/model1/$cfgname.yaml | tr '\n' ' ')"
  PYTHONPATH=/workspace/models/model1 MODEL1_CFG=cfgs/model1/$cfgname.yaml EXTRA_TAG=$tag \
    ENTRY_SCRIPT=openpcdet_entry_seed.py M1_SEED=$SEED bash $TOOLS/train_and_eval.sh >> $Q/train_${label}.log 2>&1
  rc=$?
  say "finished $label exit=$rc"
  return $rc
}

train_one M5p_s$SEED  model1_lidar_rgb_photo        m5p_floor0.1_photo_fp32_seed$SEED & p1=$!
sleep 90
train_one M4bp_s$SEED model1_lidar_rgb_nogate_photo m4bp_nogate_photo_fp32_seed$SEED  & p2=$!
wait $p1 || fails=$((fails+1))
wait $p2 || fails=$((fails+1))

for split in val test_clear; do
  say "two-failure grid, $split, seed $SEED"
  SPLIT=$split MODELS="M5p_s$SEED M4bp_s$SEED" bash $TOOLS/run_two_failure.sh >> $Q/two_failure_${split}.log 2>&1 \
    || { say "FAILED two-failure $split (seed $SEED)"; fails=$((fails+1)); }
done
say "EXTRA_DONE failed_steps=$fails"
exit $fails
