#!/usr/bin/env bash
# Two-failure grid (docs/RUN_LOG.md, "plan for the two-failure test and three more seed pairs"): a lidar failure and a
# camera failure together, on the best-on-val checkpoint of each M5p (gate) / M4bp (no gate) seed. AP, ECE and per-frame
# reliability per condition. No training. Resumable: finished (model, condition) pairs are skipped.
#
# Env:  SPLIT  val (default) or test_clear
#       MODELS space-separated labels M5p_s<seed> / M4bp_s<seed> (default: seeds 666 111 222 of both)
#       CONDS_LIDAR, CONDS_CAM, SEVERITIES  (override for a smoke test only)
set -u
mkdir -p /opt/OpenPCDet/tools/cfgs/model1
cp /workspace/models/model1/configs/stf_multimodal_dataset.yaml /opt/OpenPCDet/tools/cfgs/dataset_configs/
cp /workspace/models/model1/configs/model1_*.yaml /opt/OpenPCDet/tools/cfgs/model1/
sed -i 's/USE_AMP: True/USE_AMP: False/' /opt/OpenPCDet/tools/cfgs/model1/model1_*.yaml
export PYTHONPATH=/workspace/models/model1:/workspace/models/model1/tools:/workspace
SPLIT=${SPLIT:-val}
OUTP=/opt/OpenPCDet/output/two_failure/$SPLIT; mkdir -p $OUTP
INFOS=/opt/OpenPCDet/data/kitti_format_mm/kitti_infos_${SPLIT}.pkl
case $SPLIT in val) NFRAMES=781;; test_clear) NFRAMES=1847;; *) echo "unknown SPLIT $SPLIT" >&2; exit 1;; esac
MODELS=${MODELS:-"M5p_s666 M4bp_s666 M5p_s111 M4bp_s111 M5p_s222 M4bp_s222"}
CONDS_LIDAR=${CONDS_LIDAR:-"lidar_fog lidar_sparse"}
CONDS_CAM=${CONDS_CAM:-"cam_blur cam_occlusion"}
SEVERITIES=${SEVERITIES:-"0.5 1.0"}
READ_LOGS=/workspace/baseline/scripts/07_read_eval_logs.py
failed=0

run_one () {   # label cond combo sev      (cond = clean for the uncorrupted run)
  label=$1; cond=$2; combo=$3; sev=$4
  seed=${label##*_s}
  case $label in
    M5p_s*)  cfgname=model1_lidar_rgb_photo;        tag=m5p_floor0.1_photo_fp32_seed$seed;;
    M4bp_s*) cfgname=model1_lidar_rgb_nogate_photo; tag=m4bp_nogate_photo_fp32_seed$seed;;
    *) echo "unknown model $label" >&2; failed=1; return;;
  esac
  out=/opt/OpenPCDet/output/model1/$cfgname/$tag
  rel=$OUTP/rel_${label}_${cond}.jsonl
  if [ -f $OUTP/ece_${label}_${cond}.json ] && [ "$(wc -l < $rel 2>/dev/null || echo 0)" -ge $NFRAMES ]; then
    echo "$(date +%T) skip $label $cond (done)"; return
  fi
  # the same best-on-val rule the training script used, applied to the same val log
  ckpt=$(python $READ_LOGS best --log $out/model1_logs/eval_all_val.log --ckpt-dir $out/ckpt --print-ckpt-only)
  if [ ! -f "$ckpt" ]; then echo "$(date +%T) FAIL $label $cond: no best checkpoint (got '$ckpt')"; failed=1; return; fi
  ep=$(basename $ckpt .pth); ep=${ep##*_}
  rm -f $rel
  if [ "$cond" = "clean" ]; then
    unset M1_EVAL_CORRUPTION M1_COMBO M1_SEVERITY
  else
    export M1_EVAL_CORRUPTION=eval_combo:combo M1_COMBO=$combo M1_SEVERITY=$sev
  fi
  tagname=tf_${cond}
  splitargs=()
  [ "$SPLIT" != "val" ] && splitargs=(--set DATA_CONFIG.DATA_SPLIT.test $SPLIT DATA_CONFIG.INFO_PATH.test kitti_infos_${SPLIT}.pkl)
  M1_RELIABILITY_LOG=$rel python /workspace/models/model1/tools/openpcdet_entry.py test --cfg_file cfgs/model1/$cfgname.yaml \
      --extra_tag $tag --ckpt $ckpt --eval_tag $tagname "${splitargs[@]}" > $OUTP/${label}_${cond}.log 2>&1
  rc=$?
  result=$out/eval/epoch_$ep/$SPLIT/$tagname/result.pkl
  python /workspace/models/model1/tools/eval_calibration.py --result $result --infos $INFOS \
      --out $OUTP/ece_${label}_${cond}.json > $OUTP/ece_${label}_${cond}.txt 2>&1 || rc=1
  cp $result $OUTP/result_${label}_${cond}.pkl 2>/dev/null
  [ $rc -ne 0 ] && failed=1
  echo "$(date +%T) done $label $cond epoch $ep (rc=$rc, reliability frames: $(wc -l < $rel 2>/dev/null))"
}

for label in $MODELS; do
  run_one $label clean none 0
  for l in $CONDS_LIDAR; do
    for c in $CONDS_CAM; do
      for sev in $SEVERITIES; do run_one $label ${l}+${c}_${sev} ${l}+${c} $sev; done
    done
  done
done
echo "TWO_FAILURE_DONE split=$SPLIT failed=$failed"
exit $failed
