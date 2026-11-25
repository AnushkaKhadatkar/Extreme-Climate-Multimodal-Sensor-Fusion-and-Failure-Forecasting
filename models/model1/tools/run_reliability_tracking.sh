#!/usr/bin/env bash
# Reliability-tracking dose-response (docs/RUN_LOG.md, "advisor's hint, and the plan ..."): evaluate the best-on-val
# checkpoints of the three M5p seeds (gate on) and the three M4bp seeds (no gate) on clear VAL under six graded sensor
# failures (tools/eval_severity.py) at severities 0.1 .. 1.0, plus the clean run, logging per-frame r_lidar / r_cam.
# No training. Exploratory: val, synthetic channels (plus the lidar fog simulator), one checkpoint per seed.
#
# Resumable: a (model, condition) that already has a complete reliability log (781 frames) and an ECE json is skipped,
# so the same command can be re-run after an interruption. Run inside stf-model1:pinned with the repo mounted at
# /workspace, the volume at /opt/OpenPCDet/data/kitti_format_mm and models/model1/output at /opt/OpenPCDet/output.
#
# Env: MODELS (default: all six, space separated labels), SEVERITIES, CHANNELS (override for a smoke test).
set -u
mkdir -p /opt/OpenPCDet/tools/cfgs/model1
cp /workspace/models/model1/configs/stf_multimodal_dataset.yaml /opt/OpenPCDet/tools/cfgs/dataset_configs/
cp /workspace/models/model1/configs/model1_*.yaml /opt/OpenPCDet/tools/cfgs/model1/
sed -i 's/USE_AMP: True/USE_AMP: False/' /opt/OpenPCDet/tools/cfgs/model1/model1_*.yaml
# /workspace on the path: eval_severity.lidar_fog imports the corruption package from the repo root.
export PYTHONPATH=/workspace/models/model1:/workspace/models/model1/tools:/workspace
OUTP=/opt/OpenPCDet/output/reliability_tracking; mkdir -p $OUTP
VALINFOS=/opt/OpenPCDet/data/kitti_format_mm/kitti_infos_val.pkl
SEVERITIES=${SEVERITIES:-"0.1 0.25 0.5 0.75 1.0"}
CHANNELS=${CHANNELS:-"cam_blur cam_dark cam_haze cam_occlusion lidar_sparse lidar_fog"}
MODELS=${MODELS:-"M5p_s666 M5p_s111 M5p_s222 M4bp_s666 M4bp_s111 M4bp_s222"}

model_args () {   # label -> cfgname tag epoch
  case $1 in
    M5p_s666)  echo "model1_lidar_rgb_photo m5p_floor0.1_photo_fp32_seed666 61";;
    M5p_s111)  echo "model1_lidar_rgb_photo m5p_floor0.1_photo_fp32_seed111 71";;
    M5p_s222)  echo "model1_lidar_rgb_photo m5p_floor0.1_photo_fp32_seed222 69";;
    M4bp_s666) echo "model1_lidar_rgb_nogate_photo m4bp_nogate_photo_fp32_seed666 59";;
    M4bp_s111) echo "model1_lidar_rgb_nogate_photo m4bp_nogate_photo_fp32_seed111 68";;
    M4bp_s222) echo "model1_lidar_rgb_nogate_photo m4bp_nogate_photo_fp32_seed222 61";;
    *) echo "unknown model $1" >&2; return 1;;
  esac
}

run_one () {   # label chan sev     (chan = clean for the uncorrupted run)
  label=$1; chan=$2; sev=$3
  read cfgname tag ep <<< "$(model_args $label)"
  cond=$chan; [ "$chan" = "clean" ] && cond=clean || cond=${chan}_${sev}
  out=/opt/OpenPCDet/output/model1/$cfgname/$tag
  rel=$OUTP/rel_${label}_${cond}.jsonl
  if [ -f $OUTP/ece_${label}_${cond}.json ] && [ "$(wc -l < $rel 2>/dev/null || echo 0)" -ge 781 ]; then
    echo "$(date +%T) skip $label $cond (done)"; return
  fi
  rm -f $rel
  if [ "$chan" = "clean" ]; then
    unset M1_EVAL_CORRUPTION M1_SEVERITY
  else
    export M1_EVAL_CORRUPTION=eval_severity:$chan M1_SEVERITY=$sev
  fi
  M1_RELIABILITY_LOG=$rel python /workspace/models/model1/tools/openpcdet_entry.py test \
      --cfg_file cfgs/model1/$cfgname.yaml --extra_tag $tag --ckpt $out/ckpt/checkpoint_epoch_$ep.pth \
      --eval_tag rt_$cond > $OUTP/${label}_${cond}.log 2>&1
  rc=$?
  python /workspace/models/model1/tools/eval_calibration.py --result $out/eval/epoch_$ep/val/rt_$cond/result.pkl \
      --infos $VALINFOS --out $OUTP/ece_${label}_${cond}.json > $OUTP/ece_${label}_${cond}.txt 2>&1
  # keep the raw predictions next to the logs: the analysis needs per-frame recall, and the eval dir is overwritten
  # only if the same eval_tag is run again
  cp $out/eval/epoch_$ep/val/rt_$cond/result.pkl $OUTP/result_${label}_${cond}.pkl 2>/dev/null
  echo "$(date +%T) done $label $cond (rc=$rc, reliability frames: $(wc -l < $rel 2>/dev/null))"
}

for label in $MODELS; do
  run_one $label clean 0
  for chan in $CHANNELS; do
    for sev in $SEVERITIES; do run_one $label $chan $sev; done
  done
done
echo RELIABILITY_TRACKING_DONE
