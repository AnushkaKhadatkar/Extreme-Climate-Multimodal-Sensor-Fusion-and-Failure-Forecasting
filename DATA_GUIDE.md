# Data guide: what we have in Azure and how to get just what you need

For teammates **and their coding agents**. Read this before downloading or processing anything: the processed data
already exists, so you should not need to rebuild it from raw files.

Pipeline internals: `pipeline/README.md`. Project rules: `context.md`. (Until it is merged into `main`, this work is on
the git branch `data-pipeline`.)

## Rules for agents

1. **Check size before downloading** (`--plan`), and download the smallest selection that does the job. Ask the person
   before downloading more than a few GB: the storage owner pays for downloads beyond 100 GB a month.
2. **Read only.** Never upload, overwrite or delete anything in Azure unless the storage owner asks for it.
3. **Never print, log, commit or paste the access token** or the contents of `.env`.
4. For questions about frames, labels or results, **query the tables** instead of downloading files.
5. Do not rebuild processed data from the raw archive unless you are changing the image processing.
6. Protocol: **train on clear weather only.** `test_light_fog` and `test_dense_fog` are never used for training or
   tuning (`context.md`).

## Where it is

Azure storage account `stfdata298a`, private container `stf` (West US 2). About 76 GiB in about 65,000 files; the
catalog table `dim_file` is the exact, current list.

| Folder in `stf` | `-Get` group | Size (GiB) | What it is |
| --- | --- | --- | --- |
| `processed/kitti_format/` | `processed` | 6.8 | lidar, labels, calibration, split lists, index files, object database |
| `processed/model1/image_2/` | `processed` | 15.4 | camera images (the real ones) |
| `checkpoints/baseline/` | `checkpoint` | 0.15 | reproduced baseline checkpoint (PV-RCNN, epoch 67) |
| `environment/` | `environment` | 9.4 | `docker save` of `stf-openpcdet:pinned` and `stf-model1:pinned` |
| `results/run_logs/` | `results` | 7.7 | logs, metrics, predictions, best and last checkpoints of our runs |
| `raw/stf/` | `raw` | 36.7 | raw left-camera archive (26 parts) and one calibration file |
| `code/` | `code` | 0.01 | repository snapshots and a copy of this guide (git is the live copy) |
| `tables/` | always fetched | 0.01 | the warehouse tables (Parquet) |

## What is NOT there

Radar, gated NIR and thermal (FIR) cameras, the right stereo camera, **weather-station and road-friction readings**, and
the original lidar, label and calibration archives (their converted versions are there). A model that needs any of these
must get them from the STF (DENSE) source. In particular a physics-informed forecaster driven by weather trajectories
cannot be built from this storage alone.

## Setup (once)

1. Access: the storage owner gives you the role **Storage Blob Data Reader**, or sends a read-only token privately.
2. Clone: `git clone -b data-pipeline <repository url>`
3. Create `.env` in the folder **above** the repository:

```
AZURE_STORAGE_ACCOUNT=stfdata298a
AZURE_STORAGE_CONTAINER=stf
# only if you were given a token; without it azcopy asks you to sign in
AZURE_STORAGE_SAS=""
```

4. Windows, from the repository root: `powershell -ExecutionPolicy Bypass -File pipeline\get_data.ps1`
   installs the tools and fetches everything needed to train (about 32 GiB). To install tools but fetch only the small
   code group: add `-Get code -NoDockerLoad`.

Below, `py` means `..\.venv-pipeline\Scripts\python.exe` (created by `get_data.ps1`). On macOS or Linux, use your own
Python with `duckdb` installed and put `azcopy` on your PATH; training needs an NVIDIA GPU.

## Get what you need

| I need | Command (from the repository root) |
| --- | --- |
| See what exists and how big | `py pipeline\download.py` |
| Everything to train a model | `py pipeline\download.py --get train --load-docker` |
| All processed data, no Docker | `py pipeline\download.py --get processed` |
| Lidar, labels, calibration of the validation split | `py pipeline\download.py --splits val --types lidar label calib` |
| Only camera images of dense fog | `py pipeline\download.py --splits test_dense_fog --types image` |
| Labels of every frame | `py pipeline\download.py --types label` |
| A few frames, all file types | `py pipeline\download.py --frames 000000 000042` |
| Frames I picked with a query | `py pipeline\download.py --frames @ids.txt --types lidar image` |
| One run's logs and checkpoints | `py pipeline\download.py --match "results/run_logs/2026-11-14_M5_*"` |
| The gate test results | `py pipeline\download.py --match "results/run_logs/2026-11-27_two_failure_gate/gate_queue/gate*"` |
| The baseline checkpoint | `py pipeline\download.py --get checkpoint` |

- Add `--plan` to any `--splits / --types / --frames / --match` command to see the file count and size first.
- `--splits`: `train`, `val`, `test_clear`, `test_light_fog`, `test_dense_fog`. `--types`: `lidar`, `label`, `calib`,
  `image`. In `--match`, `*` also crosses folder boundaries; quote the pattern.
- `--get` and the specific options cannot be combined. A misspelt name is an error, not an empty download.
- Every downloaded file is checked against its SHA-256. Re-run the same command to resume.

Files land where the code expects them:

```
<folder>/
  .env
  baseline_checkpoint/
  run_logs/
  team_bundle/{environment,code}/
  <repository>/
    baseline/data/kitti_format/          processed/kitti_format
      ImageSets/{train,val,test_*}.txt, id_mapping.csv
      training/{velodyne,label_2,calib,image_2}/
      gt_database/, kitti_infos_*.pkl, kitti_dbinfos_train.pkl
    data/model1/image_2/                 processed/model1/image_2
    data/stf/                            raw/stf
    data/warehouse/tables/               tables
```

After `--get train`, `powershell -File models\model1\docker\run_model1_docker.ps1` builds the Model 1 data volume and
runs the tests (a few minutes; it needs the **complete** processed data, not a selection).

## Formats

- **Frame ids** are six digits (`000000`). 7,829 frames: train 3,469, val 781, test_clear 1,847, test_light_fog 946,
  test_dense_fog 786.
- **Lidar** `velodyne/<id>.bin`: float32, 4 values per point (x, y, z, intensity 0-255), lidar frame.
  `numpy.fromfile(path, dtype=numpy.float32).reshape(-1, 4)`
- **Images** `data/model1/image_2/<id>.png`: 1920 x 1024, 8-bit RGB, made from the raw camera archive (demosaiced,
  tone-mapped, rectified; `models/model1/data_prep/`). **`kitti_format/training/image_2/` holds blank placeholders** used
  only by the lidar-only baseline: never train a camera model on them.
- **Labels** `label_2/<id>.txt`: KITTI rows: class, truncation, occlusion, alpha, 2D box, height, width, length, position
  x y z in the rectified camera frame, rotation. Classes: Car, Pedestrian, Cyclist, DontCare. Cars without a 3D box were
  relabelled DontCare in the conversion.
- **Calibration** `calib/<id>.txt`: `P0`-`P3`, `R0_rect`, `Tr_velo_to_cam`, `Tr_imu_to_velo`.
- **Metric:** Car 3D AP at IoU 0.5, KITTI easy/moderate/hard, 40 recall positions.

## Query without downloading

```
py pipeline\warehouse.py query "SELECT ..."            # tables on this machine (any download.py run fetches them)
py pipeline\warehouse.py query --azure "SELECT ..."    # straight from Azure; needs AZURE_STORAGE_SAS
```

| Table | Columns |
| --- | --- |
| `dim_split` | split, expected_frames, role |
| `dim_frame` | frame_id, split, stf_sequence, stf_frame, lidar_points, has_lidar, has_image, has_label, has_calib |
| `fact_label` | frame_id, object_index, class, truncated, occluded, alpha, bbox_x1..y2, height_m, width_m, length_m, x_m, y_m, z_m, rotation_y |
| `dim_run` | run_id, model, seed, config, uses_camera, gate_enabled, camera_augmentation |
| `dim_condition` | condition, lidar_channel, camera_channel, severity, sensors_degraded |
| `fact_result` | run_id, split, condition, evaluation, metric, value, source_file |
| `dim_file` | blob_path, source, local_path, size_bytes, sha256 |

`evaluation` is `real_split`, `two_failure` or `reliability_tracking`. Metrics: `car_3d_ap_easy|moderate|hard`, `ece`,
`dece_<range>`.

```sql
-- pick frames: validation frames with at least 5 cars (save the ids to ids.txt, then use --frames @ids.txt)
SELECT f.frame_id FROM dim_frame f JOIN fact_label l USING (frame_id)
WHERE f.split = 'val' AND l.class = 'Car' GROUP BY f.frame_id HAVING count(*) >= 5 ORDER BY 1;

-- clear and fog AP by model, mean over seeds
SELECT r.model, f.split, round(avg(f.value), 2) AS ap, count(*) AS seeds
FROM fact_result f JOIN dim_run r USING (run_id)
WHERE f.evaluation = 'real_split' AND f.metric = 'car_3d_ap_moderate' GROUP BY ALL ORDER BY ALL;

-- what is stored under a folder
SELECT count(*) AS files, round(sum(size_bytes) / pow(2, 30), 2) AS gib FROM dim_file
WHERE blob_path LIKE 'results/run_logs/2026-11-27%';
```

## Run logs (`results/run_logs/`)

| Folder | Contents |
| --- | --- |
| `2026-11-13_M3_nan_investigation` | mixed-precision NaN investigation |
| `2026-11-14_M4_lidar_only…`, `…M5…`, `…M4b…` | lidar only; camera with gate; camera without gate (seed 666) |
| `2026-11-14_baseline_ece` | the baseline's calibration |
| `2026-11-14_sensor_failure_probe_v1`, `…gate_floor_probe_v2` | early failure probes |
| `2026-11-15_M5p…`, `…M4bp…` | with camera-failure augmentation, seeds 666 / 111 / 222 |
| `2026-11-15_photo_probe_v3` | failure probe of those models |
| `2026-11-25_reliability_tracking` | do the reliability scores follow degradation |
| `2026-11-27_two_failure_gate` | two sensors degraded, 7 seed pairs; checkpoints of seeds 333-777 |

What the results mean: `models/model1/docs/RUN_LOG.md` and `EVIDENCE_SHEET.md`.

## If something fails

| Symptom | Fix |
| --- | --- |
| `set AZURE_STORAGE_ACCOUNT…` | `.env` is missing or not in the folder above the repository |
| 403 / authorization error | token expired (it ends 31 August 2027 at the latest) or your role is not assigned yet |
| sign-in blocked | ask the storage owner for a read-only token |
| `azcopy not found` | run `pipeline\get_data.ps1` |
| `no tables on this machine` | run `py pipeline\download.py` once |
| download interrupted | run the same command again |

STF is licensed for non-commercial research. Keep the data private and within the team.
