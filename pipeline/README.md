# STF data pipeline: files in Azure, queried with DuckDB

A batch pipeline that checks the capstone's data, catalogs every file with a checksum, builds fact and dimension tables as
Parquet, stores everything in Azure Data Lake Storage Gen2, and queries it with DuckDB.

```
 PC (SSD)                                                                    Azure (container "stf")
 ---------------------------------------------------------------             -------------------------------
 raw STF files --(baseline/scripts, data_prep)--> images, lidar,
                                                  labels, calib
        |                                              |
        v                                              v
 [1 sources] -> [2 catalog: size + SHA-256] -> [3 build: Parquet + DuckDB] -> [4 check] -> [5 upload + verify] --> raw/
                                                                                                                  processed/
                                                                                                                  results/
                                                                                                                  tables/
                                                     [6 query: DuckDB reads tables/ from Azure] <-----------------------
```

## Why this design

The data is mostly images and lidar scans, so files stay files (object storage) and the warehouse holds structured tables
*about* them. DuckDB queries the Parquet tables on this PC or directly in Azure. It is not a hosted database server: the
data is online, the query engine runs where you call it. Azure Synapse was the first choice, but the student subscription
refused to create the SQL server it needs in the regions tried.

Training reads a **local** copy of the data; Azure is the shared, durable store.

## Setup (once)

1. Python 3.12: `python -m venv ..\.venv-pipeline` then `..\.venv-pipeline\Scripts\python.exe -m pip install duckdb pytest`
2. azcopy (Microsoft): download from <https://aka.ms/downloadazcopy-v10-windows>, check the file's digital signature is
   Microsoft's, put `azcopy.exe` in `..\.tools\azcopy\`.
3. Azure: a storage account with hierarchical namespace, a private container, and a **container** SAS token with
   Read, Add, Create, Write, List (no Delete), HTTPS only.
4. Put these in `..\.env` (outside the repository; never commit it or paste it anywhere):

```
AZURE_STORAGE_ACCOUNT=
AZURE_STORAGE_CONTAINER=
AZURE_STORAGE_SAS=""
```

## Run

From the repository root, with `py` = `..\.venv-pipeline\Scripts\python.exe`:

| Command | What it does |
| --- | --- |
| `py pipeline\run.py` | Sources, catalog, build, check, and the upload **plan**. Sends nothing |
| `py pipeline\run.py --upload` | The same, then upload, verify, and a query against Azure |
| `py pipeline\upload.py --execute --only tables` | Upload one part (`tables`, `kitti_format`, `camera_png`, `run_logs`, `raw_camera`) |
| `py pipeline\upload.py --verify --sample 20` | Compare Azure with the catalog; re-download 20 files and compare SHA-256 |
| `py pipeline\warehouse.py query "SELECT ..."` | Query the local warehouse |
| `py pipeline\warehouse.py query --azure "SELECT ..."` | Query the tables in Azure |
| `py -m pytest pipeline\tests` | Tests (no network, no real data needed) |

An interrupted upload resumes when the same command is run again. Logs: `data/warehouse/logs/`.

## For teammates: get everything and start working

What is stored, how to fetch only specific data, file formats and table columns: **[`DATA_GUIDE.md`](../DATA_GUIDE.md)**.

You need: Windows with an NVIDIA GPU (for training), Python 3.10+, git, Docker Desktop, about 60 GB of free disk for the
`train` download plus the loaded images.

1. The storage owner gives you access: **Storage Blob Data Reader** on the storage account (Access control (IAM)), or a
   read-only token sent privately.
2. `git clone` this repository into a folder of its own, e.g. `C:\work\stf-repo`.
3. Create `..\.env` (next to the checkout, never inside it):

```
AZURE_STORAGE_ACCOUNT=stfdata298a
AZURE_STORAGE_CONTAINER=stf
# only if you were given a token; without it azcopy asks you to sign in
AZURE_STORAGE_SAS=""
```

4. From the repository root:

```
powershell -ExecutionPolicy Bypass -File pipeline\get_data.ps1
```

It installs the download tools, fetches the data, Docker images and baseline checkpoint into the folders the code expects,
checks every file's SHA-256 and loads the images. If it stops, run it again.

5. Build the Model 1 data volume and run its tests (a few minutes; it creates the index files in the volume itself):

```
powershell -File models\model1\docker\run_model1_docker.ps1
```

| Group (`-Get`) | Contents |
| --- | --- |
| `train` (default) | `processed`, `checkpoint`, `environment` |
| `processed` | converted lidar, labels, calibration, splits, index files; real camera images |
| `checkpoint` | the reproduced baseline's checkpoint (`baseline_checkpoint/` next to the checkout) |
| `environment` | both Docker images (built on an RTX 5090 stack: CUDA 12.8, PyTorch 2.7.1) |
| `results` | run logs, results and best/last checkpoints, to `run_logs/` next to the checkout |
| `code` | a snapshot of the repository (git is the live copy) |
| `raw` | the raw left-camera archive; only needed to redo the image processing |

**Download once.** Azure bills the storage owner for downloads beyond 100 GB a month.

**Not stored anywhere here:** radar, gated and thermal camera data, the right camera, weather-station and road-friction
readings, and the original lidar, label and calibration files. A model that needs them must get them from the STF source.

## Tables

| Table | One row per | Key columns |
| --- | --- | --- |
| `dim_split` | split | `split`, `expected_frames`, `role` |
| `dim_frame` | frame | `frame_id`, `split`, `stf_sequence`, `stf_frame`, `lidar_points`, `has_*` |
| `fact_label` | labelled object | `frame_id`, `class`, 2D box, 3D size and position |
| `dim_run` | trained model and seed | `run_id`, `model`, `seed`, `gate_enabled`, `camera_augmentation` |
| `dim_condition` | evaluation condition | `condition`, `lidar_channel`, `camera_channel`, `severity`, `sensors_degraded` |
| `fact_result` | run x split x condition x metric | `evaluation`, `metric`, `value`, `source_file` |
| `dim_file` | stored file | `blob_path`, `source`, `size_bytes`, `sha256` |

Example questions:

```sql
-- cars per split
SELECT f.split, count(*) AS cars FROM fact_label l JOIN dim_frame f USING (frame_id)
WHERE l.class = 'Car' GROUP BY f.split;

-- Car AP (moderate) on the real test splits, mean over seeds
SELECT r.model, f.split, round(avg(f.value), 2) AS ap, count(*) AS seeds
FROM fact_result f JOIN dim_run r USING (run_id)
WHERE f.evaluation = 'real_split' AND f.metric = 'car_3d_ap_moderate' GROUP BY ALL ORDER BY ALL;
```

## Quality checks

`warehouse.py check` fails the run unless: 7,829 frames with the five split counts; every frame has lidar, image, label
and calibration; no label or result without its frame or run; no duplicate result; known AP values match the run log; the
gate result recomputed from the tables matches the reported one; the expected file counts are in the catalog. The upload
refuses to start if the catalog's scan finds something that looks like a key or token.

## Limits

- The original raw lidar, labels and calibration files are not on this machine, so the pipeline here **starts from the
  converted lidar data**. Conversion scripts exist (`baseline/scripts/01`, `02`, `05`) and are run by hand; they are not
  a stage of `run.py`.
- The camera calibration file in `data/stf/` was recreated from the tone-mapping statistics (see
  `models/model1/data_prep/00_make_calib_from_stats.py`).
- The baseline's AP values are typed in from `baseline/README.md`; its evaluation logs are on another machine.
- Upload verification compares names and sizes for every file and SHA-256 for a sample.
- STF is licensed for non-commercial research. Keep the container private and share it only within the team.
- The SAS token expires; generate a new one and update `.env`.
