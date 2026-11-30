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
