#!/usr/bin/env python3
"""Data pipeline and DuckDB warehouse for the STF capstone data (files stay as files; the warehouse describes them).

    python pipeline/warehouse.py catalog    # list every file to be stored, with size and SHA-256 (cached)
    python pipeline/warehouse.py build      # frames, labels, runs, results -> Parquet tables + stf_warehouse.duckdb
    python pipeline/warehouse.py check      # fail loudly unless counts and known results match
    python pipeline/warehouse.py query "SELECT ..."            # against the local warehouse
    python pipeline/warehouse.py query --azure "SELECT ..."    # against the Parquet tables in Azure (after upload)

Nothing here uploads anything. Only the standard library and duckdb are needed. Output goes to data/warehouse/
(gitignored). Run results live outside the repository, in ../run_logs and models/model1/output.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = REPO.parent
KITTI = REPO / "baseline" / "data" / "kitti_format"
IMAGES = REPO / "data" / "model1" / "image_2"
OUTPUT = REPO / "models" / "model1" / "output"
OUT = REPO / "data" / "warehouse"
TABLES = OUT / "tables"
DB = OUT / "stf_warehouse.duckdb"

SPLIT_COUNTS = {"train": 3469, "val": 781, "test_clear": 1847, "test_light_fog": 946, "test_dense_fog": 786}
FRAMES = sum(SPLIT_COUNTS.values())
TEST_SPLITS = ["test_clear", "test_light_fog", "test_dense_fog"]

# What is stored in the cloud: (source name, local folder, folder in the container, path prefixes to leave out).
SOURCES = [
    ("raw_camera", REPO / "data" / "stf", "raw/stf", ()),
    ("camera_png", IMAGES, "processed/model1/image_2", ()),
    ("kitti_format", KITTI, "processed/kitti_format", ()),   # includes the blank placeholder images the baseline expects
    ("run_logs", BASE / "run_logs", "results/run_logs", ()),
    # What a teammate would otherwise have to rebuild or ask for.
    ("baseline_checkpoint", BASE / "baseline_checkpoint", "checkpoints/baseline", ()),
    ("environment", BASE / "team_bundle" / "environment", "environment", ()),   # docker save of both images
    ("code", BASE / "team_bundle" / "code", "code", ()),                        # git archive of the repository
]

# (config folder) -> (model, uses camera, gate on, camera-failure augmentation)
MODELS = {
    "model1_lidar_only": ("M4", False, False, False),
    "model1_lidar_rgb": ("M5", True, True, False),
    "model1_lidar_rgb_nogate": ("M4b", True, False, False),
    "model1_lidar_rgb_photo": ("M5p", True, True, True),
    "model1_lidar_rgb_nogate_photo": ("M4bp", True, False, True),
}
# The baseline's AP comes from its reproduction table (baseline/README.md); its evaluation logs are not on this PC.
BASELINE_AP = {"test_clear": (78.99, 76.59, 71.64), "test_light_fog": (68.07, 68.26, 66.49),
               "test_dense_fog": (38.23, 39.49, 38.75)}
SECRET_PATTERN = re.compile(rb"ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|[?&;]sig=[A-Za-z0-9%]{20,}")


# --------------------------------------------------------------------------------------------------------- parsers
def parse_label_line(line: str) -> dict:
    """One KITTI label row."""
    p = line.split()
    if len(p) < 15:
        raise ValueError(f"expected 15 fields in a KITTI label row, got {len(p)}: {line!r}")
    keys = ["truncated", "occluded", "alpha", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
            "height_m", "width_m", "length_m", "x_m", "y_m", "z_m", "rotation_y"]
    row = {"class": p[0], **{k: float(v) for k, v in zip(keys, p[1:15])}}
    row["occluded"] = int(row["occluded"])
    return row


def parse_car_ap(text: str):
    """(easy, moderate, hard) Car 3D AP R40 of the last evaluation in an OpenPCDet log, or None."""
    lines = text.splitlines()
    idx = [i for i, l in enumerate(lines) if l.startswith("Car AP_R40@0.70, 0.50, 0.50")]
    for l in (lines[idx[-1] + 1: idx[-1] + 6] if idx else []):
        m = re.match(r"3d\s+AP:\s*([\d.]+), ([\d.]+), ([\d.]+)", l)
        if m:
            return tuple(float(x) for x in m.groups())
    return None


def parse_condition(name: str) -> dict:
    """'lidar_fog+cam_blur_0.5' | 'cam_dark_1.0' | 'clean' -> which channel hit which sensor, at what severity."""
    row = {"condition": name, "lidar_channel": None, "camera_channel": None, "severity": 0.0, "sensors_degraded": 0}
    if name == "clean":
        return row
    m = re.fullmatch(r"(.+)_([0-9.]+)", name)
    if not m:
        raise ValueError(f"unrecognised condition name {name!r}")
    row["severity"] = float(m.group(2))
    for part in m.group(1).split("+"):
        key = {"lidar": "lidar_channel", "cam": "camera_channel"}[part.split("_")[0]]
        row[key] = part
        row["sensors_degraded"] += 1
    return row


# --------------------------------------------------------------------------------------------------------- tables
def write_table(con, name: str, columns: dict, rows: list) -> int:
    """rows (dicts) -> Parquet with explicit column types (so '000001' stays text) and a table in the warehouse."""
    staging = OUT / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    (TABLES / name).mkdir(parents=True, exist_ok=True)
    csv_path = staging / f"{name}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(columns))
        w.writeheader()
        w.writerows(rows)
    parquet = TABLES / name / f"{name}.parquet"
    spec = "{" + ", ".join(f"'{c}': '{t}'" for c, t in columns.items()) + "}"
    con.execute(f"COPY (SELECT * FROM read_csv('{csv_path.as_posix()}', header=true, columns={spec}, nullstr='')) "
                f"TO '{parquet.as_posix()}' (FORMAT parquet)")
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM read_parquet('{parquet.as_posix()}')")
    csv_path.unlink()
    return con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]


def frame_rows() -> list:
    rows = []
    with open(KITTI / "ImageSets" / "id_mapping.csv", newline="") as f:
        for m in csv.DictReader(f):
            fid = m["kitti_id"]
            velo = KITTI / "training" / "velodyne" / f"{fid}.bin"
            size = velo.stat().st_size if velo.exists() else None
            if size is not None and size % 16:
                raise ValueError(f"{velo}: size {size} is not a whole number of (x, y, z, intensity) float32 points")
            rows.append({"frame_id": fid, "split": m["split"], "stf_sequence": m["stf_sequence"],
                         "stf_frame": int(m["stf_frame"]), "lidar_points": None if size is None else size // 16,
                         "has_lidar": velo.exists(), "has_image": (IMAGES / f"{fid}.png").exists(),
                         "has_label": (KITTI / "training" / "label_2" / f"{fid}.txt").exists(),
                         "has_calib": (KITTI / "training" / "calib" / f"{fid}.txt").exists()})
    return rows


def label_rows(frames: list) -> list:
    rows = []
    for fr in frames:
        path = KITTI / "training" / "label_2" / f"{fr['frame_id']}.txt"
        if not path.exists():
            continue
        for i, line in enumerate(l for l in path.read_text().splitlines() if l.strip()):
            rows.append({"frame_id": fr["frame_id"], "object_index": i, **parse_label_line(line)})
    return rows


def run_rows() -> list:
    rows = [{"run_id": "baseline", "model": "baseline", "seed": None, "config": "pv_rcnn_stf", "uses_camera": False,
             "gate_enabled": False, "camera_augmentation": False}]
    for cfg, (model, cam, gate, aug) in MODELS.items():
        for d in sorted((OUTPUT / "model1" / cfg).glob("*")):
            seed = re.search(r"seed(\d+)$", d.name)
            if seed and (d / "model1_logs" / "eval_test_clear.log").exists():
                rows.append({"run_id": f"{model}_s{seed.group(1)}", "model": model, "seed": int(seed.group(1)),
                             "config": f"{cfg}/{d.name}", "uses_camera": cam, "gate_enabled": gate,
                             "camera_augmentation": aug})
    ids = [r["run_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"two run folders map to the same run id: {sorted(i for i in ids if ids.count(i) > 1)}")
    return rows


def _results(out: list, run: str, split: str, condition: str, evaluation: str, log: Path | None, ece: Path | None):
    base = {"run_id": run, "split": split, "condition": condition, "evaluation": evaluation}
    if log is not None and log.exists():
        ap = parse_car_ap(log.read_text(errors="ignore"))
        if ap is None:
            raise ValueError(f"no Car AP table in {log}")
        for level, v in zip(("easy", "moderate", "hard"), ap):
            out.append({**base, "metric": f"car_3d_ap_{level}", "value": v, "source_file": log.relative_to(BASE).as_posix()})
    if ece is not None and ece.exists():
        d = json.loads(ece.read_text())
        src = ece.relative_to(BASE).as_posix()
        out.append({**base, "metric": "ece", "value": d["overall"]["ece"], "source_file": src})
        for name, v in d.get("by_range", {}).items():
            if v.get("ece") is not None and v["ece"] == v["ece"]:        # skip NaN (an empty range bin)
                out.append({**base, "metric": f"dece_{name}", "value": v["ece"], "source_file": src})


def result_rows(runs: list) -> list:
    out = []
    for split, ap in BASELINE_AP.items():
        for level, v in zip(("easy", "moderate", "hard"), ap):
            out.append({"run_id": "baseline", "split": split, "condition": "clean", "evaluation": "real_split",
                        "metric": f"car_3d_ap_{level}", "value": v,
                        "source_file": f"{REPO.name}/baseline/README.md"})
        ece = BASE / "run_logs" / "2026-11-14_baseline_ece" / f"ece_baseline_{split}.json"
        _results(out, "baseline", split, "clean", "real_split", None, ece)
    for r in runs:
        if r["run_id"] == "baseline":
            continue
        logs = OUTPUT / "model1" / r["config"] / "model1_logs"
        for split in TEST_SPLITS:
            _results(out, r["run_id"], split, "clean", "real_split", logs / f"eval_{split}.log", logs / f"ece_{split}.json")
    grids = [("two_failure", s, OUTPUT / "two_failure" / s) for s in ("val", "test_clear")]
    grids.append(("reliability_tracking", "val", OUTPUT / "reliability_tracking"))
    known = {r["run_id"] for r in runs}
    for evaluation, split, folder in grids:
        for ece in sorted(folder.glob("ece_*.json")):
            m = re.fullmatch(r"ece_((?:M5p|M4bp)_s\d+)_(.+)", ece.stem)
            if not m or m.group(1) not in known:
                raise ValueError(f"cannot match {ece} to a run")
            run, cond = m.groups()
            if evaluation == "reliability_tracking" and cond != "clean" and float(cond.rsplit("_", 1)[1]) == 0:
                continue                                                   # severity-0 identity checks of the harness
            _results(out, run, split, cond, evaluation, folder / f"{run}_{cond}.log", ece)
    return out


def build() -> None:
    import duckdb
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB))
    frames = frame_rows()
    runs = run_rows()
    results = result_rows(runs)
    n = {}
    n["dim_split"] = write_table(con, "dim_split", {"split": "VARCHAR", "expected_frames": "INTEGER", "role": "VARCHAR"}, [
        {"split": s, "expected_frames": c, "role": "train" if s == "train" else "validation" if s == "val" else "test"}
        for s, c in SPLIT_COUNTS.items()])
    n["dim_frame"] = write_table(con, "dim_frame", {
        "frame_id": "VARCHAR", "split": "VARCHAR", "stf_sequence": "VARCHAR", "stf_frame": "INTEGER",
        "lidar_points": "INTEGER", "has_lidar": "BOOLEAN", "has_image": "BOOLEAN", "has_label": "BOOLEAN",
        "has_calib": "BOOLEAN"}, frames)
    n["fact_label"] = write_table(con, "fact_label", {
        "frame_id": "VARCHAR", "object_index": "INTEGER", "class": "VARCHAR", "truncated": "DOUBLE", "occluded": "INTEGER",
        "alpha": "DOUBLE", "bbox_x1": "DOUBLE", "bbox_y1": "DOUBLE", "bbox_x2": "DOUBLE", "bbox_y2": "DOUBLE",
        "height_m": "DOUBLE", "width_m": "DOUBLE", "length_m": "DOUBLE", "x_m": "DOUBLE", "y_m": "DOUBLE", "z_m": "DOUBLE",
        "rotation_y": "DOUBLE"}, label_rows(frames))
    n["dim_run"] = write_table(con, "dim_run", {
        "run_id": "VARCHAR", "model": "VARCHAR", "seed": "INTEGER", "config": "VARCHAR", "uses_camera": "BOOLEAN",
        "gate_enabled": "BOOLEAN", "camera_augmentation": "BOOLEAN"}, runs)
    n["dim_condition"] = write_table(con, "dim_condition", {
        "condition": "VARCHAR", "lidar_channel": "VARCHAR", "camera_channel": "VARCHAR", "severity": "DOUBLE",
        "sensors_degraded": "INTEGER"}, [parse_condition(c) for c in sorted({r["condition"] for r in results})])
    n["fact_result"] = write_table(con, "fact_result", {
        "run_id": "VARCHAR", "split": "VARCHAR", "condition": "VARCHAR", "evaluation": "VARCHAR", "metric": "VARCHAR",
        "value": "DOUBLE", "source_file": "VARCHAR"}, results)
    catalog_file = OUT / "files.json"
    if catalog_file.exists():
        n["dim_file"] = write_table(con, "dim_file", {
            "blob_path": "VARCHAR", "source": "VARCHAR", "local_path": "VARCHAR", "size_bytes": "BIGINT",
            "sha256": "VARCHAR"}, json.loads(catalog_file.read_text()))
    else:
        print("no file catalog yet (run 'catalog' first): dim_file skipped")
    con.close()
    for k, v in n.items():
        print(f"  {k:<14} {v:>8,} rows")
    print(f"warehouse: {DB}")


# --------------------------------------------------------------------------------------------------------- catalog
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def catalog() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache_file = OUT / "hash_cache.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    todo = []
    for source, root, prefix, skip in SOURCES:
        if not root.is_dir():
            raise SystemExit(f"missing source folder: {root}")
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and not any(rel.startswith(s) for s in skip):
                todo.append((source, p, f"{prefix}/{rel}"))

    def one(item):
        source, p, blob = item
        st = p.stat()
        key = p.relative_to(BASE).as_posix()
        hit = cache.get(key)
        digest = hit[2] if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns else sha256(p)
        secret = False
        if st.st_size < 5_000_000 and p.suffix.lower() in {".txt", ".log", ".json", ".sh", ".ps1", ".py", ".yaml", ".md", ".env", ""}:
            secret = bool(SECRET_PATTERN.search(p.read_bytes()))
        return key, [st.st_size, st.st_mtime_ns, digest], {"blob_path": blob, "source": source, "local_path": key,
                                                           "size_bytes": st.st_size, "sha256": digest}, secret

    rows, secrets = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (key, entry, row, secret) in enumerate(pool.map(one, todo), 1):
            cache[key] = entry
            rows.append(row)
            if secret:
                secrets.append(key)
            if i % 10000 == 0:
                print(f"  hashed {i:,} / {len(todo):,}", flush=True)
    cache_file.write_text(json.dumps(cache))
    (OUT / "files.json").write_text(json.dumps(rows))
    for source, *_ in SOURCES:
        sel = [r for r in rows if r["source"] == source]
        print(f"  {source:<13} {len(sel):>7,} files {sum(r['size_bytes'] for r in sel) / 2**30:>8.2f} GiB")
    print(f"  total         {len(rows):>7,} files {sum(r['size_bytes'] for r in rows) / 2**30:>8.2f} GiB")
    (OUT / "secret_scan.json").write_text(json.dumps(secrets))
    print(f"secret scan: {len(secrets)} file(s) contain something that looks like a key or token")
    for s in secrets[:20]:
        print(f"  DO NOT UPLOAD until checked: {s}")


# --------------------------------------------------------------------------------------------------------- checks
GATE_SQL = """
WITH per_pair AS (
  SELECT r.seed, f.metric,
         avg(CASE WHEN r.model = 'M5p' THEN f.value END) - avg(CASE WHEN r.model = 'M4bp' THEN f.value END) AS gap
  FROM fact_result f JOIN dim_run r USING (run_id) JOIN dim_condition c USING (condition)
  WHERE f.evaluation = 'two_failure' AND f.split = 'test_clear' AND c.sensors_degraded = 2
        AND f.metric IN ('car_3d_ap_moderate', 'ece')
  GROUP BY r.seed, f.metric)
SELECT metric, count(*) AS pairs, avg(gap) AS mean_gap_gate_minus_nogate FROM per_pair GROUP BY metric ORDER BY metric
"""


def check() -> int:
    import duckdb
    con = duckdb.connect(str(DB), read_only=True)
    one = lambda q: con.execute(q).fetchone()[0]
    failures = []

    def expect(label, got, want):
        ok = got == want
        print(f"  [{'ok' if ok else 'FAIL'}] {label}: {got}" + ("" if ok else f" (expected {want})"))
        if not ok:
            failures.append(label)

    expect("frames", one("SELECT count(*) FROM dim_frame"), FRAMES)
    expect("frame ids unique", one("SELECT count(DISTINCT frame_id) FROM dim_frame"), FRAMES)
    expect("frames per split", dict(con.execute("SELECT split, count(*) FROM dim_frame GROUP BY split").fetchall()), SPLIT_COUNTS)
    expect("frames missing a file",
           one("SELECT count(*) FROM dim_frame WHERE NOT (has_lidar AND has_image AND has_label AND has_calib)"), 0)
    expect("labels without a frame", one("SELECT count(*) FROM fact_label ANTI JOIN dim_frame USING (frame_id)"), 0)
    expect("results without a run", one("SELECT count(*) FROM fact_result ANTI JOIN dim_run USING (run_id)"), 0)
    expect("duplicate results", one("SELECT count(*) FROM (SELECT 1 FROM fact_result GROUP BY run_id, split, condition, "
                                    "evaluation, metric HAVING count(*) > 1)"), 0)
    for run, split, want in [("M5_s666", "test_clear", 77.70), ("M5_s666", "test_dense_fog", 67.85),
                             ("M4_s666", "test_dense_fog", 44.09), ("baseline", "test_clear", 76.59)]:
        got = one(f"SELECT round(value, 2) FROM fact_result WHERE run_id='{run}' AND split='{split}' "
                  "AND evaluation='real_split' AND metric='car_3d_ap_moderate'")
        expect(f"AP {run} {split}", got, want)
    gate = {m: (n, g) for m, n, g in con.execute(GATE_SQL).fetchall()}
    expect("gate AP gap, 7 pairs (RUN_LOG +0.59)", (gate["car_3d_ap_moderate"][0], round(gate["car_3d_ap_moderate"][1], 2)), (7, 0.59))
    expect("gate ECE gap as gate minus no gate (RUN_LOG: 0.0043 in the gate's favour)",
           (gate["ece"][0], round(gate["ece"][1], 4)), (7, -0.0043))
    tables = {t for (t,) in con.execute("SHOW TABLES").fetchall()}
    if "dim_file" in tables:
        expect("raw camera archive parts", one("SELECT count(*) FROM dim_file WHERE blob_path LIKE 'raw/stf/cam_stereo_left/%'"), 26)
        expect("camera PNGs", one("SELECT count(*) FROM dim_file WHERE source='camera_png' AND blob_path LIKE '%.png'"), FRAMES)
        expect("lidar scans", one("SELECT count(*) FROM dim_file WHERE blob_path LIKE 'processed/kitti_format/training/velodyne/%'"), FRAMES)
        expect("baseline placeholder images",
               one("SELECT count(*) FROM dim_file WHERE blob_path LIKE 'processed/kitti_format/training/image_2/%'"), FRAMES)
        expect("environment, code and baseline checkpoint stored",
               one("SELECT count(DISTINCT source) FROM dim_file WHERE source IN ('environment', 'code', 'baseline_checkpoint')"), 3)
        expect("duplicate blob paths", one("SELECT count(*) - count(DISTINCT blob_path) FROM dim_file"), 0)
    print("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED")
    return 1 if failures else 0


# --------------------------------------------------------------------------------------------------------- query
def read_env(path: Path) -> dict:
    vals = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r"\s*([A-Za-z_]\w*)\s*=(.*)$", line)
        if m:
            v = m.group(2).strip()
            vals[m.group(1)] = v[1:-1] if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'" else v
    return vals


def azure_connection():
    """An in-memory DuckDB whose tables are views over the Parquet files in the Azure container (SAS from .env)."""
    import duckdb
    env = read_env(BASE / ".env")
    account, container, sas = (env[k] for k in ("AZURE_STORAGE_ACCOUNT", "AZURE_STORAGE_CONTAINER", "AZURE_STORAGE_SAS"))
    con = duckdb.connect()
    con.execute("INSTALL azure; LOAD azure;")
    conn = f"BlobEndpoint=https://{account}.blob.core.windows.net/;SharedAccessSignature={sas.lstrip('?')}"
    con.execute(f"CREATE SECRET stf (TYPE azure, CONNECTION_STRING '{conn}')")
    for name in ("dim_split", "dim_frame", "fact_label", "dim_run", "dim_condition", "fact_result", "dim_file"):
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('azure://{container}/tables/{name}/*.parquet')")
    return con


def local_connection():
    """The built warehouse if there is one, otherwise views over downloaded Parquet tables (a teammate's checkout)."""
    import duckdb
    if DB.exists():
        return duckdb.connect(str(DB), read_only=True)
    found = sorted(p for p in TABLES.glob("*/*.parquet"))
    if not found:
        raise SystemExit("no tables on this machine: run 'python pipeline/download.py' (fetches them), or use --azure")
    con = duckdb.connect()
    for p in found:
        con.execute(f"CREATE VIEW {p.parent.name} AS SELECT * FROM read_parquet('{p.as_posix()}')")
    return con


def query(sql: str, azure: bool) -> None:
    con = azure_connection() if azure else local_connection()
    con.sql(sql).show(max_rows=200, max_width=200)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("catalog", "build", "check"):
        sub.add_parser(name)
    q = sub.add_parser("query")
    q.add_argument("sql")
    q.add_argument("--azure", action="store_true")
    args = ap.parse_args()
    if args.cmd == "catalog":
        catalog()
    elif args.cmd == "build":
        build()
    elif args.cmd == "check":
        return check()
    else:
        query(args.sql, args.azure)
    return 0


if __name__ == "__main__":
    sys.exit(main())
