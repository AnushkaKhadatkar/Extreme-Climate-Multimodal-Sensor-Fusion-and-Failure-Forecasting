"""The pipeline's parsers, table writing, upload planning and verification. No network, no real data."""

import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import download     # noqa: E402
import run          # noqa: E402
import upload       # noqa: E402
import warehouse    # noqa: E402


def test_label_row():
    row = warehouse.parse_label_line("Car 0.69 0 -1 0.00 507.57 189.24 757.85 1.41 1.90 4.32 -6.49 1.41 14.48 1.544")
    assert row["class"] == "Car" and row["truncated"] == 0.69 and row["occluded"] == 0
    assert (row["height_m"], row["width_m"], row["length_m"], row["z_m"]) == (1.41, 1.90, 4.32, 14.48)
    with pytest.raises(ValueError):
        warehouse.parse_label_line("Car 0 0")


def test_car_ap_takes_the_3d_row_of_the_last_car_block():
    block = "Car AP_R40@0.70, 0.50, 0.50:\nbbox AP:1, 2, 3\nbev  AP:4, 5, 6\n3d   AP:{}, {}, {}\n"
    text = block.format(1.0, 2.0, 3.0) + "other\n" + block.format(81.39, 77.70, 72.72)
    assert warehouse.parse_car_ap(text) == (81.39, 77.70, 72.72)
    assert warehouse.parse_car_ap("no table") is None


@pytest.mark.parametrize("name,want", [
    ("clean", (None, None, 0.0, 0)),
    ("cam_dark_0.25", (None, "cam_dark", 0.25, 1)),
    ("lidar_sparse_1.0", ("lidar_sparse", None, 1.0, 1)),
    ("lidar_fog+cam_blur_0.5", ("lidar_fog", "cam_blur", 0.5, 2))])
def test_condition_names(name, want):
    c = warehouse.parse_condition(name)
    assert (c["lidar_channel"], c["camera_channel"], c["severity"], c["sensors_degraded"]) == want


def test_tables_keep_leading_zeros_and_types(tmp_path, monkeypatch):
    duckdb = pytest.importorskip("duckdb")
    monkeypatch.setattr(warehouse, "OUT", tmp_path)
    monkeypatch.setattr(warehouse, "TABLES", tmp_path / "tables")
    con = duckdb.connect()
    n = warehouse.write_table(con, "t", {"frame_id": "VARCHAR", "n": "INTEGER", "flag": "BOOLEAN", "x": "VARCHAR"},
                              [{"frame_id": "000001", "n": 5, "flag": True, "x": None}])
    assert n == 1 and (tmp_path / "tables" / "t" / "t.parquet").exists()
    assert con.execute("SELECT * FROM t").fetchall() == [("000001", 5, True, None)]


def test_env_reading_strips_matching_quotes_only(tmp_path):
    p = tmp_path / ".env"
    p.write_text('A="x$y"\nB=\'q\'\n# C=1\nD=ab"\n', encoding="utf-8")
    assert warehouse.read_env(p) == {"A": "x$y", "B": "q", "D": 'ab"'}


@pytest.mark.parametrize("text,hit", [
    (b"token ghp_" + b"a" * 36, True), (b"https://x/y?sv=1&sig=" + b"A1%2F" * 8, True),
    (b"ghp_short", False), (b"the signal sig= was weak", False)])
def test_secret_pattern(text, hit):
    assert bool(warehouse.SECRET_PATTERN.search(text)) is hit


def test_azcopy_command_never_deletes_and_excludes_placeholders():
    cmd = upload.azcopy_command(Path("k"), "processed/kitti_format", ("training/image_2/",), "https://a/c", "SIG", False)
    assert cmd[1] == "sync" and "--delete-destination=false" in cmd and "--put-md5" in cmd
    assert "--exclude-path=training/image_2" in cmd and "--dry-run" not in cmd
    assert "https://a/c/processed/kitti_format?SIG" in cmd
    assert "--dry-run" in upload.azcopy_command(Path("k"), "p", (), "https://a/c", "SIG", True)


def test_token_is_redacted():
    assert upload.redact("PUT https://a/c?SIG123 failed", "SIG123") == "PUT https://a/c?<token> failed"


def test_missing_settings_fail():
    with pytest.raises(SystemExit):
        upload.settings({"AZURE_STORAGE_ACCOUNT": "a"})
    assert upload.settings({"AZURE_STORAGE_ACCOUNT": "a", "AZURE_STORAGE_CONTAINER": "c",
                            "AZURE_STORAGE_SAS": "?sv=1"}) == ("https://a.blob.core.windows.net/c", "sv=1")


def test_upload_refuses_when_the_secret_scan_found_something(tmp_path, monkeypatch):
    monkeypatch.setattr(upload, "OUT", tmp_path)
    with pytest.raises(SystemExit, match="no secret scan"):
        upload.check_safe_to_upload()
    (tmp_path / "secret_scan.json").write_text(json.dumps(["run_logs/x.log"]))
    with pytest.raises(SystemExit, match="refusing to upload"):
        upload.check_safe_to_upload()
    (tmp_path / "secret_scan.json").write_text("[]")
    upload.check_safe_to_upload()


def listing(blobs, marker=""):
    items = "".join(f"<Blob><Name>{n}</Name><Properties><Content-Length>{s}</Content-Length></Properties></Blob>"
                    for n, s in blobs)
    return f"<EnumerationResults><Blobs>{items}</Blobs><NextMarker>{marker}</NextMarker></EnumerationResults>".encode()


def test_listing_follows_pages():
    pages = iter([listing([("a", 1)], "next"), listing([("b", 2)])])
    opener = lambda url, timeout: io.BytesIO(next(pages))
    assert upload.list_remote("https://a/c", "s", opener) == {"a": 1, "b": 2}


def test_compare_finds_missing_and_wrong_sizes_and_ignores_extras():
    expected = {"a": (1, None, None), "b": (2, None, None), "c": (3, None, None)}
    res = upload.compare(expected, {"a": 1, "b": 99, "folder": 0})
    assert res == {"expected": 3, "ok": 1, "missing": ["c"], "wrong_size": ["b"]}


def test_download_presets_and_unknown_groups():
    assert download.selected_sources(["train"]) == ["kitti_format", "camera_png", "baseline_checkpoint", "environment"]
    assert set(download.selected_sources(["all"])) == {n for n, *_ in warehouse.SOURCES}   # nothing stored is unreachable
    assert set(upload.ORDER) == {n for n, *_ in warehouse.SOURCES} | {"tables"}
    with pytest.raises(SystemExit):
        download.selected_sources(["everything"])


def test_download_restores_the_same_layout_elsewhere(tmp_path):
    here = download.local_root("camera_png", None)
    there = download.local_root("camera_png", tmp_path)
    assert there == tmp_path / here.relative_to(warehouse.BASE)


def test_download_command_with_token_and_with_sign_in(tmp_path):
    cmd = download.azcopy_download("azcopy", "https://a/c", "SIG", "environment", tmp_path)
    assert cmd[1:4] == ["sync", "https://a/c/environment?SIG", str(tmp_path)] and "--delete-destination=false" in cmd
    assert download.azcopy_download("azcopy", "https://a/c", "", "code", tmp_path)[2] == "https://a/c/code"


def test_download_verification_catches_every_kind_of_damage(tmp_path, monkeypatch):
    root = tmp_path / "code"
    root.mkdir()
    monkeypatch.setattr(download, "local_root", lambda name, dest: root)
    import hashlib
    good = hashlib.sha256(b"abc").hexdigest()
    for name, content in [("ok", b"abc"), ("short", b"a"), ("changed", b"xyz")]:
        (root / name).write_bytes(content)
    rows = [("code", f"code/{n}", 3, good) for n in ("ok", "short", "changed", "gone")] + [("raw_camera", "raw/x", 1, good)]
    res = download.verify(["code"], rows, None)
    assert res == {"ok": ["code/ok"], "missing": ["code/gone"], "wrong_size": ["code/short"], "wrong_content": ["code/changed"]}
    assert download.verify(["code"], rows, None, full=False)["wrong_content"] == []


def small_catalog():
    frames = {"000001": "val", "000002": "train"}
    rows = [(src, pat.format(i), 10, "x") for i in frames for src, pat in download.FRAME_FILES.values()]
    rows += [("kitti_format", download.SPLIT_FILES + "val.txt", 1, "x"),
             ("run_logs", "results/run_logs/2026-11-14_M5/a.log", 1, "x"), ("run_logs", "results/run_logs/other/b.log", 1, "x")]
    return rows, frames


def test_select_by_split_type_and_frame():
    rows, frames = small_catalog()
    got = [r[1] for r in download.select(rows, frames, splits=["val"], types=["lidar", "image"])]
    assert got == ["processed/kitti_format/ImageSets/val.txt", "processed/kitti_format/training/velodyne/000001.bin",
                   "processed/model1/image_2/000001.png"]
    assert len(download.select(rows, frames, frame_ids=["000002"])) == 5                       # four files + split list
    assert len(download.select(rows, frames, types=["label"])) == 3                            # every frame's label
    assert [r[1] for r in download.select(rows, frames, match=["results/run_logs/2026-11-14_*"])] == \
        ["results/run_logs/2026-11-14_M5/a.log"]


@pytest.mark.parametrize("kw", [dict(splits=["test"]), dict(types=["radar"]), dict(frame_ids=["1"]), dict(match=["nope/*"])])
def test_select_refuses_typos(kw):
    rows, frames = small_catalog()
    with pytest.raises(SystemExit):
        download.select(rows, frames, **kw)


def test_frame_ids_from_a_file(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text("000001\n000002\n")
    assert download.read_ids([f"@{p}", "000003"]) == ["000001", "000002", "000003"]


def test_picked_files_are_moved_to_their_place(tmp_path):
    rows = [("baseline_checkpoint", "checkpoints/baseline/c.pth", 3, "x"),
            ("kitti_format", "processed/kitti_format/training/label_2/000001.txt", 3, "x")]
    staging, dest = tmp_path / "staging", tmp_path / "dest"
    for got in ("baseline_checkpoint/baseline/c.pth", "kitti_format/kitti_format/training/label_2/000001.txt"):
        (staging / got).parent.mkdir(parents=True, exist_ok=True)
        (staging / got).write_bytes(b"abc")                       # the layout azcopy produces with --list-of-files
    download.place(rows, staging, dest)
    assert (download.local_root("baseline_checkpoint", dest) / "c.pth").read_bytes() == b"abc"
    assert (download.local_root("kitti_format", dest) / "training" / "label_2" / "000001.txt").exists()


def test_queries_work_from_downloaded_tables_without_a_built_warehouse(tmp_path, monkeypatch):
    duckdb = pytest.importorskip("duckdb")
    (tmp_path / "tables" / "dim_split").mkdir(parents=True)
    duckdb.connect().execute(f"COPY (SELECT 'val' AS split) TO '{(tmp_path / 'tables' / 'dim_split' / 'dim_split.parquet').as_posix()}' (FORMAT parquet)")
    monkeypatch.setattr(warehouse, "DB", tmp_path / "none.duckdb")
    monkeypatch.setattr(warehouse, "TABLES", tmp_path / "tables")
    assert warehouse.local_connection().execute("SELECT * FROM dim_split").fetchall() == [("val",)]


def test_pipeline_only_uploads_when_asked():
    names = [n for n, _ in run.stages(upload=False)]
    assert names == ["sources", "catalog", "build", "check", "upload_plan"]
    assert not any("--execute" in (cmd or []) for _, cmd in run.stages(upload=False))
    assert [n for n, _ in run.stages(upload=True)][-2:] == ["upload_and_verify", "query_azure"]
