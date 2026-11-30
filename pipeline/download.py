#!/usr/bin/env python3
"""For teammates: get the data, environment and checkpoints from Azure into the folders the code expects, and verify them.

    python pipeline/download.py                      # list what is available and how big; downloads only the small tables
    python pipeline/download.py --get train          # everything needed to train: data, environment, baseline checkpoint
    python pipeline/download.py --get train --load-docker
    python pipeline/download.py --get processed results          # pick groups
    python pipeline/download.py --get all                        # everything, including the raw camera archive
    python pipeline/download.py --get train --verify-only        # re-check files already on disk
    python pipeline/download.py --get processed --dest D:\\restore   # restore somewhere else (same folder layout)

Only specific data (add --plan to see the number of files and the size without downloading them):

    python pipeline/download.py --splits val --types lidar label calib      # frames of one split, chosen file types
    python pipeline/download.py --frames 000001 000042                      # these frames (all four file types)
    python pipeline/download.py --frames @my_ids.txt --types image          # ids from a text file
    python pipeline/download.py --match "results/run_logs/2026-11-14_M5_*"  # any stored paths, by pattern

Files go where this checkout expects them (baseline/data/kitti_format, data/model1/image_2, ../run_logs, ...), and every
downloaded file is checked against the SHA-256 in the catalog. An interrupted download resumes with the same command.

Access, in ../.env: AZURE_STORAGE_ACCOUNT and AZURE_STORAGE_CONTAINER, plus either AZURE_STORAGE_SAS (a read token) or
no token at all, in which case azcopy asks you to sign in (your account needs the role "Storage Blob Data Reader").

Cost: Azure bills the storage owner for downloads beyond the monthly free allowance (100 GB). Download once.
"""

import argparse
import fnmatch
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from upload import redact, sources
from warehouse import BASE, OUT, read_env, sha256

GROUPS = {
    "processed": ["kitti_format", "camera_png"],
    "checkpoint": ["baseline_checkpoint"],
    "environment": ["environment"],
    "results": ["run_logs"],
    "code": ["code"],
    "raw": ["raw_camera"],
}
PRESETS = {"train": ["processed", "checkpoint", "environment"], "all": list(GROUPS)}


def selected_sources(get: list) -> list:
    groups = []
    for g in get:
        groups += PRESETS.get(g, [g])
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        raise SystemExit(f"unknown group(s) {unknown}; choose from {sorted(GROUPS)} or {sorted(PRESETS)}")
    return list(dict.fromkeys(s for g in groups for s in GROUPS[g]))


def local_root(name: str, dest: Path | None) -> Path:
    """Where a source lives in this checkout, or the same relative layout under --dest."""
    root = sources()[name][0]
    return root if dest is None else dest / root.relative_to(BASE)


def find_azcopy() -> str:
    for c in (shutil.which("azcopy"), BASE / ".tools" / "azcopy" / "azcopy.exe", BASE / ".tools" / "azcopy" / "azcopy"):
        if c and Path(c).exists():
            return str(c)
    raise SystemExit("azcopy not found: run pipeline/get_data.ps1, or put azcopy on your PATH")


def azcopy_download(azcopy: str, url: str, sas: str, prefix: str, target: Path) -> list:
    source = f"{url}/{prefix}" + (f"?{sas}" if sas else "")
    return [azcopy, "sync", source, str(target), "--recursive=true", "--delete-destination=false"]


def fetch(names: list, url: str, sas: str, dest: Path | None) -> None:
    azcopy = find_azcopy()
    env = {**os.environ, "AZCOPY_LOG_LOCATION": str(OUT / "azcopy_logs"), "AZCOPY_JOB_PLAN_LOCATION": str(OUT / "azcopy_plans")}
    if not sas:
        env.setdefault("AZCOPY_AUTO_LOGIN_TYPE", "DEVICE")          # azcopy prints a sign-in code
    for name in names:
        target = local_root(name, dest)
        target.mkdir(parents=True, exist_ok=True)
        print(f"=== {name} -> {target}", flush=True)
        proc = subprocess.Popen(azcopy_download(azcopy, url, sas, sources()[name][1], target), env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace")
        for line in proc.stdout:
            print("  " + redact(line.rstrip(), sas), flush=True)
        if proc.wait() != 0:
            raise SystemExit(f"download of {name} failed; run the same command again to resume")


def catalog_rows(dest: Path | None) -> list:
    import duckdb
    parquet = local_root("tables", dest) / "dim_file" / "dim_file.parquet"
    if not parquet.exists():
        raise SystemExit(f"no file catalog at {parquet}")
    return duckdb.connect().execute(
        f"SELECT source, blob_path, size_bytes, sha256 FROM read_parquet('{parquet.as_posix()}')").fetchall()


def verify(names: list, rows: list, dest: Path | None, full: bool = True) -> dict:
    """Compare files on disk with the catalog: present, right size and (full) right SHA-256."""
    todo = [r for r in rows if r[0] in names]

    def one(row):
        source, blob, size, digest = row
        path = local_root(source, dest) / blob[len(sources()[source][1]) + 1:]
        if not path.is_file():
            return "missing", blob
        if path.stat().st_size != size:
            return "wrong_size", blob
        if full and sha256(path) != digest:
            return "wrong_content", blob
        return "ok", blob

    out = {"ok": [], "missing": [], "wrong_size": [], "wrong_content": []}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for status, blob in pool.map(one, todo):
            out[status].append(blob)
    return out


# --------------------------------------------------------------------------------------------- specific data
FRAME_FILES = {
    "lidar": ("kitti_format", "processed/kitti_format/training/velodyne/{}.bin"),
    "label": ("kitti_format", "processed/kitti_format/training/label_2/{}.txt"),
    "calib": ("kitti_format", "processed/kitti_format/training/calib/{}.txt"),
    "image": ("camera_png", "processed/model1/image_2/{}.png"),
}
SPLIT_FILES = "processed/kitti_format/ImageSets/"          # tiny; always included with a frame selection


def select(rows: list, frames: dict, splits=None, types=None, frame_ids=None, match=None) -> list:
    """The catalog rows (source, blob, size, sha256) chosen by split / file type / frame id, plus any path patterns.
    frames: {frame_id: split}. Unknown names raise, so a typo never turns into a silently smaller download."""
    chosen = {}
    by_blob = {r[1]: r for r in rows}
    if splits or types or frame_ids:
        known_splits = set(frames.values())
        bad = [s for s in splits or [] if s not in known_splits]
        if bad:
            raise SystemExit(f"unknown split(s) {bad}; choose from {sorted(known_splits)}")
        bad = [t for t in types or [] if t not in FRAME_FILES]
        if bad:
            raise SystemExit(f"unknown type(s) {bad}; choose from {sorted(FRAME_FILES)}")
        bad = [i for i in frame_ids or [] if i not in frames]
        if bad:
            raise SystemExit(f"unknown frame id(s) {bad[:5]}; ids are six digits, e.g. 000042")
        ids = {i for i, s in frames.items() if s in (splits or [])} | set(frame_ids or [])
        if not splits and not frame_ids:
            ids = set(frames)
        for i in ids:
            for t in types or FRAME_FILES:
                blob = FRAME_FILES[t][1].format(i)
                if blob not in by_blob:
                    raise SystemExit(f"the catalog has no {t} file for frame {i}")
                chosen[blob] = by_blob[blob]
        chosen.update({b: r for b, r in by_blob.items() if b.startswith(SPLIT_FILES)})
    for pattern in match or []:
        hits = {b: r for b, r in by_blob.items() if fnmatch.fnmatchcase(b, pattern)}
        if not hits:
            raise SystemExit(f"nothing stored matches {pattern!r} (paths look like processed/..., results/..., raw/...)")
        chosen.update(hits)
    return [chosen[b] for b in sorted(chosen)]


def place(rows: list, staging: Path, dest: Path | None) -> None:
    """Move files azcopy put under staging/<last folder of the source prefix>/ to their place in the checkout."""
    for source, blob, *_ in rows:
        prefix = sources()[source][1]
        rel = blob[len(prefix) + 1:]
        got = staging / source / prefix.rsplit("/", 1)[-1] / rel
        if got.is_file():                                            # absent ones are reported by verify()
            target = local_root(source, dest) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(got), str(target))


def fetch_selected(rows: list, url: str, sas: str, dest: Path | None) -> None:
    azcopy = find_azcopy()
    env = {**os.environ, "AZCOPY_LOG_LOCATION": str(OUT / "azcopy_logs"), "AZCOPY_JOB_PLAN_LOCATION": str(OUT / "azcopy_plans")}
    if not sas:
        env.setdefault("AZCOPY_AUTO_LOGIN_TYPE", "DEVICE")
    staging = (dest or OUT) / "fetch_staging"
    for source in sorted({r[0] for r in rows}):
        prefix = sources()[source][1]
        (staging / source).mkdir(parents=True, exist_ok=True)
        listing = staging / f"{source}.list.txt"
        listing.write_text("".join(f"{r[1][len(prefix) + 1:]}\n" for r in rows if r[0] == source),
                           encoding="utf-8", newline="\n")
        print(f"=== {source}", flush=True)
        cmd = [azcopy, "copy", f"{url}/{prefix}" + (f"?{sas}" if sas else ""), str(staging / source),
               f"--list-of-files={listing}", "--recursive=true"]
        proc = subprocess.Popen(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace")
        for line in proc.stdout:
            print("  " + redact(line.rstrip(), sas), flush=True)
        code = proc.wait()
        place([r for r in rows if r[0] == source], staging, dest)
        if code != 0:
            raise SystemExit(f"download of {source} failed; run the same command again")
    shutil.rmtree(staging, ignore_errors=True)


def frame_splits(dest: Path | None) -> dict:
    import duckdb
    parquet = local_root("tables", dest) / "dim_frame" / "dim_frame.parquet"
    return dict(duckdb.connect().execute(f"SELECT frame_id, split FROM read_parquet('{parquet.as_posix()}')").fetchall())


def read_ids(values: list) -> list:
    """Frame ids given directly, or '@file' with one id per line."""
    out = []
    for v in values or []:
        out += Path(v[1:]).read_text().split() if v.startswith("@") else [v]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--get", nargs="+", default=[], help="groups or presets: " + ", ".join(sorted(GROUPS) + sorted(PRESETS)))
    ap.add_argument("--dest", type=Path, default=None, help="restore under this folder instead of this checkout")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--quick", action="store_true", help="check names and sizes only, not SHA-256")
    ap.add_argument("--load-docker", action="store_true", help="docker load the downloaded images")
    ap.add_argument("--splits", nargs="+", help="only frames of these splits")
    ap.add_argument("--types", nargs="+", help="only these per-frame files: " + ", ".join(sorted(FRAME_FILES)))
    ap.add_argument("--frames", nargs="+", help="only these frame ids, or @file with one id per line")
    ap.add_argument("--match", nargs="+", help="stored paths matching a pattern, e.g. results/run_logs/2026-11-14_M5_*")
    ap.add_argument("--plan", action="store_true", help="show what a selection holds; download only the catalog")
    args = ap.parse_args()
    dest = args.dest.resolve() if args.dest else None
    specific = bool(args.splits or args.types or args.frames or args.match)
    if specific and args.get:
        raise SystemExit("use either --get (whole groups) or --splits/--types/--frames/--match (specific data)")

    env = {**read_env(BASE / ".env")} if (BASE / ".env").exists() else {}
    env = {**env, **{k: v for k, v in os.environ.items() if k.startswith("AZURE_STORAGE_")}}
    account, container = env.get("AZURE_STORAGE_ACCOUNT"), env.get("AZURE_STORAGE_CONTAINER")
    if not args.verify_only:
        if not account or not container:
            raise SystemExit(f"set AZURE_STORAGE_ACCOUNT and AZURE_STORAGE_CONTAINER in {BASE / '.env'}")
        url, sas = f"https://{account}.blob.core.windows.net/{container}", env.get("AZURE_STORAGE_SAS", "").lstrip("?")
        fetch(["tables"], url, sas, dest)                                    # small; holds the catalog
    rows = catalog_rows(dest)
    if specific:
        chosen = select(rows, frame_splits(dest), args.splits, args.types, read_ids(args.frames), args.match)
        print(f"selected: {len(chosen):,} files, {sum(r[2] for r in chosen) / 2**30:.3f} GiB", flush=True)
        if args.plan:
            for r in chosen[:8]:
                print(f"  {r[1]}")
            print("  ..." if len(chosen) > 8 else "", "plan only: nothing downloaded", sep="\n")
            return 0
        members = sorted({r[0] for r in chosen})
        if not args.verify_only:
            fetch_selected(chosen, url, sas, dest)
        res = verify(members, chosen, dest, full=not args.quick)
        bad = sum(len(res[k]) for k in ("missing", "wrong_size", "wrong_content"))
        print(f"verify: {len(res['ok']):,} files ok, {bad} with a problem")
        for key in ("missing", "wrong_size", "wrong_content"):
            for blob in res[key][:5]:
                print(f"  {key}: {blob}")
        for source in members:
            print(f"  {source} -> {local_root(source, dest)}")
        return 1 if bad else 0
    names = selected_sources(args.get)
    print("available:")
    for group, members in GROUPS.items():
        sel = [r for r in rows if r[0] in members]
        mark = "*" if set(members) <= set(names) else " "
        print(f" {mark} {group:<12} {len(sel):>7,} files {sum(r[2] for r in sel) / 2**30:>8.2f} GiB")
    if not names:
        print("nothing else downloaded. Add --get train (or other groups above).")
        return 0
    print(f"selected: {sum(r[2] for r in rows if r[0] in names) / 2**30:.2f} GiB", flush=True)
    if not args.verify_only:
        fetch(names, url, sas, dest)
    res = verify(names, rows, dest, full=not args.quick)
    bad = sum(len(res[k]) for k in ("missing", "wrong_size", "wrong_content"))
    print(f"verify ({'names and sizes' if args.quick else 'SHA-256'}): {len(res['ok']):,} files ok, "
          f"{len(res['missing'])} missing, {len(res['wrong_size'])} wrong size, {len(res['wrong_content'])} wrong content")
    for key in ("missing", "wrong_size", "wrong_content"):
        for blob in res[key][:5]:
            print(f"  {key}: {blob}")
    if bad:
        return 1
    if "environment" in names:
        images = sorted(local_root("environment", dest).glob("*.tar.gz"))
        for image in images:
            if args.load_docker:
                print(f"docker load -i {image}", flush=True)
                if subprocess.call(["docker", "load", "-i", str(image)]) != 0:
                    return 1
            else:
                print(f"next: docker load -i \"{image}\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
