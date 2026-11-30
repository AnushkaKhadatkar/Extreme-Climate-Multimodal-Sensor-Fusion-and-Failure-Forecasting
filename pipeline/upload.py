#!/usr/bin/env python3
"""Upload the cataloged files and warehouse tables to the Azure container with azcopy, then verify what arrived.

    python pipeline/upload.py                       # PLAN ONLY: what would be uploaded; sends nothing
    python pipeline/upload.py --execute             # upload (resumable: run the same command again after an interruption)
    python pipeline/upload.py --execute --only tables camera_png kitti_format
    python pipeline/upload.py --verify              # compare what is in Azure with the catalog (names and sizes)
    python pipeline/upload.py --verify --sample 20  # ... and re-download 20 random small files to compare SHA-256

Nothing is ever deleted in Azure (the token has no Delete permission and azcopy is told not to). The SAS token is read
from ../.env, never printed and never written into the repository.
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from warehouse import BASE, OUT, SOURCES, TABLES, read_env, sha256

AZCOPY = BASE / ".tools" / "azcopy" / "azcopy.exe"
# Small and essential first, the raw archive last: queries work against Azure long before the big files finish.
ORDER = ["tables", "code", "baseline_checkpoint", "kitti_format", "camera_png", "run_logs", "environment", "raw_camera"]


def settings(env: dict) -> tuple:
    missing = [k for k in ("AZURE_STORAGE_ACCOUNT", "AZURE_STORAGE_CONTAINER", "AZURE_STORAGE_SAS") if not env.get(k)]
    if missing:
        raise SystemExit(f"missing in .env: {', '.join(missing)}")
    url = f"https://{env['AZURE_STORAGE_ACCOUNT']}.blob.core.windows.net/{env['AZURE_STORAGE_CONTAINER']}"
    return url, env["AZURE_STORAGE_SAS"].lstrip("?")


def redact(text: str, sas: str) -> str:
    return text.replace(sas, "<token>") if sas else text


def sources() -> dict:
    """name -> (local folder, folder in the container, excluded path prefixes)"""
    out = {name: (root, prefix, skip) for name, root, prefix, skip in SOURCES}
    out["tables"] = (TABLES, "tables", ())
    return out


def azcopy_command(root: Path, prefix: str, skip: tuple, url: str, sas: str, dry_run: bool) -> list:
    cmd = [str(AZCOPY), "sync", str(root), f"{url}/{prefix}?{sas}", "--recursive=true", "--put-md5",
           "--delete-destination=false"]
    if skip:
        cmd.append("--exclude-path=" + ";".join(s.rstrip("/") for s in skip))
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def expected_files(names: list) -> dict:
    """blob path -> (size, sha256 or None, local path) for the selected sources, from the catalog and the table files."""
    catalog_file = OUT / "files.json"
    if not catalog_file.exists():
        raise SystemExit("no file catalog: run 'python pipeline/warehouse.py catalog' first")
    expected = {r["blob_path"]: (r["size_bytes"], r["sha256"], BASE / r["local_path"])
                for r in json.loads(catalog_file.read_text()) if r["source"] in names}
    if "tables" in names:
        for p in sorted(TABLES.rglob("*.parquet")):
            expected[f"tables/{p.relative_to(TABLES).as_posix()}"] = (p.stat().st_size, None, p)
    return expected


def check_safe_to_upload() -> None:
    scan = OUT / "secret_scan.json"
    if not scan.exists():
        raise SystemExit("no secret scan: run 'python pipeline/warehouse.py catalog' first")
    hits = json.loads(scan.read_text())
    if hits:
        raise SystemExit(f"refusing to upload: {len(hits)} file(s) look like they contain a key or token, e.g. {hits[:3]}")


def plan(names: list) -> dict:
    expected = expected_files(names)
    out = {}
    for name in names:
        prefix = sources()[name][1] + "/"
        sizes = [v[0] for k, v in expected.items() if k.startswith(prefix)]
        out[name] = (len(sizes), sum(sizes))
    return out


def upload(names: list, url: str, sas: str, dry_run: bool = False) -> int:
    if not AZCOPY.exists():
        raise SystemExit(f"azcopy not found at {AZCOPY}")
    if not dry_run:
        check_safe_to_upload()
    env = {**os.environ, "AZCOPY_LOG_LOCATION": str(OUT / "azcopy_logs"), "AZCOPY_JOB_PLAN_LOCATION": str(OUT / "azcopy_plans")}
    failed = []
    for name in names:
        root, prefix, skip = sources()[name]
        print(f"=== {name}: {root} -> {url}/{prefix}" + ("  (dry run)" if dry_run else ""), flush=True)
        t = time.time()
        proc = subprocess.Popen(azcopy_command(root, prefix, skip, url, sas, dry_run), env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace")
        lines = 0
        for line in proc.stdout:
            lines += 1
            if not dry_run or lines <= 5:
                print("  " + redact(line.rstrip(), sas), flush=True)
        code = proc.wait()
        print(f"=== {name}: azcopy exit {code} after {time.time() - t:.0f}s" + (f", {lines} output lines" if dry_run else ""))
        if code != 0:
            failed.append(name)
    if failed:
        print(f"FAILED: {', '.join(failed)}. Run the same command again to resume.")
    return 1 if failed else 0


def parse_listing(xml_bytes: bytes) -> tuple:
    """-> ({blob name: size}, next marker or '') from a List Blobs response."""
    root = ET.fromstring(xml_bytes)
    blobs = {b.findtext("Name"): int(b.findtext("Properties/Content-Length") or 0) for b in root.iter("Blob")}
    return blobs, root.findtext("NextMarker") or ""


def list_remote(url: str, sas: str, opener=urllib.request.urlopen) -> dict:
    blobs, marker = {}, ""
    while True:
        q = f"{url}?restype=container&comp=list&maxresults=5000&{sas}"
        if marker:
            q += "&marker=" + urllib.parse.quote(marker)
        with opener(q, timeout=120) as r:
            page, marker = parse_listing(r.read())
        blobs.update(page)
        if not marker:
            return blobs


def compare(expected: dict, remote: dict) -> dict:
    missing = sorted(k for k in expected if k not in remote)
    wrong = sorted(k for k, v in expected.items() if k in remote and remote[k] != v[0])
    return {"expected": len(expected), "ok": len(expected) - len(missing) - len(wrong), "missing": missing, "wrong_size": wrong}


def verify(names: list, url: str, sas: str, sample: int = 0, opener=urllib.request.urlopen) -> int:
    expected = expected_files(names)
    res = compare(expected, list_remote(url, sas, opener))
    print(f"verify: {res['ok']:,} of {res['expected']:,} files present with the right size; "
          f"{len(res['missing']):,} missing; {len(res['wrong_size']):,} with a different size")
    for key in ("missing", "wrong_size"):
        for name in res[key][:5]:
            print(f"  {key}: {name}")
    bad = bool(res["missing"] or res["wrong_size"])
    if sample and not bad:
        pool = [k for k, v in expected.items() if v[1] and v[0] < 20_000_000]
        picked = random.sample(pool, min(sample, len(pool)))
        mismatched = []
        for name in picked:
            with opener(f"{url}/{urllib.parse.quote(name)}?{sas}", timeout=300) as r:
                if hashlib.sha256(r.read()).hexdigest() != expected[name][1]:
                    mismatched.append(name)
        print(f"checksum sample: {len(picked) - len(mismatched)} of {len(picked)} re-downloaded files match their SHA-256")
        bad = bool(mismatched)
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true", help="actually upload (without this nothing is sent)")
    ap.add_argument("--dry-run", action="store_true", help="ask azcopy what it would send; sends nothing")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--sample", type=int, default=0, help="with --verify: re-download this many files and compare SHA-256")
    ap.add_argument("--only", nargs="+", choices=ORDER, default=ORDER)
    args = ap.parse_args()
    names = [n for n in ORDER if n in args.only]

    total_files = total_bytes = 0
    print("selected:")
    for name, (files, size) in plan(names).items():
        print(f"  {name:<13} {files:>7,} files {size / 2**30:>8.2f} GiB -> {sources()[name][1]}/")
        total_files, total_bytes = total_files + files, total_bytes + size
    print(f"  total         {total_files:>7,} files {total_bytes / 2**30:>8.2f} GiB")
    for mbit in (10, 50, 200):
        print(f"  at {mbit:>3} Mbit/s upload: about {total_bytes * 8 / (mbit * 1e6) / 3600:.1f} hours")
    if not (args.execute or args.dry_run or args.verify):
        print("plan only: nothing was sent. Add --execute to upload.")
        return 0
    url, sas = settings(read_env(BASE / ".env"))
    if args.dry_run:
        return upload(names, url, sas, dry_run=True)
    code = upload(names, url, sas) if args.execute else 0
    if args.verify or (args.execute and code == 0):
        code = verify(names, url, sas, args.sample or (10 if args.execute else 0)) or code
    return code


if __name__ == "__main__":
    sys.exit(main())
