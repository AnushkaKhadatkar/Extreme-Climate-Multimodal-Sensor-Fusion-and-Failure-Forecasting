#!/usr/bin/env python3
"""Run the whole pipeline in order, logging each stage.

    python pipeline/run.py                 # sources -> catalog -> build -> check -> upload plan   (sends nothing)
    python pipeline/run.py --upload        # ... -> upload -> verify -> query the tables in Azure

A stage that fails stops the run. Logs and a JSON summary go to data/warehouse/logs/.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from warehouse import BASE, OUT, REPO, SOURCES

HERE = Path(__file__).resolve().parent
# Raw files the lidar conversion needs (CLAUDE.md, "Rebuilding baseline/data/kitti_format"). Without them the pipeline
# starts from the converted data, and says so.
RAW_LIDAR = ["lidar_hdl64_strongest", "gt_labels/cam_left_labels_TMP.zip", "gt_labels/gated_labels_TMPv2.zip",
             "calib_cam_stereo_right.json", "calib_gated_bwv.json", "calib_tf_tree_full.json"]
AZURE_QUERY = "SELECT split, count(*) AS frames FROM dim_frame GROUP BY split ORDER BY split"


def check_sources() -> int:
    bad = [str(root) for _, root, _, _ in SOURCES if not root.is_dir()]
    for name, root, _, _ in SOURCES:
        print(f"  {'ok     ' if root.is_dir() else 'MISSING'} {name:<13} {root}")
    absent = [r for r in RAW_LIDAR if not (REPO / "data" / "stf" / r).exists()]
    if absent:
        print("  note: raw lidar inputs not on this machine, so conversion cannot be repeated here "
              f"(using the converted data): {', '.join(absent)}")
    else:
        print("  raw lidar inputs present: they can be converted with baseline/scripts/01, 02 and 05")
    return 1 if bad else 0


def stages(upload: bool) -> list:
    py = sys.executable
    steps = [("sources", None),
             ("catalog", [py, str(HERE / "warehouse.py"), "catalog"]),
             ("build", [py, str(HERE / "warehouse.py"), "build"]),
             ("check", [py, str(HERE / "warehouse.py"), "check"])]
    if upload:
        steps += [("upload_and_verify", [py, str(HERE / "upload.py"), "--execute"]),
                  ("query_azure", [py, str(HERE / "warehouse.py"), "query", "--azure", AZURE_QUERY])]
    else:
        steps.append(("upload_plan", [py, str(HERE / "upload.py")]))
    return steps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upload", action="store_true", help="upload to Azure, verify, and query the tables there")
    args = ap.parse_args()
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file, summary = logs / f"run_{stamp}.log", []
    status = 0
    with open(log_file, "w", encoding="utf-8") as log:
        def say(text: str):
            print(text, flush=True)
            log.write(text + "\n")
            log.flush()

        say(f"pipeline run {stamp}, upload={'yes' if args.upload else 'no'}, repo {REPO.relative_to(BASE)}")
        for name, cmd in stages(args.upload):
            say(f"--- stage: {name}")
            t = time.time()
            if cmd is None:
                code = check_sources()
            else:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
                for line in proc.stdout:
                    say("  " + line.rstrip())
                code = proc.wait()
            summary.append({"stage": name, "exit_code": code, "seconds": round(time.time() - t, 1)})
            say(f"--- stage {name}: {'ok' if code == 0 else f'FAILED ({code})'} in {summary[-1]['seconds']}s")
            if code != 0:
                status = 1
                break
        say("PIPELINE OK" if status == 0 else "PIPELINE FAILED")
    (logs / f"run_{stamp}.json").write_text(json.dumps({"run": stamp, "upload": args.upload, "stages": summary,
                                                        "ok": status == 0}, indent=1))
    print(f"log: {log_file}")
    return status


if __name__ == "__main__":
    sys.exit(main())
