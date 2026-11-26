#!/usr/bin/env python3
"""Draw the reliability-tracking dose-response from rt.json (tools/analyze_reliability_tracking.py).

    python make_tracking_figure.py --rt <rt.json> --out models/model1/docs/figures/model1_reliability_tracking.png

One column per corruption channel (all six, none left out), M5p (gated model) only, one line per seed. Top row: median
reliability score of the corrupted sensor. Bottom row: moderate Car 3D AP at the same dose. Two rows with their own axes,
never a dual axis. Needs numpy + matplotlib. Colours: the dataviz reference palette's first three categorical slots in
fixed order, plus a distinct marker per seed so identity does not rest on colour.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CHANNELS = [("lidar_fog", "Lidar fog"), ("lidar_sparse", "Lidar sparse"), ("cam_blur", "Camera blur"),
            ("cam_occlusion", "Camera occlusion"), ("cam_dark", "Camera dark"), ("cam_haze", "Camera haze")]
SEEDS = [("M5p_s111", "seed 111", "#257de0", "o"), ("M5p_s222", "seed 222", "#f47230", "s"),
         ("M5p_s666", "seed 666", "#00b894", "^")]
LEVELS = ["0", "0.1", "0.25", "0.5", "0.75", "1"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rt = json.loads(args.rt.read_text())
    x = [float(s) for s in LEVELS]

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(2, len(CHANNELS), figsize=(16, 6.4), sharex=True, sharey="row")
    for col, (chan, title) in enumerate(CHANNELS):
        verdict = rt["verdicts"][f"M5p/{chan}"]["verdict"]
        axes[0, col].set_title(f"{title}\n{verdict.lower()}", fontsize=11)
        for label, name, colour, marker in SEEDS:
            per = rt["models"][label]["channels"][chan]["per_severity"]
            for row, key in ((0, "r_median"), (1, "ap")):
                axes[row, col].plot(x, [per[s][key] for s in LEVELS], color=colour, marker=marker, markersize=6,
                                    linewidth=2, label=name)
        for row in (0, 1):
            a = axes[row, col]
            a.grid(axis="y", color=GRID, linewidth=0.8)
            a.set_axisbelow(True)
            a.spines[["top", "right"]].set_visible(False)
        axes[1, col].set_xlabel("severity")
        axes[1, col].set_xticks([0, 0.5, 1.0])
    axes[0, 0].set_ylabel("median reliability score\n(corrupted sensor)")
    axes[1, 0].set_ylabel("Car 3D AP, moderate")
    axes[0, 0].set_ylim(-0.03, 1.0)
    axes[1, 0].set_ylim(0, 85)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False)
    fig.suptitle("Gated model (M5p): does the reliability score fall when detection falls?", x=0.01, ha="left", fontsize=13)
    fig.text(0.01, 0.005, "Clear validation split (781 frames); synthetic corruptions, fog is a lidar-only physical "
             "simulation. Verdicts are the pre-registered rule over the three seeds.", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, facecolor="white")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
