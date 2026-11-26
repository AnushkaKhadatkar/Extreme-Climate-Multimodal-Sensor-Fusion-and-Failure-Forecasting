#!/usr/bin/env python3
"""The gate question: evaluate the two primary endpoints of docs/RUN_LOG.md (2026-11-25 plan, Amendments 1 and 2).

Written and committed BEFORE any gate-vs-no-gate result was opened. It refuses to run unless the extra-seed queue has
finished cleanly (so the numbers cannot be looked at part-way), and it needs every one of the 7 seed pairs and every one
of the 8 two-failure conditions: a missing file is an error, never a silently smaller average.

    python analyze_gate.py --output /opt/OpenPCDet/output --out-md gate.md --out-json gate.json

Endpoints, on test_clear, one number per seed pair (mean over the 8 two-failure conditions; clean is not included):
    AP    gap = M5p - M4bp moderate Car 3D AP                     (positive = the gate is better)
    ECE   gap = M4bp - M5p Car ECE                                (positive = the gate is better)
Each endpoint: paired t interval over the 7 gaps at 97.5% (two endpoints, Bonferroni).
    HELPS / HURTS   the interval excludes 0 in that direction AND |mean gap| >= 1.0 AP (0.01 ECE) in that direction
    INCONCLUSIVE    everything else; "consistent but below the smallest effect" when the interval excludes 0
    TRADE-OFF       the ECE endpoint says HELPS but the mean AP gap is below -1.0
Secondary output (descriptive only, no verdict): per-condition gaps on test_clear and val, and the real STF test splits.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_reliability_tracking import read_ap

SEEDS = [666, 111, 222, 333, 444, 555, 777]
CONDITIONS = [f"{l}+{c}_{s}" for l in ("lidar_fog", "lidar_sparse") for c in ("cam_blur", "cam_occlusion")
              for s in ("0.5", "1.0")]
MODELS = {"M5p": ("model1_lidar_rgb_photo", "m5p_floor0.1_photo_fp32_seed{}"),
          "M4bp": ("model1_lidar_rgb_nogate_photo", "m4bp_nogate_photo_fp32_seed{}")}
REAL_SPLITS = ["test_clear", "test_light_fog", "test_dense_fog"]
SMALLEST = {"ap": 1.0, "ece": 0.01}
CONFIDENCE = 0.975


def paired_interval(gaps, confidence: float = CONFIDENCE) -> dict:
    """Mean of the per-pair gaps with its two-sided t interval."""
    from scipy import stats
    g = np.asarray(gaps, dtype=float)
    if len(g) < 2 or not np.isfinite(g).all():
        raise ValueError(f"need at least 2 finite gaps, got {g}")
    mean, se = float(g.mean()), float(g.std(ddof=1) / np.sqrt(len(g)))
    half = float(stats.t.ppf(0.5 + confidence / 2.0, len(g) - 1)) * se
    return {"mean": mean, "lo": mean - half, "hi": mean + half, "n": int(len(g)), "gaps": g.tolist()}


def classify(interval: dict, smallest: float) -> str:
    mean, lo, hi = interval["mean"], interval["lo"], interval["hi"]
    if lo > 0:
        return "HELPS" if mean >= smallest else "INCONCLUSIVE (consistent but below the smallest effect)"
    if hi < 0:
        return "HURTS" if mean <= -smallest else "INCONCLUSIVE (consistent but below the smallest effect)"
    return "INCONCLUSIVE"


def decide(ap_gaps, ece_gaps) -> dict:
    """Apply the pre-registered rule to the per-pair gaps of both endpoints."""
    ap, ece = paired_interval(ap_gaps), paired_interval(ece_gaps)
    ap["verdict"] = classify(ap, SMALLEST["ap"])
    ece["verdict"] = classify(ece, SMALLEST["ece"])
    if ece["verdict"] == "HELPS" and ap["mean"] < -SMALLEST["ap"]:
        ece["verdict"] = "TRADE-OFF (better calibrated, but more than 1.0 AP worse)"
    return {"ap": ap, "ece": ece}


def read_ece(path: Path) -> float:
    return float(json.loads(path.read_text())["overall"]["ece"])


def grid_value(output: Path, split: str, model: str, seed: int, cond: str) -> dict:
    d = output / "two_failure" / split
    label = f"{model}_s{seed}"
    ap = read_ap(d / f"{label}_{cond}.log")
    if ap is None:
        raise FileNotFoundError(f"no AP in {d / f'{label}_{cond}.log'}")
    return {"ap": ap, "ece": read_ece(d / f"ece_{label}_{cond}.json")}


def real_value(output: Path, model: str, seed: int, split: str) -> dict:
    cfg, tag = MODELS[model]
    d = output / "model1" / cfg / tag.format(seed) / "model1_logs"
    ap = read_ap(d / f"eval_{split}.log")
    if ap is None:
        raise FileNotFoundError(f"no AP in {d / f'eval_{split}.log'}")
    return {"ap": ap, "ece": read_ece(d / f"ece_{split}.json")}


def gap(a: dict, b: dict) -> tuple:
    """(AP gap M5p - M4bp, ECE gap M4bp - M5p) for a = M5p, b = M4bp: positive = the gate is better."""
    return a["ap"] - b["ap"], b["ece"] - a["ece"]


def require_finished(output: Path) -> None:
    log = output / "gate_queue" / "queue_extra.log"
    if not log.exists() or "EXTRA_DONE failed_steps=0" not in log.read_text(errors="ignore"):
        raise SystemExit("Refusing to run: the extra-seed queue has not finished cleanly (no 'EXTRA_DONE failed_steps=0' "
                         f"in {log}). The gate comparison is opened once, on all seven pairs.")


def evaluate(output: Path) -> dict:
    require_finished(output)
    res = {"seeds": SEEDS, "conditions": CONDITIONS, "grid": {}, "real": {}}
    for split in ("test_clear", "val"):
        res["grid"][split] = {}
        for cond in ["clean"] + CONDITIONS:
            res["grid"][split][cond] = {
                str(s): gap(grid_value(output, split, "M5p", s, cond), grid_value(output, split, "M4bp", s, cond))
                for s in SEEDS}
    per_pair = lambda i: [float(np.mean([res["grid"]["test_clear"][c][str(s)][i] for c in CONDITIONS])) for s in SEEDS]
    res["primary"] = decide(per_pair(0), per_pair(1))
    for split in REAL_SPLITS:
        res["real"][split] = {str(s): gap(real_value(output, "M5p", s, split), real_value(output, "M4bp", s, split))
                              for s in SEEDS}
    return res


def render_md(res: dict) -> str:
    p = res["primary"]
    lines = ["**Primary endpoints** (test_clear, two sensors degraded, mean over 8 conditions per pair; positive = gate better)",
             "", "| Endpoint | mean gap | 97.5% interval | verdict |", "| --- | --- | --- | --- |",
             f"| AP (M5p - M4bp) | {p['ap']['mean']:+.2f} | [{p['ap']['lo']:+.2f}, {p['ap']['hi']:+.2f}] | **{p['ap']['verdict']}** |",
             f"| ECE (M4bp - M5p) | {p['ece']['mean']:+.4f} | [{p['ece']['lo']:+.4f}, {p['ece']['hi']:+.4f}] | **{p['ece']['verdict']}** |",
             "", "| Seed pair | " + " | ".join(str(s) for s in res["seeds"]) + " |", "| --- |" + " --- |" * len(res["seeds"]),
             "| AP gap | " + " | ".join(f"{g:+.2f}" for g in p["ap"]["gaps"]) + " |",
             "| ECE gap | " + " | ".join(f"{g:+.4f}" for g in p["ece"]["gaps"]) + " |"]

    def table(title, rows):
        out = ["", title, "", "| Condition | AP gap mean (min, max) | pairs with AP gap > 0 | ECE gap mean (min, max) | pairs with ECE gap > 0 |",
               "| --- | --- | --- | --- | --- |"]
        for name, by_seed in rows.items():
            a = np.array([v[0] for v in by_seed.values()])
            e = np.array([v[1] for v in by_seed.values()])
            out.append(f"| {name} | {a.mean():+.2f} ({a.min():+.2f}, {a.max():+.2f}) | {(a > 0).sum()}/{len(a)} | "
                       f"{e.mean():+.4f} ({e.min():+.4f}, {e.max():+.4f}) | {(e > 0).sum()}/{len(e)} |")
        return out

    lines += table("**Secondary, descriptive only: per condition, test_clear**", res["grid"]["test_clear"])
    lines += table("**Secondary, descriptive only: per condition, clear val**", res["grid"]["val"])
    lines += table("**Secondary, descriptive only: real STF test splits**", res["real"])
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, required=True, help="the OpenPCDet output directory")
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    res = evaluate(args.output)
    md = render_md(res)
    if args.out_json:
        args.out_json.write_text(json.dumps(res, indent=1))
    if args.out_md:
        args.out_md.write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
