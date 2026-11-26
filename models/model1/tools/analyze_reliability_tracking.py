#!/usr/bin/env python3
"""Analyse the output of run_reliability_tracking.sh: do the reliability scores track degradation?

The statistics and the decision rule are the ones written into docs/RUN_LOG.md ("advisor's hint, and the plan ...")
BEFORE the runs. Per (model, seed) and channel, using the sensor's OWN score (r_cam for camera channels, r_lidar for
lidar channels):

  dose-response   Spearman rho between r and severity over all frames x severities (severity 0 = the clean run),
                  and the median / IQR of r per severity; 95% CI by bootstrap over frames (cluster bootstrap: a
                  frame is resampled with all its severities)
  onset           AUROC of (1 - r) for severity s against severity 0 (same frames); s = 0.5 and s = 1.0 enter the rule
  frame flagging  within one severity: Spearman rho between r and the frame's Car recall (frames with a GT Car), and
                  AUROC of r for "frame recall >= 0.5". Secondary, not part of the rule
  harm            moderate Car 3D AP (from the evaluation log) and mean per-frame recall at each severity

Rule, per channel, over the three M5p seeds: TRACKS when in all seeds rho <= -0.5, AUROC(s=1.0) >= 0.9 and
AUROC(s=0.5) >= 0.8; BLIND when |rho| < 0.2 in every seed; otherwise PARTIAL. A blind channel is a HARMFUL blind spot
when the median over seeds of (AP at s=0 minus AP at s=1) is >= 3 AP. The M4bp models (r computed, not used by the
attention) are analysed the same way; they are the control for "is tracking a property of the estimator or of the gate".

Recall: detections are the 'Car' rows OpenPCDet kept (score >= 0.1), matched greedily by score to the frame's GT Cars at
3D IoU >= 0.5 (the eval_calibration.py definition); recall = matched GT / GT Cars. Needs a GPU for the IoU (pcdet),
so run it inside the Model 1 image:

    python analyze_reliability_tracking.py --dir <output/reliability_tracking> \
        --infos /opt/OpenPCDet/data/kitti_format_mm/kitti_infos_val.pkl --out-json rt.json --out-md rt.md
"""

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np

CHANNELS = ["cam_blur", "cam_dark", "cam_haze", "cam_occlusion", "lidar_sparse", "lidar_fog"]
OWN = {"cam_blur": "r_cam", "cam_dark": "r_cam", "cam_haze": "r_cam", "cam_occlusion": "r_cam",
       "lidar_sparse": "r_lidar", "lidar_fog": "r_lidar"}
SEVERITIES = [0.1, 0.25, 0.5, 0.75, 1.0]
RULE = {"rho_max": -0.5, "auroc_s1_min": 0.9, "auroc_s05_min": 0.8, "blind_abs_rho": 0.2, "harm_ap": 3.0}
N_BOOT = 2000


# ----------------------------------------------------------------------------------------------- statistics
def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), 1-based. r_cam saturates, so ties are the normal case."""
    x = np.asarray(x, dtype=float)
    uniq, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    mean_rank = last - (counts - 1) / 2.0
    return mean_rank[inv]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")   # a constant input has no rank correlation


def auroc(score_pos: np.ndarray, score_neg: np.ndarray) -> float:
    """P(score_pos > score_neg) + 0.5 P(equal): the Mann-Whitney AUROC, ties counted half."""
    if len(score_pos) == 0 or len(score_neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([score_pos, score_neg]))
    n1, n0 = len(score_pos), len(score_neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def cluster_bootstrap(stat, n_frames: int, n_boot: int = N_BOOT, seed: int = 0) -> list:
    """95% percentile CI of stat(idx) where idx are bootstrap-resampled frame indices."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        v = stat(rng.integers(0, n_frames, n_frames))
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


# --------------------------------------------------------------------------------------------------- per-frame IO
def read_rel(path: Path) -> dict:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return {r["frame_id"]: r for r in rows}


def read_ap(log: Path):
    """Moderate Car 3D AP (R40) of the last evaluation in an OpenPCDet test log, or None."""
    if not log.exists():
        return None
    lines = log.read_text(errors="ignore").splitlines()
    idx = [i for i, l in enumerate(lines) if l.startswith("Car AP_R40@0.70, 0.50, 0.50")]
    for l in (lines[idx[-1] + 1: idx[-1] + 6] if idx else []):
        m = re.match(r"3d\s+AP:\s*([\d.]+), ([\d.]+), ([\d.]+)", l)
        if m:
            return float(m.group(2))
    return None


def frame_recall(det_annos: list, gt_infos: list, iou_fn) -> dict:
    """frame_id -> (n_gt_cars, matched). Same matching as eval_calibration.collect."""
    from eval_calibration import greedy_match
    gt_by_frame = {str(i["point_cloud"]["lidar_idx"]): i["annos"] for i in gt_infos}
    out = {}
    for det in det_annos:
        gt = gt_by_frame[str(det["frame_id"])]
        n_obj = int((gt["name"] != "DontCare").sum())
        gt_boxes = gt["gt_boxes_lidar"][:n_obj][gt["name"][:n_obj] == "Car"]
        is_car = np.asarray(det["name"]).astype(str) == "Car"
        boxes, scores = det["boxes_lidar"][is_car], det["score"][is_car]
        if len(gt_boxes) == 0:
            out[str(det["frame_id"])] = (0, 0)
            continue
        tp = greedy_match(iou_fn(boxes, gt_boxes), scores) if len(boxes) else np.zeros(0, bool)
        # greedy_match marks detections; each TP consumed one GT, so matched GT == number of TPs
        out[str(det["frame_id"])] = (len(gt_boxes), int(tp.sum()))
    return out


# ------------------------------------------------------------------------------------------------------ analysis
def condition_name(chan: str, sev: float) -> str:
    """The name run_reliability_tracking.sh gives the files: the severity as written in its SEVERITIES list ('1.0', not '1')."""
    return "clean" if chan == "clean" else f"{chan}_{float(sev)}"


def analyse_channel(rel: dict, rec: dict, ap: dict, chan: str, key: str, sevs=SEVERITIES) -> dict:
    """rel[cond] -> {frame: row}; rec[cond] -> {frame: (n_gt, matched)}; ap[cond] -> float. One model, one channel."""
    clean = rel["clean"]
    frames = sorted(set(clean).intersection(*[set(rel[condition_name(chan, s)]) for s in sevs]))
    n = len(frames)
    levels = [0.0] + list(sevs)
    R = np.array([[(clean if s == 0 else rel[condition_name(chan, s)])[f][key] for f in frames] for s in levels])  # (S, F)
    sev_col = np.array(levels)[:, None] * np.ones((1, n))

    def pooled_rho(idx):
        return spearman(R[:, idx].ravel(), sev_col[:, idx].ravel())

    all_idx = np.arange(n)
    out = {"frames": n, "key": key, "rho": pooled_rho(all_idx), "rho_ci": cluster_bootstrap(pooled_rho, n),
           "per_severity": {}}
    for i, s in enumerate(levels):
        d = {"r_median": float(np.median(R[i])), "r_p25": float(np.percentile(R[i], 25)),
             "r_p75": float(np.percentile(R[i], 75))}
        cond = "clean" if s == 0 else condition_name(chan, s)
        d["ap"] = ap.get(cond)
        if s > 0:
            d["auroc_onset"] = auroc(1 - R[i], 1 - R[0])
            d["auroc_onset_ci"] = cluster_bootstrap(lambda idx, i=i: auroc(1 - R[i][idx], 1 - R[0][idx]), n, 500)
        r_rec = rec.get(cond, {})
        pairs = [(R[i][j], r_rec[f][1] / r_rec[f][0]) for j, f in enumerate(frames) if f in r_rec and r_rec[f][0] > 0]
        if pairs:
            rr, rc = np.array(pairs).T
            d["mean_recall"] = float(rc.mean())
            d["frames_with_gt"] = len(pairs)
            d["rho_r_vs_recall"] = spearman(rr, rc) if rr.std() > 0 and rc.std() > 0 else float("nan")
            good = rc >= 0.5
            d["auroc_flag_bad"] = auroc(rr[good], rr[~good]) if good.any() and (~good).any() else float("nan")
        out["per_severity"][f"{s:g}"] = d
    return out


def verdict(per_seed: list, ap_drop: float | None) -> dict:
    """The pre-registered rule over a channel's per-seed analyses (the M5p seeds)."""
    rho = [a["rho"] for a in per_seed]
    a1 = [a["per_severity"]["1"]["auroc_onset"] for a in per_seed]
    a05 = [a["per_severity"]["0.5"]["auroc_onset"] for a in per_seed]
    tracks = all(r <= RULE["rho_max"] for r in rho) and all(a >= RULE["auroc_s1_min"] for a in a1) \
        and all(a >= RULE["auroc_s05_min"] for a in a05)
    blind = all(abs(r) < RULE["blind_abs_rho"] for r in rho)        # a constant r (nan rho) is also blind
    blind = blind or all(np.isnan(r) for r in rho)
    label = "TRACKS" if tracks else "BLIND" if blind else "PARTIAL"
    out = {"verdict": label, "rho": rho, "auroc_s1": a1, "auroc_s05": a05}
    if label == "BLIND" and ap_drop is not None:
        out["blind_spot"] = "HARMFUL" if ap_drop >= RULE["harm_ap"] else "harmless"
    return out


# ----------------------------------------------------------------------------------------------------- driver
def pcdet_iou3d(a, b):
    from eval_calibration import pcdet_iou3d as f
    return f(a, b)


def load_model(d: Path, label: str, gt_infos: list, iou_fn) -> tuple[dict, dict, dict]:
    rel, rec, ap = {}, {}, {}
    conds = ["clean"] + [condition_name(c, s) for c in CHANNELS for s in SEVERITIES]
    for cond in conds:
        p = d / f"rel_{label}_{cond}.jsonl"
        if not p.exists():
            continue
        rel[cond] = read_rel(p)
        ap[cond] = read_ap(d / f"{label}_{cond}.log")
        pk = d / f"result_{label}_{cond}.pkl"
        if pk.exists():
            rec[cond] = frame_recall(pickle.load(open(pk, "rb")), gt_infos, iou_fn)
    return rel, rec, ap


def main() -> int:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--dir", type=Path, required=True)
    ap_.add_argument("--infos", type=Path, required=True)
    ap_.add_argument("--out-json", type=Path, default=None)
    ap_.add_argument("--out-md", type=Path, default=None)
    args = ap_.parse_args()
    gt_infos = pickle.load(open(args.infos, "rb"))

    results = {}
    for family in ("M5p", "M4bp"):
        labels = sorted(p.name[4:].split("_clean")[0] for p in args.dir.glob(f"rel_{family}_s*_clean.jsonl"))
        for label in labels:
            rel, rec, ap = load_model(args.dir, label, gt_infos, pcdet_iou3d)
            results[label] = {"clean_ap": ap.get("clean"), "channels": {}}
            for chan in CHANNELS:
                if all(condition_name(chan, s) in rel for s in SEVERITIES):
                    results[label]["channels"][chan] = analyse_channel(rel, rec, ap, chan, OWN[chan])
                    other = "r_lidar" if OWN[chan] == "r_cam" else "r_cam"
                    results[label]["channels"][chan]["cross"] = analyse_channel(rel, rec, ap, chan, other)["rho"]
    verdicts = {}
    for family in ("M5p", "M4bp"):
        seeds = [l for l in results if l.startswith(family + "_")]
        for chan in CHANNELS:
            per_seed = [results[l]["channels"][chan] for l in seeds if chan in results[l]["channels"]]
            if len(per_seed) < 3:
                continue
            drops = [a["per_severity"]["0"]["ap"] - a["per_severity"]["1"]["ap"] for a in per_seed
                     if a["per_severity"]["0"]["ap"] is not None and a["per_severity"]["1"]["ap"] is not None]
            verdicts[f"{family}/{chan}"] = verdict(per_seed, float(np.median(drops)) if drops else None)
            verdicts[f"{family}/{chan}"]["ap_drop_s1_median"] = float(np.median(drops)) if drops else None
    out = {"rule": RULE, "models": results, "verdicts": verdicts}
    if args.out_json:
        args.out_json.write_text(json.dumps(out, indent=1, default=float))
    md = render_md(out)
    if args.out_md:
        args.out_md.write_text(md)
    print(md)
    return 0


def render_md(out: dict) -> str:
    f = lambda v, p=2: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{p}f}"
    lines = ["**Verdicts (pre-registered rule, own sensor's score, three seeds)**", "",
             "| Model | Channel | verdict | rho per seed | AUROC(s=0.5) per seed | AUROC(s=1.0) per seed | AP drop s=1 (median) | blind spot |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, v in out["verdicts"].items():
        m, c = k.split("/")
        lines.append(f"| {m} | {c} | **{v['verdict']}** | {', '.join(f(x) for x in v['rho'])} | "
                     f"{', '.join(f(x) for x in v['auroc_s05'])} | {', '.join(f(x) for x in v['auroc_s1'])} | "
                     f"{f(v['ap_drop_s1_median'], 1)} | {v.get('blind_spot', '')} |")
    for label, res in out["models"].items():
        lines += ["", f"**{label}** (clean moderate AP {f(res['clean_ap'])}): median r (IQR) / AP / mean recall per severity", "",
                  "| Channel | " + " | ".join(f"s={s:g}" for s in [0] + SEVERITIES) + " | rho [95% CI] | cross-sensor rho |",
                  "| --- |" + " --- |" * (len(SEVERITIES) + 3)]
        for chan, a in res["channels"].items():
            cells = []
            for s in [0] + SEVERITIES:
                d = a["per_severity"][f"{s:g}"]
                cells.append(f"{f(d['r_median'])} ({f(d['r_p25'])}-{f(d['r_p75'])}) / {f(d['ap'], 1)} / {f(d.get('mean_recall'))}")
            lines.append(f"| {chan} ({a['key']}) | " + " | ".join(cells) +
                         f" | {f(a['rho'])} [{f(a['rho_ci'][0])}, {f(a['rho_ci'][1])}] | {f(a['cross'])} |")
        lines += ["", f"{label}: within-severity frame flagging (Spearman of r vs per-frame recall / AUROC of r for recall >= 0.5)", "",
                  "| Channel | " + " | ".join(f"s={s:g}" for s in [0] + SEVERITIES) + " |", "| --- |" + " --- |" * (len(SEVERITIES) + 1)]
        for chan, a in res["channels"].items():
            lines.append(f"| {chan} | " + " | ".join(
                f"{f(a['per_severity'][f'{s:g}'].get('rho_r_vs_recall'))} / {f(a['per_severity'][f'{s:g}'].get('auroc_flag_bad'))}"
                for s in [0] + SEVERITIES) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
