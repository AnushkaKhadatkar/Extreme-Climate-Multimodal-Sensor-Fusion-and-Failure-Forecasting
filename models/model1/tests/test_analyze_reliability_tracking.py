"""Statistics and the pre-registered decision rule of analyze_reliability_tracking.py, on hand-checkable data (no GPU)."""

import re
from pathlib import Path

import numpy as np
import pytest

import analyze_reliability_tracking as art


def test_rankdata_averages_ties():
    assert art.rankdata(np.array([10, 20, 20, 30])).tolist() == [1.0, 2.5, 2.5, 4.0]


def test_spearman_known_values():
    x = np.arange(10.0)
    assert art.spearman(x, x ** 3) == pytest.approx(1.0)
    assert art.spearman(x, -x) == pytest.approx(-1.0)
    assert np.isnan(art.spearman(x, np.ones(10)))               # a constant has no rank correlation


def test_auroc_known_values():
    assert art.auroc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert art.auroc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert art.auroc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5     # all ties
    assert art.auroc(np.array([2.0, 1.0]), np.array([1.5])) == 0.5          # one win, one loss


def make_rel(chan, key, fn, n=120, seed=0):
    """rel[cond] -> {frame: row}; fn(severity, rng) -> r for one frame."""
    rng = np.random.default_rng(seed)
    rel = {}
    for cond, s in [("clean", 0.0)] + [(art.condition_name(chan, s), s) for s in art.SEVERITIES]:
        rel[cond] = {f"{i:06d}": {"frame_id": f"{i:06d}", "r_lidar": 0.8, "r_cam": 0.8, key: float(fn(s, rng))}
                     for i in range(n)}
    return rel


def run_chan(fn, key="r_cam", chan="cam_blur", drop=10.0):
    rel = make_rel(chan, key, fn)
    ap = {"clean": 75.0, **{art.condition_name(chan, s): 75.0 - drop * s for s in art.SEVERITIES}}
    return art.analyse_channel(rel, {}, ap, chan, key)


def test_a_score_that_falls_with_dose_tracks():
    a = run_chan(lambda s, rng: 0.85 - 0.8 * s + rng.normal(0, 0.03))
    assert a["rho"] < -0.8 and a["rho_ci"][1] < -0.7
    assert a["per_severity"]["1"]["auroc_onset"] > 0.99 and a["per_severity"]["0.5"]["auroc_onset"] > 0.95
    assert art.verdict([a, a, a], 10.0)["verdict"] == "TRACKS"


def test_a_constant_score_is_blind_and_the_blind_spot_is_classed_by_ap_drop():
    a = run_chan(lambda s, rng: 0.83)
    assert np.isnan(a["rho"])                                   # constant r: no rank correlation at all
    assert art.verdict([a, a, a], 10.0) == {"verdict": "BLIND", "rho": [a["rho"]] * 3, "auroc_s1": [0.5] * 3,
                                            "auroc_s05": [0.5] * 3, "blind_spot": "HARMFUL"}
    assert art.verdict([a, a, a], 1.0)["blind_spot"] == "harmless"


def test_a_score_that_only_reacts_at_the_top_dose_is_partial():
    a = run_chan(lambda s, rng: (0.1 if s == 1.0 else 0.85) + rng.normal(0, 0.01))
    assert -0.5 < a["rho"] < 0                                  # a step at s=1 is a weak rank correlation
    assert art.verdict([a, a, a], 10.0)["verdict"] == "PARTIAL"


def test_one_disagreeing_seed_prevents_tracks():
    good = run_chan(lambda s, rng: 0.85 - 0.8 * s + rng.normal(0, 0.03))
    flat = run_chan(lambda s, rng: 0.83 + rng.normal(0, 0.03))
    assert art.verdict([good, good, flat], 10.0)["verdict"] != "TRACKS"


def test_condition_names_are_the_ones_the_run_script_writes():
    """Regression: the analysis looked for '<channel>_1' while the script writes '<channel>_1.0', so every table was empty."""
    script = (Path(__file__).resolve().parents[1] / "tools" / "run_reliability_tracking.sh").read_text()
    sevs = re.search(r'SEVERITIES=\$\{SEVERITIES:-"([^"]+)"\}', script).group(1).split()
    chans = re.search(r'CHANNELS=\$\{CHANNELS:-"([^"]+)"\}', script).group(1).split()
    assert chans == art.CHANNELS and [float(s) for s in sevs] == art.SEVERITIES
    for c in chans:
        assert [art.condition_name(c, float(s)) for s in sevs] == [f"{c}_{s}" for s in sevs]


def test_frame_recall_counts_matched_ground_truth_cars():
    gt = [{"point_cloud": {"lidar_idx": "000001"}, "annos": {
        "name": np.array(["Car", "Car", "Pedestrian", "DontCare"]),
        "gt_boxes_lidar": np.array([[10, 0, -1, 4, 1.6, 1.5, 0], [20, 5, -1, 4, 1.6, 1.5, 0], [5, 2, -1, .8, .6, 1.7, 0]], float),
        "bbox": np.zeros((4, 4))}},
        {"point_cloud": {"lidar_idx": "000002"}, "annos": {
            "name": np.array(["DontCare"]), "gt_boxes_lidar": np.zeros((0, 7)), "bbox": np.zeros((1, 4))}}]
    det = [{"frame_id": "000001", "name": np.array(["Car", "Car"]), "score": np.array([0.9, 0.5]),
            "boxes_lidar": np.zeros((2, 7)), "bbox": np.zeros((2, 4))},
           {"frame_id": "000002", "name": np.zeros(0), "score": np.zeros(0), "boxes_lidar": np.zeros((0, 7)), "bbox": np.zeros((0, 4))}]
    fake_iou = lambda d, g: np.array([[0.9, 0.0], [0.0, 0.0]])[: len(d), : len(g)]    # only det 0 matches GT 0
    assert art.frame_recall(det, gt, fake_iou) == {"000001": (2, 1), "000002": (0, 0)}
