"""The pre-registered gate rule and the file reading of analyze_gate.py, on synthetic data (no GPU, no real results)."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

import analyze_gate as ag


def test_seeds_and_conditions_match_the_queue_scripts():
    tools = Path(__file__).resolve().parents[1] / "tools"
    queue = (tools / "run_gate_queue.sh").read_text()
    extra = (tools / "run_extra_seed_queue.sh").read_text()
    new = [int(s) for s in re.search(r"for s in ([\d ]+); do", queue).group(1).split()]
    assert ag.SEEDS == [666, 111, 222] + new + [int(re.search(r"SEED=\$\{SEED:-(\d+)\}", extra).group(1))]
    two = (tools / "run_two_failure.sh").read_text()
    get = lambda k: re.search(k + r'=\$\{' + k + r':-"([^"]+)"\}', two).group(1).split()
    assert ag.CONDITIONS == [f"{l}+{c}_{s}" for l in get("CONDS_LIDAR") for c in get("CONDS_CAM") for s in get("SEVERITIES")]


def test_interval_matches_a_hand_computation():
    out = ag.paired_interval([1, 2, 3, 4, 5, 6, 7])
    # mean 4, sd sqrt(14/3), t(0.9875, 6 df) = 2.9687
    half = 2.9687 * np.sqrt(14 / 3) / np.sqrt(7)
    assert out["mean"] == 4 and out["lo"] == pytest.approx(4 - half, abs=1e-3) and out["hi"] == pytest.approx(4 + half, abs=1e-3)


def noisy(mean, spread=0.1):
    return mean + spread * np.array([-1.5, -1, -0.5, 0, 0.5, 1, 1.5])


def test_helps_needs_both_an_interval_above_zero_and_the_smallest_effect():
    assert ag.decide(noisy(1.5), noisy(0.02, 0.001))["ap"]["verdict"] == "HELPS"
    assert ag.decide(noisy(0.5), noisy(0.02, 0.001))["ap"]["verdict"].startswith("INCONCLUSIVE (consistent")
    assert ag.decide(noisy(1.5, 3.0), noisy(0.02, 0.001))["ap"]["verdict"] == "INCONCLUSIVE"      # big mean, wide interval


def test_hurts_is_the_mirror_image():
    d = ag.decide(noisy(-1.5), noisy(-0.02, 0.001))
    assert d["ap"]["verdict"] == "HURTS" and d["ece"]["verdict"] == "HURTS"


def test_a_calibration_gain_with_an_ap_cost_is_a_trade_off():
    assert ag.decide(noisy(-1.5), noisy(0.02, 0.001))["ece"]["verdict"].startswith("TRADE-OFF")
    assert ag.decide(noisy(-0.8), noisy(0.02, 0.001))["ece"]["verdict"] == "HELPS"                 # cost within 1.0 AP


def test_gap_signs_mean_gate_better():
    assert ag.gap({"ap": 51.0, "ece": 0.10}, {"ap": 50.0, "ece": 0.12}) == (1.0, pytest.approx(0.02))


def write_fake_output(root: Path, finished: bool):
    def log(path, ap):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"Car AP_R40@0.70, 0.50, 0.50:\nbbox AP:1, 1, 1\nbev  AP:1, 1, 1\n3d   AP:90.0, {ap:.4f}, 70.0\n")

    def ece(path, v):
        path.write_text(json.dumps({"overall": {"ece": v}}))

    for model, bonus in (("M5p", 2.0), ("M4bp", 0.0)):
        for k, seed in enumerate(ag.SEEDS):
            for split in ("test_clear", "val"):
                for cond in ["clean"] + ag.CONDITIONS:
                    d = root / "two_failure" / split
                    log(d / f"{model}_s{seed}_{cond}.log", 50.0 + bonus + 0.1 * k * (bonus > 0))
                    ece(d / f"ece_{model}_s{seed}_{cond}.json", 0.15 - 0.01 * bonus)
            cfg, tag = ag.MODELS[model]
            d = root / "model1" / cfg / tag.format(seed) / "model1_logs"
            for split in ag.REAL_SPLITS:
                log(d / f"eval_{split}.log", 60.0 + bonus)
                ece(d / f"ece_{split}.json", 0.15)
    (root / "gate_queue").mkdir(parents=True, exist_ok=True)
    (root / "gate_queue" / "queue_extra.log").write_text("EXTRA_DONE failed_steps=0\n" if finished else "EXTRA waiting\n")


def test_refuses_before_the_queue_is_finished(tmp_path):
    write_fake_output(tmp_path, finished=False)
    with pytest.raises(SystemExit, match="Refusing"):
        ag.evaluate(tmp_path)


def test_end_to_end_on_fake_files_and_a_missing_file_is_an_error(tmp_path):
    write_fake_output(tmp_path, finished=True)
    res = ag.evaluate(tmp_path)
    assert res["primary"]["ap"]["n"] == 7 and res["primary"]["ap"]["mean"] == pytest.approx(2.3)
    assert res["primary"]["ap"]["verdict"] == "HELPS"
    assert res["primary"]["ece"]["mean"] == pytest.approx(0.02)
    assert "Primary endpoints" in ag.render_md(res)
    (tmp_path / "two_failure" / "test_clear" / f"ece_M4bp_s777_{ag.CONDITIONS[0]}.json").unlink()
    with pytest.raises(FileNotFoundError):
        ag.evaluate(tmp_path)
