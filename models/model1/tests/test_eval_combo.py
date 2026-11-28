"""Two-failure conditions are the composition of the single-sensor ones (CPU only)."""

import numpy as np
import pytest

import eval_combo
import eval_severity as es


def sample():
    rng = np.random.default_rng(0)
    n = 4000
    pts = np.stack([rng.uniform(1, 70, n), rng.uniform(-30, 30, n), rng.uniform(-2, 1, n), rng.uniform(0, 255, n)], 1)
    return {"frame_id": "000001", "points": pts.astype(np.float32),
            "images": rng.uniform(0.2, 0.9, (64, 96, 3)).astype(np.float32)}


@pytest.mark.parametrize("lidar", ["lidar_sparse", "lidar_fog"])
@pytest.mark.parametrize("cam", ["cam_blur", "cam_occlusion"])
def test_combo_equals_the_two_single_sensor_corruptions(lidar, cam, monkeypatch):
    if lidar == "lidar_fog":
        pytest.importorskip("scipy")
        pytest.importorskip("corruption.fog")
    monkeypatch.setenv("M1_SEVERITY", "0.5")
    monkeypatch.setenv("M1_COMBO", f"{lidar}+{cam}")
    both = eval_combo.combo(sample(), np.random.default_rng(123))
    only_lidar = getattr(es, lidar)(sample(), np.random.default_rng(123))
    only_cam = getattr(es, cam)(sample(), np.random.default_rng(123))
    assert np.array_equal(both["points"], only_lidar["points"])
    assert np.array_equal(both["images"], only_cam["images"])
    assert not np.array_equal(both["images"], sample()["images"])       # and something did happen to each sensor
    assert not np.array_equal(both["points"], sample()["points"])


def test_severity_zero_is_untouched(monkeypatch):
    monkeypatch.setenv("M1_SEVERITY", "0")
    monkeypatch.setenv("M1_COMBO", "lidar_sparse+cam_blur")
    out = eval_combo.combo(sample(), np.random.default_rng(1))
    assert np.array_equal(out["points"], sample()["points"]) and np.array_equal(out["images"], sample()["images"])


@pytest.mark.parametrize("bad", ["cam_blur", "cam_blur+cam_dark", "lidar_fog+lidar_sparse", "lidar_fog+cam_nothing"])
def test_needs_one_lidar_and_one_camera_channel(bad):
    with pytest.raises(ValueError):
        eval_combo.parts(bad)
