"""The graded sensor failures: severity 0 is a no-op, the dose is monotone, and they are deterministic (CPU only)."""

import numpy as np
import pytest

import eval_severity as es


def sample(seed=0):
    rng = np.random.default_rng(seed)
    n = 4000
    pts = np.stack([rng.uniform(1, 70, n), rng.uniform(-30, 30, n), rng.uniform(-2, 1, n), rng.uniform(0, 255, n)], 1)
    return {"frame_id": "000001", "points": pts.astype(np.float32),
            "images": rng.uniform(0.2, 0.9, (64, 96, 3)).astype(np.float32)}


def run(name, s, monkeypatch, seed=0):
    monkeypatch.setenv("M1_SEVERITY", str(s))
    return getattr(es, name)(sample(), np.random.default_rng(seed))


@pytest.mark.parametrize("name", es.CHANNELS)
def test_severity_zero_is_untouched(name, monkeypatch):
    if name == "lidar_fog":
        pytest.importorskip("scipy")
    ref = sample()
    out = run(name, 0.0, monkeypatch)
    assert np.array_equal(out["points"], ref["points"]) and np.array_equal(out["images"], ref["images"])


@pytest.mark.parametrize("name", [c for c in es.CHANNELS if c != "lidar_fog"])
def test_deterministic_for_a_given_seed(name, monkeypatch):
    a, b = run(name, 0.5, monkeypatch), run(name, 0.5, monkeypatch)
    assert np.array_equal(a["points"], b["points"]) and np.array_equal(a["images"], b["images"])


def test_missing_or_bad_severity_fails_loudly(monkeypatch):
    monkeypatch.delenv("M1_SEVERITY", raising=False)
    with pytest.raises(KeyError):
        es.cam_blur(sample(), np.random.default_rng(0))
    monkeypatch.setenv("M1_SEVERITY", "1.5")
    with pytest.raises(ValueError):
        es.cam_blur(sample(), np.random.default_rng(0))


def test_blur_removes_detail_monotonically(monkeypatch):
    var = [run("cam_blur", s, monkeypatch)["images"].std() for s in (0.0, 0.1, 0.25, 0.5, 1.0)]
    assert all(a > b for a, b in zip(var, var[1:]))


def test_dark_scales_brightness(monkeypatch):
    base = sample()["images"].mean()
    assert run("cam_dark", 1.0, monkeypatch)["images"].mean() == pytest.approx(base * 0.05, rel=1e-3)
    means = [run("cam_dark", s, monkeypatch)["images"].mean() for s in (0.0, 0.25, 0.5, 1.0)]
    assert all(a > b for a, b in zip(means, means[1:]))


def test_haze_at_full_severity_matches_the_eval_corruptions_haze(monkeypatch):
    import eval_corruptions as ec
    full = run("cam_haze", 1.0, monkeypatch)["images"]
    ref = ec.cam_haze(sample(), np.random.default_rng(0))["images"]
    assert np.allclose(full, ref, atol=1e-6)
    spread = [run("cam_haze", s, monkeypatch)["images"].std() for s in (0.0, 0.25, 0.5, 1.0)]
    assert all(a > b for a, b in zip(spread, spread[1:]))


def test_occlusion_area_grows_with_severity(monkeypatch):
    changed = [float((run("cam_occlusion", s, monkeypatch)["images"] != sample()["images"]).any(axis=2).mean())
               for s in (0.1, 0.5, 1.0)]
    assert changed[0] < changed[1] < changed[2]
    assert changed[2] == pytest.approx(0.8, abs=0.1)


def test_sparse_keeps_the_stated_fraction(monkeypatch):
    n = len(sample()["points"])
    for s in (0.25, 0.5, 1.0):
        kept = len(run("lidar_sparse", s, monkeypatch)["points"]) / n
        assert kept == pytest.approx(0.02 ** s, abs=0.01)
    assert len(run("lidar_sparse", 1.0, monkeypatch)["points"]) >= 50      # spconv needs voxels
