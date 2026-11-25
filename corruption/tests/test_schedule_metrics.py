"""corruption/sequences.py, schedule.py and metrics.py on hand-checkable cases. CPU only, no model."""

import numpy as np
import pytest

from corruption import metrics, schedule, sequences


# ------------------------------------------------------------------------------------------------- schedule
def test_episode_shape():
    ep = schedule.Episode(onset=10, rise=10, hold=20, fall=10, peak=0.8)
    t = np.array([0, 10, 15, 20, 30, 40, 45, 50, 60])
    assert schedule.sample(ep, t).tolist() == pytest.approx([0, 0, 0.4, 0.8, 0.8, 0.8, 0.4, 0.0, 0.0])
    assert ep.peak_start == 20 and ep.offset == 50


def test_hard_edges_with_zero_ramps():
    ep = schedule.Episode(onset=5, rise=0, hold=10, fall=0)
    assert schedule.sample(ep, np.array([4.9, 5.0, 14.9, 15.0, 20.0])).tolist() == [0.0, 1.0, 1.0, 0.0, 0.0]


@pytest.mark.parametrize("bad", [dict(onset=-1, rise=1, hold=1, fall=1), dict(onset=1, rise=1, hold=1, fall=1, peak=0.0),
                                 dict(onset=1, rise=1, hold=1, fall=1, peak=1.5)])
def test_bad_episodes_raise(bad):
    with pytest.raises(ValueError):
        schedule.Episode(**bad)


# ------------------------------------------------------------------------------------------------- sequences
def write_csv(path, rows):
    path.write_text("kitti_id,stf_sequence,stf_frame,split\n" + "".join(f"{a},{b},{c},{d}\n" for a, b, c, d in rows))


def test_sequences_sorted_by_frame_and_split_filter(tmp_path):
    p = tmp_path / "id_mapping.csv"
    write_csv(p, [("000001", "A", 300, "val"), ("000002", "A", 100, "val"), ("000003", "B", 50, "train"), ("000004", "A", 200, "val")])
    seqs = sequences.load_sequences(p, "val")
    assert list(seqs) == ["A"] and [k for k, _ in seqs["A"]] == ["000002", "000004", "000001"]
    assert sequences.frame_times(seqs["A"], fps=10).tolist() == [0.0, 10.0, 20.0]
    assert sequences.coverage(seqs, fps=10, min_frames=3, min_span_s=15)["usable_frames"] == 3
    assert sequences.coverage(seqs, fps=10, min_frames=3, min_span_s=25)["usable_frames"] == 0


def test_seconds_need_an_explicit_frame_rate():
    with pytest.raises(ValueError):
        sequences.frame_times([("1", 0), ("2", 100)], fps=0)


# --------------------------------------------------------------------------------------------------- metrics
T = np.arange(0.0, 100.0, 10.0)                       # ten frames, 10 s apart


def test_lead_time_warning_before_failure():
    quality = np.array([1, 1, 1, 0.95, 0.80, 0.5, 0.5, 0.9, 1.0, 1.0])     # failure (<= 0.9 of baseline 1.0) at t=40
    warning = np.array([0, 0, 0, 0.6, 0.9, 0.9, 0.9, 0.2, 0, 0])             # warning >= 0.5 at t=30
    assert metrics.failure_time(T, quality, onset=25) == 40.0
    assert metrics.lead_time(T, warning, quality, onset=25, threshold=0.5) == 10.0


def test_no_warning_or_late_warning_is_zero_and_no_failure_is_none():
    quality = np.array([1, 1, 1, 0.95, 0.80, 0.5, 0.5, 0.9, 1.0, 1.0])
    assert metrics.lead_time(T, np.zeros(10), quality, onset=25, threshold=0.5) == 0.0          # never warned
    late = np.array([0, 0, 0, 0, 0, 0.9, 0.9, 0, 0, 0])
    assert metrics.lead_time(T, late, quality, onset=25, threshold=0.5) == 0.0                   # warned after the drop
    assert metrics.lead_time(T, late, np.ones(10), onset=25, threshold=0.5) is None            # nothing failed


def test_recovery_time_and_censoring():
    quality = np.array([1, 1, 1, 0.95, 0.80, 0.5, 0.5, 0.9, 1.0, 1.0])
    # baseline 1.0, tol 5%: first frame >= 0.95 after t_off=50 is t=80 -> 30 s; with hold=2 still t=80 (80 and 90)
    assert metrics.recovery_time(T, quality, onset=25, t_off=50) == 30.0
    assert metrics.recovery_time(T, quality, onset=25, t_off=50, hold=2) == 30.0
    assert metrics.recovery_time(T, quality, onset=25, t_off=50, hold=3) is None                # runs out of sequence: censored
    stuck = np.array([1, 1, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])                               # baseline 1.0, never back
    assert metrics.recovery_time(T, stuck, onset=25, t_off=50) is None


def test_pre_onset_baseline_needed():
    assert metrics.failure_time(T, np.ones(10), onset=0) is None


def test_threshold_is_taken_from_clean_frames_only():
    clean = np.linspace(0.0, 0.2, 101)
    assert metrics.threshold_from_clean(clean, 0.99) == pytest.approx(0.198)


def test_worst_decile():
    scores = np.arange(1.0, 101.0)                                                              # 1..100
    out = metrics.worst_decile(scores, clear_reference=50.0)
    assert out["n_worst"] == 10 and out["worst_mean"] == 5.5 and out["fraction_of_clear"] == pytest.approx(0.11)
