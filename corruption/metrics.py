"""The three metrics of context.md section 4 that need a severity schedule or a set of scenarios: failure lead time,
recovery time and worst-decile AP. Pure numpy; no model, no GPU.

These are OPERATIONAL definitions of one-line targets in context.md ("Warning before a 10% AP drop", "Return to within 5%
of pre-failure AP after sensor returns", "bottom 10% of scenarios"). They are written down here as proposals and must be
confirmed with the team and advisor before any number is reported: in particular what "AP" means on a handful of frames. AP
needs many frames, so every function takes a per-frame QUALITY series (for example windowed recall or windowed AP, chosen by
the caller and stated in the output), not AP itself. Times are seconds (convert frame numbers with sequences.frame_times,
which needs a confirmed frame rate).

Conventions, fixed here so the numbers cannot be steered after the fact:
  - A failure is the first frame at or after `onset` whose quality is at most (1 - drop) times the pre-onset mean quality.
  - A warning is the first frame whose warning score is >= `threshold`. The threshold is chosen on CLEAN frames only
    (`threshold_from_clean`), never on the corrupted run being scored.
  - Lead time = failure time - warning time, floored at 0; no warning at all counts as 0 ("zero by construction" for a
    system without a reliability signal); a sequence with no failure has no lead time and is reported separately.
  - Recovery time = first time at or after `t_off` from which quality stays within `tol` of the pre-failure mean for `hold`
    consecutive frames, minus `t_off`; None when it never does inside the sequence (censored, not zero).
"""

import numpy as np


def threshold_from_clean(clean_warning: np.ndarray, quantile: float = 0.99) -> float:
    """A warning threshold from clean frames only: the given quantile of the warning score (1 - r) on clean data, so a
    clean frame triggers a warning with probability about 1 - quantile."""
    return float(np.quantile(np.asarray(clean_warning, dtype=float), quantile))


def pre_onset_mean(times, quality, onset: float) -> float | None:
    times, quality = np.asarray(times, float), np.asarray(quality, float)
    pre = quality[times < onset]
    return float(pre.mean()) if len(pre) else None


def failure_time(times, quality, onset: float, drop: float = 0.10) -> float | None:
    times, quality = np.asarray(times, float), np.asarray(quality, float)
    base = pre_onset_mean(times, quality, onset)
    if base is None:
        return None
    hit = np.where((times >= onset) & (quality <= (1.0 - drop) * base))[0]
    return float(times[hit[0]]) if len(hit) else None


def warning_time(times, warning, threshold: float) -> float | None:
    times, warning = np.asarray(times, float), np.asarray(warning, float)
    hit = np.where(warning >= threshold)[0]
    return float(times[hit[0]]) if len(hit) else None


def lead_time(times, warning, quality, onset: float, threshold: float, drop: float = 0.10) -> float | None:
    """Seconds of warning before the quality drop; 0.0 when the warning is late or absent; None when no failure occurs."""
    t_fail = failure_time(times, quality, onset, drop)
    if t_fail is None:
        return None
    t_warn = warning_time(times, warning, threshold)
    return 0.0 if t_warn is None else max(0.0, t_fail - t_warn)


def recovery_time(times, quality, onset: float, t_off: float, tol: float = 0.05, hold: int = 1) -> float | None:
    times, quality = np.asarray(times, float), np.asarray(quality, float)
    base = pre_onset_mean(times, quality, onset)
    if base is None:
        return None
    ok = quality >= (1.0 - tol) * base
    for i in np.where(times >= t_off)[0]:
        if ok[i: i + hold].all() and len(ok[i: i + hold]) == hold:
            return float(times[i] - t_off)
    return None


def worst_decile(scores, clear_reference: float, frac: float = 0.10) -> dict:
    """Mean of the worst `frac` of per-scenario scores, and that mean as a fraction of the clear-weather reference
    (context.md target: >= 0.70). The caller defines a scenario and its score."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = max(1, int(np.ceil(frac * len(s))))
    worst = float(s[:k].mean())
    return {"worst_mean": worst, "fraction_of_clear": worst / clear_reference, "n_scenarios": int(len(s)), "n_worst": k}
