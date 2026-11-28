"""Severity schedules: severity as a function of time within a sequence (DESIGN.md section 4).

A schedule is a plain function of time (seconds) returning a severity in [0, 1] for each frame time; the harness feeds that
severity to a channel's `apply(data_dict, severity, rng)`. Two channels sharing one schedule's output for a frame is how
"correlated" is expressed (fog driving both a lidar and a camera channel), as DESIGN.md says. Schedules know nothing about
models, and the severity is never shown to the model under test (context.md section 6).

The ground-truth timeline a schedule defines (onset, peak, offset) is what failure lead time and recovery time are measured
against (corruption/metrics.py).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Episode:
    """One failure: severity 0 until `onset`, a linear rise to `peak` over `rise` seconds, `hold` seconds at `peak`, a linear
    fall over `fall` seconds, then 0 again (the sensor is back). All times in seconds."""
    onset: float
    rise: float
    hold: float
    fall: float
    peak: float = 1.0

    def __post_init__(self):
        if min(self.onset, self.rise, self.hold, self.fall) < 0:
            raise ValueError("episode times must be >= 0")
        if not 0.0 < self.peak <= 1.0:
            raise ValueError("peak must be in (0, 1]")

    @property
    def peak_start(self) -> float:
        return self.onset + self.rise

    @property
    def offset(self) -> float:
        """The time the severity is back to 0: the 'sensor returns' instant recovery time is measured from."""
        return self.onset + self.rise + self.hold + self.fall

    def severity(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        up = np.clip((t - self.onset) / self.rise, 0.0, 1.0) if self.rise > 0 else (t >= self.onset).astype(float)
        end_hold = self.onset + self.rise + self.hold
        down = np.clip((self.offset - t) / self.fall, 0.0, 1.0) if self.fall > 0 else (t < end_hold).astype(float)
        sev = self.peak * np.minimum(up, down)
        sev = np.where(t >= self.offset, 0.0, sev)
        return np.clip(sev, 0.0, 1.0)


def sample(episode: Episode, times) -> np.ndarray:
    """Severity at each labelled-frame time of a sequence; asserts the result is a valid severity."""
    sev = episode.severity(times)
    assert np.all((sev >= 0.0) & (sev <= 1.0))
    return sev
