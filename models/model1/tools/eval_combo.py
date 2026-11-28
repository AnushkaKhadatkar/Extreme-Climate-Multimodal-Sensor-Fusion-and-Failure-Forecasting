"""Two sensors degraded at once: one lidar and one camera channel of eval_severity.py on the same frame.

    M1_EVAL_CORRUPTION=eval_combo:combo M1_COMBO=lidar_fog+cam_blur M1_SEVERITY=0.5  python openpcdet_entry.py test ...

Both channels run at the same severity (M1_SEVERITY). Each gets its own copy of the frame's random generator in its
untouched state, so each sensor receives exactly the corruption it receives when that channel is run alone, and a combined
condition is the composition of the two single-sensor ones (tests/test_eval_combo.py). SYNTHETIC failures, as in
eval_severity.py; only the lidar fog is a physical simulation.
"""

import copy
import os

import eval_severity as es


def parts(spec: str | None = None) -> list:
    """'lidar_fog+cam_blur' -> ['lidar_fog', 'cam_blur']; exactly one lidar and one camera channel, or it raises."""
    names = (spec if spec is not None else os.environ["M1_COMBO"]).split("+")
    if len(names) != 2 or any(n not in es.CHANNELS for n in names) \
            or sorted(n.split("_")[0] for n in names) != ["cam", "lidar"]:
        raise ValueError(f"M1_COMBO must be one lidar and one camera channel of {es.CHANNELS}, got {names}")
    return names


def combo(data_dict, rng):
    for name in parts():
        data_dict = getattr(es, name)(data_dict, copy.deepcopy(rng))
    return data_dict
