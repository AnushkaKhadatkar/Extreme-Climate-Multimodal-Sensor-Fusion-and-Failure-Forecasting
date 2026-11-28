"""Graded (dose-response) versions of the sensor failures in eval_corruptions.py, for the reliability-tracking check.

    M1_EVAL_CORRUPTION=eval_severity:cam_blur M1_SEVERITY=0.5  python openpcdet_entry.py test ...

Same hook as eval_corruptions.py (rgfusion/register.py): fn(data_dict, rng) -> data_dict on every TEST sample,
never in training. The dose is read from the environment variable M1_SEVERITY, a float in [0, 1]. Severity 0 returns
the sample UNTOUCHED (so a severity-0 run must reproduce the clean evaluation exactly; tests/test_eval_severity.py
and the run script check it). Severity 1 is the strongest dose of that channel:

    cam_blur       Gaussian blur, sigma = 25 * s pixels (s = 1 is eval_corruptions.cam_blur)
    cam_dark       brightness x (1 - 0.95 * s)          (s = 1 is x 0.05; eval_corruptions.cam_dark is x 0.1)
    cam_haze       contrast 1 - 0.6 * s, offset 0.5 * s (s = 1 is eval_corruptions.cam_haze: img * 0.4 + 0.5)
    cam_occlusion  grey patch over a fraction 0.8 * s of the image (random position, seeded by frame id)
    lidar_sparse   keep fraction 0.02 ** s of the points (s = 0.5 keeps 14%, s = 1 keeps 2%)
    lidar_fog      Hahner's LiDAR_fog_sim through corruption/fog.py; s indexes its 13 shipped LUT alphas (0.005-0.2),
                   so s = 0.5 is alpha 0.06, near real dense fog on the baseline (corruption/DESIGN.md section 9).
                   Lidar only: the camera is not fogged (no camera fog channel exists yet).

All of these are SYNTHETIC (the fog channel is a physical simulation of lidar fog only). Any result must say so.
"""

import os

import cv2
import numpy as np

from rgfusion.modality_dropout import _drop_camera, _drop_lidar

CHANNELS = ["cam_blur", "cam_dark", "cam_haze", "cam_occlusion", "lidar_sparse", "lidar_fog"]


def severity() -> float:
    s = float(os.environ["M1_SEVERITY"])  # fail loudly if the caller forgot to set it
    if not 0.0 <= s <= 1.0:
        raise ValueError(f"M1_SEVERITY must be in [0, 1], got {s}")
    return s


def cam_blur(data_dict, rng):
    s = severity()
    if s > 0 and "images" in data_dict:
        img = np.ascontiguousarray(data_dict["images"], dtype=np.float32)
        data_dict["images"] = cv2.GaussianBlur(img, (0, 0), sigmaX=25.0 * s)
    return data_dict


def cam_dark(data_dict, rng):
    s = severity()
    if s > 0 and "images" in data_dict:
        data_dict["images"] = (data_dict["images"] * (1.0 - 0.95 * s)).astype(data_dict["images"].dtype)
    return data_dict


def cam_haze(data_dict, rng):
    s = severity()
    if s > 0 and "images" in data_dict:
        out = data_dict["images"] * (1.0 - 0.6 * s) + 0.5 * s
        data_dict["images"] = np.clip(out, 0.0, 1.0).astype(data_dict["images"].dtype)
    return data_dict


def cam_occlusion(data_dict, rng):
    s = severity()
    if s > 0 and "images" in data_dict:
        f = 0.8 * s
        data_dict["images"], _ = _drop_camera(data_dict["images"], "mask", {"MASK_FRACTION": [f, f]}, rng)
    return data_dict


def lidar_sparse(data_dict, rng):
    s = severity()
    if s > 0:
        data_dict["points"], _ = _drop_lidar(data_dict["points"], "sparse", {"SPARSE_KEEP": 0.02 ** s}, rng)
    return data_dict


def lidar_fog(data_dict, rng):
    s = severity()
    if s > 0:
        from corruption import fog  # needs the repo root on PYTHONPATH (run_reliability_tracking.sh sets it)
        data_dict = fog.apply(data_dict, s, rng)
    return data_dict
