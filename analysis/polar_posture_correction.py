"""Frozen chest-only posture correction on the live 10 Hz Polar clock."""

import numpy as np
from polar_repeat_setup import HZ, unit
from polar_signal_processing import ema

POSTURE_MODE = "posture_correction"
POSTURE_CHANNELS = ("polar_posture_half", "polar_posture_full")
POSTURE_MODEL = "emowear-back-reference-v1"
# Eight paired EmoWear development wearers, with the original 0.03 penalty.
REPLAY_CHEST_WEIGHTS = (-0.29787089644194981, 0.17109558427491067)
SMOOTH_S = 0.12


def fit_path(setup):
    center = setup.mean(axis=0)
    height = setup[:, 0] - center[0]
    slope = height @ (setup[:, 1:] - center[1:]) / max(height @ height, 1e-12)
    return center, slope


def posture_adjustment(features, slope, weights=REPLAY_CHEST_WEIGHTS):
    """Preserve unit gain on the fitted path and at least 0.25 at fixed auxiliaries."""
    scale = 0.75 / max(0.75, np.abs(weights) @ abs(slope))
    return scale * (features @ weights)


class PostureCorrection:
    """Learn auxiliary orientation during completed Polar gain setup and apply frozen weights."""

    def __init__(self):
        self.filtered = self.axes = None
        self.alpha = -np.expm1(-1 / (SMOOTH_S * HZ))

    def fit(self, readings, raw_level, breath_axis):
        if self.axes is not None:
            raise ValueError("The Polar posture correction is already frozen")
        readings = np.asarray(readings, dtype=float)
        raw_level = np.asarray(raw_level, dtype=float)
        if (
            raw_level.shape != (20 * HZ,)
            or readings.ndim != 2
            or readings.shape[1] != 3
            or len(readings) < len(raw_level)
            or not np.isfinite(readings).all()
            or not np.isfinite(raw_level).all()
            or np.any(np.linalg.norm(readings, axis=1) <= 1e-8)
        ):
            raise ValueError("Posture correction needs two complete Polar gain breaths")

        filtered = ema(readings, SMOOTH_S)
        measured = unit(filtered[-len(raw_level) :])
        gravity = unit(measured.mean(axis=0))
        sideways = np.cross(gravity, unit(breath_axis))
        if np.linalg.norm(sideways) <= 1e-8:
            raise ValueError(
                "Polar setup did not separate the sideways axis from gravity"
            )
        axes = np.column_stack((unit(sideways), gravity))
        low, center, high = np.quantile(measured @ axes, (0.05, 0.50, 0.95), axis=0)
        width = high - low
        if np.any(width <= 1e-8):
            raise ValueError(
                "Polar setup did not resolve both auxiliary orientation ranges"
            )
        path = np.column_stack((raw_level, (measured @ axes - center) / width))
        self.path_center, self.slope = fit_path(path)
        self.axes, self.center, self.width = axes, center, width
        self.filtered = filtered[-1].copy()

    def step(self, reading, raw_level):
        if reading is None:
            self.filtered = None
            return np.nan
        if self.filtered is None:
            self.filtered = np.asarray(reading, dtype=float).copy()
        else:
            self.filtered += self.alpha * (reading - self.filtered)
        auxiliary = (unit(self.filtered) @ self.axes - self.center) / self.width
        expected = self.path_center[1:] + (raw_level - self.path_center[0]) * self.slope
        return float(posture_adjustment(np.tanh(auxiliary - expected), self.slope))

    def parameters(self):
        return {
            "model": POSTURE_MODEL,
            "weights": list(REPLAY_CHEST_WEIGHTS),
            "smoothing_s": SMOOTH_S,
            "auxiliary_axes": self.axes.T.tolist(),
            "auxiliary_center": self.center.tolist(),
            "auxiliary_span": self.width.tolist(),
            "path_center": self.path_center.tolist(),
            "path_slope": self.slope.tolist(),
        }


def check_posture_levels(vibration, half, full):
    """The two branches share coverage and the half branch uses half the adjustment."""
    available = np.isfinite(vibration)
    if (
        not np.array_equal(np.isfinite(half), available)
        or not np.array_equal(np.isfinite(full), available)
        or not np.allclose(
            half[available],
            (vibration[available] + full[available]) / 2,
            atol=1e-9,
            rtol=0,
        )
    ):
        raise ValueError(
            "Posture correction coverage or half-strength output disagrees with vibration feedback"
        )
