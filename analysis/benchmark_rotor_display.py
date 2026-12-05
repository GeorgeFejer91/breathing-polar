# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "pandas==3.0.1", "PySide6==6.11.1"]
# ///
"""Measure rendered dot motion for small simulated adjustments near full drum travel."""

import json

import numpy as np
from benchmark_linkage_packets import replay_packets
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    DISPLAY_HZ,
    FULL_HOLDS_S,
    PROFILE_S,
    RATE,
    REPEATS,
    inputs,
)
from polar_control_display import METER_BOTTOM, METER_TOP, DisplayScale, paint_meter
from polar_voluntary_tracker import ThreeLevelCalibration
from PySide6.QtGui import QGuiApplication, QImage

SCALES = {
    "old clipped": DisplayScale(-1, 2, 0.25),
    "default compressed": DisplayScale(-1, 2, 0.25, "compressed"),
    "wide drum": DisplayScale(-2.25, 3.25, 0.25, "compressed", 0.25),
}
SIZES = ((760, 680), (420, 400))


def dot_row(image, scale, level):
    frame = scale.frame(float(level), 0, 0)
    paint_meter(image, scale, frame)
    color = "#ffc176" if frame.clipped or frame.compressed else "#7ae3c8"
    h = image.height()
    x = round(0.46 * image.width()) + 4
    radius = max(7, round(h * 0.019))
    rows = [
        y
        for y in range(int(METER_TOP * h) - radius, int(METER_BOTTOM * h) + radius + 1)
        if image.pixelColor(x, y).name() == color
    ]
    if not rows:
        raise ValueError("Rendered frame has no feedback dot")
    return (rows[0] + rows[-1]) / 2


def report():
    time = np.arange(PROFILE_S[-1] * DISPLAY_HZ) / DISPLAY_HZ
    late = [
        (time >= end - 1) & (time < end)
        for _, end in (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    ]
    settled = []
    for seed in range(REPEATS):
        anchors, device, receipt, packets = inputs(45, True, seed)
        calibration = ThreeLevelCalibration.fit(*anchors, rotor_axis=True)
        levels = replay_packets(
            calibration, RATE, device, receipt, packets, time, modes=("last 30 ms",)
        )[:, 0]
        settled.append([np.median(levels[mask]) for mask in late])
    if not np.isfinite(settled).all():
        raise ValueError("A simulated hold lacked a complete final second")

    readouts = {}
    for width, height in SIZES:
        image = QImage(width, height, QImage.Format.Format_RGB32)
        by_scale = {}
        for name, scale in SCALES.items():
            rows = np.array(
                [[dot_row(image, scale, level) for level in hold] for hold in settled]
            )
            signed_steps = (rows[:, 2:] - rows[:, :2]) * [1, -1]
            by_scale[name] = {
                "median_step_px_high_low": np.median(signed_steps, axis=0).tolist(),
                "minimum_step_px_high_low": np.min(signed_steps, axis=0).tolist(),
            }
        readouts[f"{width}x{height}"] = by_scale
    return {
        "synthetic_repeats": REPEATS,
        "hold_endpoints_mm": [20, -20],
        "adjustment_mm": 0.48,
        "rendered_logical_pixels": readouts,
    }


if __name__ == "__main__":
    app = QGuiApplication(["benchmark", "-platform", "offscreen"])
    print(json.dumps(report(), indent=2, allow_nan=False))
