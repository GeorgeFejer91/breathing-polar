# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "pandas==3.0.1"]
# ///
"""Compare live Polar drum readouts when the shaft is inclined away from horizontal."""

import json

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_linkage_packets import NS, replay_packets
from benchmark_straight_back_packets import delivery_clock
from check_polar_linkage import level_to_mm
from polar_voluntary_tracker import ThreeLevelCalibration

RATE = 200
DISPLAY_HZ = 50
PACKET_ROWS = 36
SETUP_TRAVEL = np.array([-4, 0, 4])
PROFILE_S = [0, 2, 6, 10, 10.5, 14.5, 18.5, 22.5, 23, 27, 30]
PROFILE_MM = [0, 0, 20, 20, 19.52, 19.52, -20, -20, -19.52, -19.52, 0]
FULL_HOLDS_S = ((6, 10), (18.5, 22.5))
ADJUSTED_HOLDS_S = ((10.5, 14.5), (23, 27))
INCLINATIONS_DEG = (0, 15, 30, 45, 60)
NOISE_MG = 2
REPEATS = 12


def gravity(travel, pitch):
    angle = np.asarray(travel) / ROTOR_RADIUS_MM
    pitch = np.deg2rad(np.broadcast_to(pitch, angle.shape))
    return 1000 * np.column_stack(
        (
            np.cos(pitch) * np.cos(angle),
            np.cos(pitch) * np.sin(angle),
            np.sin(pitch),
        )
    )


def positions(time):
    return np.interp(time, PROFILE_S, PROFILE_MM)


def inputs(pitch, changing, seed):
    rng = np.random.default_rng(seed)
    frame, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    frame[:, -1] *= np.linalg.det(frame)

    def samples(travel, inclination):
        axes = gravity(travel, inclination) @ frame
        return np.rint(axes + rng.normal(0, NOISE_MG, axes.shape))

    anchors = [samples(np.full(RATE, travel), pitch) for travel in SETUP_TRAVEL]
    native = np.arange(PROFILE_S[-1] * RATE) / RATE
    inclination = pitch + 12 * np.sin(2 * np.pi * 0.17 * native) if changing else pitch
    rows = samples(positions(native), inclination)
    phase = (seed % 3) * PACKET_ROWS // 3
    ends = np.arange(phase + PACKET_ROWS - 1, len(native), PACKET_ROWS)
    timestamps = ends * NS // RATE
    keep, receipt = delivery_clock(timestamps, "jitter", None)
    packets = rows[ends[keep, None] + np.arange(1 - PACKET_ROWS, 1)]
    return anchors, timestamps[keep] + NS, receipt, packets


def score(time, estimated):
    expected = positions(time)
    late = [
        (time >= end - 1) & (time < end)
        for _, end in (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    ]
    settled = np.array([np.median(estimated[mask]) for mask in late])
    if not np.isfinite(settled).all():
        raise ValueError("A modeled hold lacked a complete final second")
    step = (settled[2:] - settled[:2]) * [-1, 1]
    steady = np.logical_or.reduce(
        [(time >= start + 1) & (time < end) for start, end in FULL_HOLDS_S]
    )
    by_hold = [
        np.ptp(estimated[(time >= start + 1) & (time < end)])
        for start, end in FULL_HOLDS_S
    ]
    if not np.isfinite(estimated[steady]).all():
        raise ValueError("A modeled hold had missing samples")
    return {
        "waveform_r": float(
            np.corrcoef(estimated[time >= 1], expected[time >= 1])[0, 1]
        ),
        "worst_settled_endpoint_error_mm": float(np.max(abs(settled[:2] - [20, -20]))),
        "endpoint_hold_p95_absolute_error_mm": float(
            np.quantile(abs(estimated[steady] - expected[steady]), 0.95)
        ),
        "worst_endpoint_hold_range_mm": float(max(by_hold)),
        "minimum_retained_reversal_mm": float(min(step)),
    }


def compare(pitch, changing):
    time = np.arange(PROFILE_S[-1] * DISPLAY_HZ) / DISPLAY_HZ
    scores = {"legacy": [], "fitted rotor axis": []}
    for seed in range(REPEATS):
        anchors, device, receipt, packets = inputs(pitch, changing, seed)
        for name, rotor_axis in (("legacy", False), ("fitted rotor axis", True)):
            calibration = ThreeLevelCalibration.fit(*anchors, rotor_axis=rotor_axis)
            estimate = replay_packets(
                calibration, RATE, device, receipt, packets, time, modes=("last 30 ms",)
            )[:, 0]
            scores[name].append(score(time, level_to_mm(estimate, SETUP_TRAVEL)))
    return {
        name: {key: float(np.median([row[key] for row in rows])) for key in rows[0]}
        for name, rows in scores.items()
    }


def report():
    return {
        "setup_mm": SETUP_TRAVEL.tolist(),
        "gravity_noise_mg_per_axis": NOISE_MG,
        "repeats_per_condition": REPEATS,
        "constant_inclination": {
            str(pitch): compare(pitch, False) for pitch in INCLINATIONS_DEG
        },
        "inclination_varying_by_12_degrees": {
            str(pitch): compare(pitch, True) for pitch in (30, 45)
        },
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
