# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.4",
#     "scikit-learn==1.8.0", "scipy==1.17.0", "threadpoolctl==3.6.0",
# ]
# ///
"""Compare packet averaging conditioned on recent Polar motion and noise."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from benchmark_linkage_packets import depth_trials
from benchmark_packet_endpoint import (
    confirmed_packet_indices,
    pilot_scores,
    reversal_bench,
    tape_scores,
)
from polar_packet_readout import SHORT_AVERAGE_S
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

LONG_WINDOWS = (60, 120)
KNEES = (0.005, 0.02)
ADAPTIVE = (
    *(f"adaptive {ms} ms, knee {knee:g}" for ms in LONG_WINDOWS for knee in KNEES),
    *(f"adaptive {ms} ms, noise" for ms in LONG_WINDOWS),
    *(f"adaptive {ms} ms, previous packet" for ms in LONG_WINDOWS),
)
NAMES = ("mean 30 ms", *(f"mean {ms} ms" for ms in LONG_WINDOWS), *ADAPTIVE)


def signed_motion(blocks):
    """Keep the smaller signed movement when both short steps agree."""
    first, second = np.diff(blocks, axis=-1).T
    agrees = (first * second) > 0
    return np.where(agrees, np.sign(second) * np.minimum(abs(first), abs(second)), 0)


def blend(short, long, motion, knee):
    weight = abs(motion) / (abs(motion) + knee)
    return long + weight * (short - long)


def packet_levels(calibration, rate, sensor, xyz):
    rows = round(SHORT_AVERAGE_S * rate)
    tail = xyz[:, -4 * rows :]
    blocks = calibration.levels(tail.reshape(-1, 4, rows, 3).mean(axis=2))
    motion = signed_motion(blocks[:, -3:])
    short = blocks[:, -1]
    means = {
        ms: calibration.levels(tail[:, -rows * (ms // 30) :].mean(axis=1))
        for ms in LONG_WINDOWS
    }

    # Second differences remove constant drift. Convert their median absolute
    # value to a scale in the units of consecutive 30 ms mean differences.
    native = calibration.levels(tail)
    curvature = np.median(abs(np.diff(native, n=2, axis=1)), axis=1)
    standard_error = curvature * np.sqrt(2 / (6 * rows)) / 0.67448975
    noise_knee = np.maximum(KNEES[0], 2 * standard_error)

    nominal_s = xyz.shape[1] / rate
    interval_s = np.diff(sensor) / 1e9
    contiguous = abs(interval_s - nominal_s) <= max(2 / rate, nominal_s * 0.1)
    recent = np.r_[0.0, np.where(contiguous, np.diff(means[60]), 0.0)]
    cross = np.where(motion * recent > 0, np.minimum(abs(motion), abs(recent)), 0)
    return {
        "mean 30 ms": short,
        **{f"mean {ms} ms": long for ms, long in means.items()},
        **{
            f"adaptive {ms} ms, knee {knee:g}": blend(short, long, motion, knee)
            for ms, long in means.items()
            for knee in KNEES
        },
        **{
            f"adaptive {ms} ms, noise": blend(short, long, motion, noise_knee)
            for ms, long in means.items()
        },
        **{
            f"adaptive {ms} ms, previous packet": blend(short, long, cross, KNEES[0])
            for ms, long in means.items()
        },
    }


def adaptive_trace(calibration, rate, sensor, receipts, xyz, times):
    latest = confirmed_packet_indices(rate, sensor, receipts, xyz, times)
    available = latest >= 0
    result = {name: np.full(len(times), np.nan) for name in NAMES}
    if available.any():
        for name, levels in packet_levels(calibration, rate, sensor, xyz).items():
            result[name][available] = levels[latest[available]]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tapes", type=Path, required=True)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        result = {
            "recorded_pilots_against_vernier": pilot_scores(
                args.data, args.replay, tracer=adaptive_trace, names=NAMES
            ),
            "simulated_reversals": reversal_bench(tracer=adaptive_trace),
            "tapes_against_airflow": depth_trials(
                args.tapes, compare_method=partial(tape_scores, tracer=adaptive_trace)
            ),
        }
    print(json.dumps(result, indent=2, allow_nan=False))
