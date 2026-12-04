# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Fit timing on measured Polar setup breaths replayed at different speeds and with pauses."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_timing_repeatability import benchmark
from polar_repeat_setup import two_cycle_scale
from polar_setup_tempo import METHODS, PARENT, tempo_fits
from polar_stage_centers import StageCenterTracker, components
from reconstruct_pilot_feedback import ROOT
from test_stage_centers import fixture
from threadpoolctl import threadpool_limits


def readouts(packet, xyz, setup, clock, rest_period, cue_start):
    stage = StageCenterTracker.fit(packet, xyz, setup, clock, rest_period, cue_start)
    points, history = components(stage, packet, xyz, clock)
    cued = (clock >= cue_start) & (clock < cue_start + 20)
    expected = 0.25 * np.sin(0.2 * np.pi * (clock[cued] - cue_start))
    taps = tempo_fits(points[cued], expected, stage.direction)
    np.testing.assert_allclose(taps[PARENT], stage.coefficients, rtol=0, atol=1e-10)
    direct = points @ stage.direction
    result = {}
    for name, coefficients in taps.items():
        raw = direct + history @ coefficients
        gain, midpoint = two_cycle_scale(raw[cued], expected)
        if gain is None or gain <= 0:
            raise ValueError("Polar setup did not give a positive gain")
        result[name] = np.where(
            clock >= cue_start + 20, 0.5 + gain * (raw - midpoint), np.nan
        )
    return result


def commanded_readouts(times, angles):
    """Replace only the post-setup packet angles with the known movement."""
    packet, xyz, anchors, clock, rest, start = fixture()
    after = packet >= start + 20
    q = np.interp(packet[after] - start, times, angles)
    xyz[after] = np.column_stack((np.sin(q), np.zeros_like(q), np.cos(q)))
    return clock - start, readouts(packet, xyz, anchors, clock, rest, start)


def hold_levels(clock, waves, starts):
    report = {}
    for name, wave in waves.items():
        report[name] = {}
        for label, start in starts:
            late = wave[(clock >= start + 3) & (clock < start + 4)]
            report[name][label] = {
                "last_level": float(late[-1]),
                "last_second_spread": float(np.ptp(late)),
            }
    return report


def simulated():
    """Evaluate the fitted models on four-second holds and irregular changes in angle."""
    clock, waves = commanded_readouts(
        [20, 22, 26, 29, 33, 36, 40, 41, 45, 46, 50, 52, 56, 61],
        [0, 0.12, 0.12, -0.12, -0.12, 0, 0, 0.007, 0.007, -0.007, -0.007, 0, 0, 0],
    )
    starts = (
        ("high", 22),
        ("low", 29),
        ("middle", 36),
        ("small_up", 41),
        ("small_down", 46),
    )
    return hold_levels(clock, waves, starts)


def simulated_box():
    """Hold the same upper and lower angles for four seconds at three chosen ramp speeds."""
    result = {}
    for ramp in (2, 4, 6):
        high = 20 + ramp
        low = high + 4 + ramp
        clock, waves = commanded_readouts(
            [20, high, high + 4, low, low + 4],
            [-0.095, 0.095, 0.095, -0.095, -0.095],
        )
        result[ramp] = hold_levels(clock, waves, (("high", high), ("low", low)))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        result = benchmark(args.data, args.replay, readouts, METHODS)
        result["simulated"] = simulated()
        result["box_ramp_seconds"] = simulated_box()
        print(json.dumps(result, indent=2, allow_nan=False))
