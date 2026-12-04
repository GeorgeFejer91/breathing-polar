# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Fit timing on measured Polar setup breaths replayed at different speeds and with pauses."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_motion_agreement import METRICS
from benchmark_timing_repeatability import benchmark
from benchmark_polar_only import spans
from polar_repeat_setup import HZ, two_cycle_scale
from polar_setup_tempo import METHODS, PARENT, tempo_fits
from polar_stage_centers import PauseSetupTracker, StageCenterTracker, components
from reconstruct_pilot_feedback import ROOT
from test_stage_centers import fixture
from threadpoolctl import threadpool_limits


PAUSE = "pause-trained, original scale"
MID = "measured middle, original outer slope"
EXTEND = "measured middle, extend each slope"
SHIFT = "measured middle, one slope"
SCALINGS = (PAUSE, MID, EXTEND, SHIFT)
HEIGHT_METRICS = (
    *METRICS,
    "upper_mae_at_vernier_peak",
    "lower_mae_at_vernier_trough",
    "peak_bias",
    "trough_bias",
)
WIDTHS = (1, 3, 5, 9)
FILTERS = tuple(f"{name}-{width}" for name in ("usual", "pause") for width in WIDTHS)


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


def level_maps(raw, measured, instructed, gain, center):
    """Keep strictly increasing linear tails. A poorly separated middle adds no anchor."""
    origin = 0.5 + gain * (raw - center)
    segments = np.diff(measured)
    if not np.all(np.isfinite(segments)) or np.min(segments) <= 0.1 * np.ptp(measured):
        return {name: origin for name in SCALINGS}
    slopes = np.diff(instructed) / segments
    interior = np.interp(raw, measured, instructed)
    below = np.minimum(raw - measured[0], 0)
    above = np.maximum(raw - measured[2], 0)
    return {
        PAUSE: origin,
        MID: interior + gain * (below + above),
        EXTEND: interior + slopes[0] * below + slopes[1] * above,
        SHIFT: instructed[1] + gain * (raw - measured[1]),
    }


def scale_readouts(packet, xyz, setup, clock, rest_period, cue_start):
    """Add the wearer's measured setup median between the existing two height anchors."""
    stage = PauseSetupTracker.fit(packet, xyz, setup, clock, rest_period, cue_start)
    points, history = components(stage, packet, xyz, clock)
    raw = points @ stage.direction + history @ stage.pause_taps
    cued = (clock >= cue_start) & (clock < cue_start + 20)
    target = 0.5 + 0.25 * np.sin(0.2 * np.pi * (clock[cued] - cue_start))

    def landmarks(samples):
        return np.quantile(samples.reshape(2, 10 * HZ), (0.1, 0.5, 0.9), axis=1).mean(
            axis=1
        )

    scales = level_maps(
        raw,
        landmarks(raw[cued]),
        landmarks(target),
        stage.pause_gain,
        stage.pause_center,
    )
    return {
        name: np.where(clock >= cue_start + 20, wave, np.nan)
        for name, wave in scales.items()
    }


def filtered_readouts(packet, xyz, setup, clock, rest_period, cue_start):
    """Smooth only the finite timing correction, leaving direct tilt and the setup gains fixed."""
    stage = PauseSetupTracker.fit(packet, xyz, setup, clock, rest_period, cue_start)
    points, history = components(stage, packet, xyz, clock)
    direct = points @ stage.direction
    result = {}
    for label, taps, gain, center in (
        ("usual", stage.coefficients, stage.gain, stage.cue_center),
        ("pause", stage.pause_taps, stage.pause_gain, stage.pause_center),
    ):
        motion = history @ taps
        for width in WIDTHS:
            mean = np.full_like(motion, np.nan)
            for segment in spans(np.isfinite(motion)):
                x = motion[segment]
                count = np.minimum(np.arange(1, len(x) + 1), width)
                mean[segment] = np.convolve(x, np.ones(width))[: len(x)] / count
            result[f"{label}-{width}"] = np.where(
                clock >= cue_start + 20, 0.5 + gain * (direct + mean - center), np.nan
            )
    return result


def commanded_readouts(times, angles, estimator=readouts):
    """Replace only the post-setup packet angles with the known movement."""
    packet, xyz, anchors, clock, rest, start = fixture()
    after = packet >= start + 20
    q = np.interp(packet[after] - start, times, angles)
    xyz[after] = np.column_stack((np.sin(q), np.zeros_like(q), np.cos(q)))
    return clock - start, estimator(packet, xyz, anchors, clock, rest, start)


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


def simulated(estimator=readouts):
    """Evaluate the fitted models on four-second holds and irregular changes in angle."""
    clock, waves = commanded_readouts(
        [20, 22, 26, 29, 33, 36, 40, 41, 45, 46, 50, 52, 56, 61],
        [0, 0.12, 0.12, -0.12, -0.12, 0, 0, 0.007, 0.007, -0.007, -0.007, 0, 0, 0],
        estimator,
    )
    starts = (
        ("high", 22),
        ("low", 29),
        ("middle", 36),
        ("small_up", 41),
        ("small_down", 46),
    )
    return hold_levels(clock, waves, starts)


def simulated_box(estimator=readouts):
    """Hold the same upper and lower angles for four seconds at three chosen ramp speeds."""
    result = {}
    for ramp in (2, 4, 6):
        high = 20 + ramp
        low = high + 4 + ramp
        clock, waves = commanded_readouts(
            [20, high, high + 4, low, low + 4],
            [-0.095, 0.095, 0.095, -0.095, -0.095],
            estimator,
        )
        result[ramp] = hold_levels(clock, waves, (("high", high), ("low", low)))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--compare-level-scale",
        action="store_true",
        help="Compare fixed two- and three-anchor setup scales after pause training",
    )
    group.add_argument(
        "--smooth-correction",
        action="store_true",
        help="Test trailing means of the timing correction alone",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        estimator, names = (
            (scale_readouts, SCALINGS)
            if args.compare_level_scale
            else (readouts, METHODS)
        )
        if args.smooth_correction:
            estimator, names = filtered_readouts, FILTERS
        result = benchmark(
            args.data, args.replay, estimator, names, metrics=HEIGHT_METRICS
        )
        result["simulated"] = simulated(estimator)
        result["box_ramp_seconds"] = simulated_box(estimator)
        print(json.dumps(result, indent=2, allow_nan=False))
