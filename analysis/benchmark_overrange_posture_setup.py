# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Test Polar-only checks of breath gain beyond the posture calibration marks."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from benchmark_calibration_mark_duration import SCENARIO, sampled_pose
from benchmark_robust_posture_setup import simulated_setup, unpack_setup_marks
from benchmark_setup_packet_coverage import pilot_packet_clock
from benchmark_voluntary_anchors import posture_range_samples, stream_replay
from polar_depth_posture import PostureAnchorTable, fit_two_lean_sizes, tilt_coordinates
from polar_voluntary_tracker import (
    ANGLE_SEPARATION,
    POSTURE_NOISE_GAIN,
    CausalReadout,
    anchor_rows,
    quieter_anchor_window,
)
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

MIN_PROBE_CHANGE = 0.1


@dataclass(frozen=True)
class OverrangeReadout:
    table: PostureAnchorTable
    tails: tuple

    def levels(self, xyz):
        baseline = self.table.levels(xyz)
        _, side = tilt_coordinates(self.table.calibration, xyz)
        output = baseline
        for edge, tail in enumerate(self.tails):
            if tail is None:
                continue
            beyond = baseline < edge if edge == 0 else baseline > edge
            gain = np.interp(side, *tail)
            output = np.where(beyond, edge + gain * (baseline - edge), output)
        return output

    def level(self, xyz):
        return float(self.levels(xyz))


def probe_values(table, captures, edge):
    sign = -1 if edge == 0 else 1
    levels, sides = [], []
    for capture in captures:
        rows = anchor_rows(capture)
        levels.append(sign * (table.levels(rows) - edge))
        sides.append(float(np.median(tilt_coordinates(table.calibration, rows)[1])))
    medians = np.array([np.median(level) for level in levels])
    if np.min(medians) < MIN_PROBE_CHANGE or np.min(np.diff(sides)) < ANGLE_SEPARATION:
        return None
    upright = np.quantile(levels[1], (0.25, 0.75))
    return sides, medians, float(np.ptp(upright) / 2)


def fit_overrange_checks(table, fit_probes, repeat_probes, *, read_probes=probe_values):
    """Keep each adjusted tail only when fresh probes agree with the upright reach."""
    tails = []
    for edge, (fit, repeat) in enumerate(zip(fit_probes, repeat_probes, strict=True)):
        training = read_probes(table, fit, edge)
        check = read_probes(table, repeat, edge)
        if training is None or check is None:
            tails.append(None)
            continue
        sides, extent, _ = training
        gains = np.clip(extent[1] / extent, 1 / POSTURE_NOISE_GAIN, POSTURE_NOISE_GAIN)
        observed_sides, observed, tolerance = check
        before = np.abs(observed - observed[1])[[0, 2]]
        corrected = observed * np.interp(observed_sides, sides, gains)
        after = np.abs(corrected - observed[1])[[0, 2]]
        improves = after.max() < before.max() - 1e-8 and np.all(
            after <= before + tolerance + 1e-8
        )
        tails.append((sides, gains) if improves else None)
    return OverrangeReadout(table, tuple(tails)), tuple(
        tail is not None for tail in tails
    )


def simulate_posture(level, side, changing_gain, jitter=0, side_jitter=0):
    edge = np.clip(level, 0, 1)
    relative_side = np.clip(np.asarray(side) / 0.05, -1, 1)
    scale = np.where(edge == 0, 1 + 0.38 * relative_side, 1 - 0.25 * relative_side)
    effective = edge + (level - edge) * scale if changing_gain else level
    return posture_range_samples(effective, side, SCENARIO, jitter, side_jitter)


def simulated_probes(clock, condition, rng):
    changing_gain = condition in ("changing_tail_gain", "wrong_repeat")
    sweeps = []
    for repeat, leans in enumerate(((-0.047, 0, 0.047), (-0.043, 0, 0.052))):
        probes = []
        for endpoint in (-0.26, 1.26):
            captures = []
            for side in leans:
                actual_level = endpoint + rng.normal(0, 0.005)
                # The wearer repeats a posture-linked depth difference in both sweeps.
                if condition == "repeated_depth_mismatch" and side != 0:
                    actual_level += 0.125 * np.sign(side)
                offset = (
                    -0.012
                    if condition == "wrong_repeat"
                    and repeat
                    and side < 0
                    and endpoint < 0
                    else 0
                )
                t, arrival, dx, dy = sampled_pose(clock, offset, rng)
                xyz = simulate_posture(actual_level, side, changing_gain, dx, dy)
                rows, _ = quieter_anchor_window(xyz, t, arrival, 0, 1.5)
                captures.append(rows)
            probes.append(captures)
        sweeps.append(probes)
    return sweeps


def score_readouts(
    readouts, changing_gain, *, lean_angles=(-0.045, 0.045), jitter=0, side_jitter=0
):
    rate = 100
    heights = np.tile([-0.44, -0.20, 0.5, 1.20, 1.44], 2)
    sides = np.repeat(lean_angles, 5)
    starts = np.arange(len(heights)) * 6
    holds = np.column_stack((starts, starts + 4)).ravel()
    ticks = np.arange(0, len(heights) * 6, 0.1)
    arrivals = np.arange(0, ticks[-1] + 0.3, 0.3)
    times = arrivals[:, None] + np.arange(-29, 1) / rate
    levels = np.interp(times, holds, np.repeat(heights, 2))
    positions = np.interp(times, holds, np.repeat(sides, 2))
    xyz = simulate_posture(levels, positions, changing_gain, jitter, side_jitter)
    truth = np.interp(ticks, holds, np.repeat(heights, 2))
    steady = (ticks[:, None] - starts >= 1) & (ticks[:, None] - starts < 4)
    scores = {}
    for key, model in readouts.items():
        signal = stream_replay(
            CausalReadout(model, rate), arrivals, times, xyz, ticks, 0
        )
        held = np.array([np.mean(signal[mask]) for mask in steady.T])
        errors = np.abs(held - heights)
        gains = (held[[1, 4, 6, 9]] - held[[0, 3, 5, 8]]) / 0.24
        scores[key] = {
            "signed_r": float(np.corrcoef(truth, signal)[0, 1]),
            "low_hold_mae": float(errors[heights < 0].mean()),
            "high_hold_mae": float(errors[heights > 1].mean()),
            "min_beyond_setup_gain": float(gains.min()),
        }
    return scores


def median_scores(runs, names=("existing", "checked")):
    return (
        {
            name: {
                metric: float(np.median([run[name][metric] for run in runs]))
                for metric in (
                    "signed_r",
                    "low_hold_mae",
                    "high_hold_mae",
                    "min_beyond_setup_gain",
                )
            }
            for name in names
        }
        if runs
        else {}
    )


def two_pilot_clocks(data):
    clocks = []
    for meta in sorted((data / "xdf-csv").glob("*/metadata.json")):
        stamps, _, rate = read_recording(meta.parent)["Accelerometer"]
        clocks.append(pilot_packet_clock(stamps, rate))
    if len(clocks) != 2:
        raise ValueError("Expected both archived pilot exports")
    return clocks


def report(data):
    clocks = two_pilot_clocks(data)
    setups = 48
    results = {}
    for condition in (
        "ordinary_tail",
        "changing_tail_gain",
        "wrong_repeat",
        "repeated_depth_mismatch",
    ):
        rng = np.random.default_rng(5351)
        runs = []
        for index in range(setups):
            clock = clocks[index % len(clocks)]
            marks = simulated_setup(clock, "fit_sweep", rng)
            models, choice = fit_two_lean_sizes(
                *unpack_setup_marks(marks), robust_fallback=True
            )
            fit, repeat = simulated_probes(clock, condition, rng)
            table = models[choice["selected"]]
            eligible = choice["selected"] == "two_lean_sizes"
            checked, accepted = (
                fit_overrange_checks(table, fit, repeat)
                if eligible
                else (table, (False, False))
            )
            scores = score_readouts(
                {"existing": table, "checked": checked},
                condition in ("changing_tail_gain", "wrong_repeat"),
            )
            runs.append({"eligible": eligible, "accepted": accepted, **scores})
        eligible_runs = [run for run in runs if run["eligible"]]
        results[condition] = {
            "qualified_setup_tables": len(eligible_runs),
            "accepted_low": sum(run["accepted"][0] for run in runs),
            "accepted_high": sum(run["accepted"][1] for run in runs),
            "medians": median_scores(runs),
            "medians_on_qualified_tables": median_scores(eligible_runs),
            "runs": runs,
        }
    return {"simulated_setups_per_condition": setups, "conditions": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
