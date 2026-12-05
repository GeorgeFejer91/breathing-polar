# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///

"""Test which Polar–Vernier differences can be repaired by timing alone."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import METRICS, read_pilots
from benchmark_packet_band import band_fit
from benchmark_packet_coupling import levels as vibration_levels
from benchmark_polar_correlation import balanced
from benchmark_quiet_levels import PRIMARY, TICKS
from benchmark_quiet_packet_band import minimum_width_trace, quantile_width
from benchmark_state_blend import steady_at_reference
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

BUDGETS = (2, 5, 10)
DELAYS = tuple(range(6))
EDGE = max(BUDGETS)
VIBRATION = 1  # Vibration correction column in benchmark_vibration_lead_only.


def build_levels(streams, timeline, parent, tracker, settings):
    return vibration_levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    )


def nearby_levels(wave, ticks, early, late):
    offsets = np.arange(-early, late + 1)
    index = np.asarray(ticks)[:, None] + offsets
    valid = (index >= 0) & (index < len(wave))
    levels = np.asarray(wave)[np.clip(index, 0, len(wave) - 1)]
    return np.where(valid, levels, np.nan)


def closest_in_order(reference, levels):
    """Minimize fixed-scale squared error over monotone 0-, 1- or 2-tick steps."""
    error = (levels - np.asarray(reference)[:, None]) ** 2
    error = np.where(np.isfinite(error), error, np.inf)
    cost = error[0].copy()
    back = np.full(error.shape, -1, dtype=int)
    row_indices = np.arange(error.shape[1])
    for i, current in enumerate(error[1:], 1):
        # A change in the offset by -1, 0, or 1 advances by 0, 1, or 2 ticks.
        previous = np.vstack((cost, np.r_[np.inf, cost[:-1]], np.r_[cost[1:], np.inf]))
        choice = np.argmin(previous, axis=0)
        cost = current + previous[choice, row_indices]
        back[i] = row_indices + np.array([0, -1, 1])[choice]
    choice = int(np.argmin(cost))
    if not np.isfinite(cost[choice]):
        return None, None
    path = np.full(len(error), choice)
    for i in range(len(error) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    actual = levels[np.arange(len(error)), path]
    return actual, path


def timing_bounds(reference, wave, ticks, budget):
    sides = {"past only": (budget, 0), "past and future": (budget, budget)}
    for label, (early, late) in sides.items():
        candidates = nearby_levels(wave, ticks, early, late)
        lo, hi = np.nanmin(candidates, axis=1), np.nanmax(candidates, axis=1)
        actual, _ = closest_in_order(reference, candidates)
        yield f"{label} {budget / 10:g} s", actual, lo, hi


def measure_wave(reference, wave):
    outcome = vernier_scores(reference, wave[:, None])[0]
    return {
        **{metric: float(outcome[OUTCOMES.index(metric)]) for metric in METRICS},
        "level_mae": float(np.mean(abs(wave - reference))),
    }


def measure(trial, reference, wave, delays):
    ticks = np.arange(EDGE, len(wave) - EDGE)
    y = reference[ticks]
    original = wave[ticks]
    summary = {"recorded timing": measure_wave(y, original)}
    for lag in delays:
        summary[f"fixed delay {lag / 10:g} s"] = measure_wave(y, wave[ticks - lag])
    for budget in BUDGETS:
        for label, estimate, lo, hi in timing_bounds(y, wave, ticks, budget):
            scores = measure_wave(y, estimate)
            maximum, _, _ = band_fit((lo + hi) / 2, y, (hi - lo) / 2)
            if maximum is not None and scores["r"] > maximum + 1e-8:
                raise ValueError(
                    "An ordered timing path exceeded its relaxed correlation limit"
                )
            scores["unrestricted_r_bound"] = maximum
            scores["minimum_fixed_scale_mae"] = float(
                np.mean(abs(np.clip(y, lo, hi) - y))
            )
            summary[label] = scores
    return trial, summary


def choose_delay(training):
    def average(lag, metric):
        return np.mean(
            [metrics[f"fixed delay {lag / 10:g} s"][metric] for _, metrics in training]
        )

    # Protect waveform agreement and levels on the donor's earlier trials.
    error = average(0, "level_rmse")
    admissible = [lag for lag in DELAYS if average(lag, "level_rmse") <= error + 0.01]
    return max(admissible, key=lambda lag: average(lag, "r"))


def measure_quiet(actual, lo, hi, reference):
    mae = float(np.mean(abs(actual - reference)))
    nearest = np.clip(reference, lo, hi)
    optimistically_close = np.mean(abs(nearest - reference)) <= PRIMARY
    optimistically_steady = quantile_width(minimum_width_trace(lo, hi)[0]) <= PRIMARY
    return {
        "score": quantile_width(actual) <= PRIMARY and mae <= PRIMARY,
        "interval_not_ruled_out": optimistically_close and optimistically_steady,
        "interval_pointwise_possible": steady_at_reference(lo, hi, reference, PRIMARY),
        "height_mae": mae,
    }


def quiet_scores(replay, pilots, labels, delays):
    projection = json.loads((replay / "pilot-quiet-windows.json").read_bytes())
    windows = [window for window in projection["windows"] if window["after"] != 9]
    report = {}
    for window in windows:
        pilot = window["pilot"]
        row = next(r for r in pilots[pilot - 1][1] if r["name"] == str(window["after"]))
        wave = row["wave"][:, VIBRATION]
        first = np.searchsorted(row["time"], window["start_s"])
        ticks = first + np.arange(TICKS)
        y = row["belt"][ticks]
        np.testing.assert_allclose(y, window["vernier"], atol=5.1e-5, rtol=0)
        plain = wave[ticks]
        fixed = wave[ticks - delays[pilot]]
        alternatives = {
            "recorded timing": (plain, plain, plain),
            "donor fixed delay": (fixed, fixed, fixed),
            **{
                label: (actual, lo, hi)
                for budget in BUDGETS
                for label, actual, lo, hi in timing_bounds(y, wave, ticks, budget)
                if label in labels
            },
        }
        for key, (actual, lo, hi) in alternatives.items():
            report.setdefault(key, []).append(measure_quiet(actual, lo, hi, y))
    return {
        key: {
            "windows": len(rows),
            **{
                field: sum(int(row[field]) for row in rows)
                for field in (
                    "score",
                    "interval_not_ruled_out",
                    "interval_pointwise_possible",
                )
            },
            "median_level_mae": float(np.median([row["height_mae"] for row in rows])),
        }
        for key, rows in report.items()
    }


def run(data, replay):
    training, reserved = [], []

    def observe(trial, _indices, reference, waves):
        if trial.repeat < 5:
            ticks = np.arange(EDGE, len(reference) - EDGE)
            training.append(
                (
                    trial,
                    {
                        f"fixed delay {lag / 10:g} s": measure_wave(
                            reference[ticks], waves[ticks - lag, VIBRATION]
                        )
                        for lag in DELAYS
                    },
                )
            )
        else:
            reserved.append(measure(trial, reference, waves[:, VIBRATION], DELAYS))

    pilots = read_pilots(
        data, replay, build_levels, chronological=True, observe_trial=observe
    )
    delays = {
        pilot: choose_delay([(t, scores) for t, scores in training if t.pilot != pilot])
        for pilot in (1, 2)
    }
    for trial, scores in reserved:
        scores["donor fixed delay"] = scores[
            f"fixed delay {delays[trial.pilot] / 10:g} s"
        ]
    trials = [t for t, _ in reserved]
    indices = list(range(len(trials)))
    summary = {}
    for name in reserved[0][1]:
        scores = [row[name] for _, row in reserved]
        columns = list(scores[0])
        averaged = balanced(
            np.asarray(
                [[s[k] if s[k] is not None else 0 for k in columns] for s in scores]
            ),
            trials,
            indices,
        )
        row = dict(zip(columns, map(float, averaged), strict=True))
        row["r_at_least_0p90"] = sum(s["r"] >= 0.90 for s in scores)
        if "unrestricted_r_bound" in columns:
            row["bound_at_least_0p90"] = sum(
                (s["unrestricted_r_bound"] or 0) >= 0.90 for s in scores
            )
        summary[name] = row
    labels = [label for label in summary if label.startswith("past ")]
    return {
        "reserved_trials": len(trials),
        "donor_delay_ticks": delays,
        "paced": summary,
        "quiet": quiet_scores(replay, pilots, labels, delays),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(run(args.data, args.replay), indent=2, allow_nan=False))
