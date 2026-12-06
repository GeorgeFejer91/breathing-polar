# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Test a fixed causal phase advance with unity steady-state gain."""

import argparse
import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    choose,
    read_pilots,
    summarize,
)
from benchmark_packet_coupling import levels, pace_in_pilot_rests
from benchmark_packet_endpoint import (
    REPLAY_MEAN_METHODS,
    pilot_terminal_bank,
    terminal_trace,
)
from benchmark_polar_only import spans
from benchmark_quiet_levels import PRIMARY
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    PROFILE_S,
    positions,
)
from polar_repeat_setup import HZ
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT, previous_indices
from scipy.optimize import Bounds, LinearConstraint, minimize
from score_wearer_control import cycle_score, waveform
from threadpoolctl import threadpool_limits

VIBRATION = "vibration-corrected tilt"
DIRECT = "mean 60 ms"
LAGS = np.array([1, 2, 4, 8, 12])
SETTINGS = tuple(product((0.12, 0.24), (0.10, 0.25)))
LABELS = tuple(
    f"{1000 * delay:g} ms · {limit:.0%} step allowance" for delay, limit in SETTINGS
)
NAMES = (
    BASE,
    VIBRATION,
    *(f"{VIBRATION} · {label}" for label in LABELS),
    DIRECT,
    *(f"{DIRECT} · {label}" for label in LABELS),
)


def design(delay, limit):
    """Approximate a prescribed time advance over a band with bounded step overshoot."""
    freq = np.linspace(0, 0.65, 66)
    difference = 1 - np.exp(-2j * np.pi * freq[:, None] * LAGS / HZ)
    target = np.exp(2j * np.pi * freq * delay) - 1
    # Penalize extra energy outside the design band without specifying a breathing rhythm.
    high = np.linspace(1.2, 4.8, 37)
    high_delta = 1 - np.exp(-2j * np.pi * high[:, None] * LAGS / HZ)
    matrix = np.vstack(
        (difference / np.sqrt(len(freq)), 0.2 * high_delta / np.sqrt(len(high)))
    )
    goal = np.r_[target / np.sqrt(len(freq)), np.zeros(len(high))]

    def objective(weights):
        residual = matrix @ weights - goal
        return float(np.vdot(residual, residual).real), 2 * (
            matrix.conj().T @ residual
        ).real

    solution = minimize(
        objective,
        np.zeros(len(LAGS)),
        jac=True,
        method="SLSQP",
        bounds=Bounds(0, limit),
        constraints=LinearConstraint(np.ones((1, len(LAGS))), 0, limit),
        options={"ftol": 1e-12},
    )
    if not solution.success or solution.x.sum() > limit + 1e-8:
        raise ValueError(f"Timing design failed: {solution.message}")
    return np.where(solution.x > 1e-10, solution.x, 0.0)


def apply_filter(values, weights):
    """Add weighted past differences. A missing level resets the finite history."""
    result = values.copy()
    for section in spans(np.isfinite(values)):
        present = np.arange(section.start, section.stop)
        history = np.maximum(section.start, present[:, None] - LAGS)
        difference = values[present, None] - values[history]
        result[section] += difference @ weights
    return result


def readouts(values, weights):
    return (values, *(apply_filter(values, vector) for vector in weights))


def simulated(weights, noise):
    periods = [9.5, 10.5, 9.2, 10.1, 4.2, 3.8, 2.2, 1.65, 1.8, 2.1]
    ends = PROFILE_S[-1] + np.r_[0, np.cumsum(periods)]

    def profile(time):
        fraction = np.interp(time, ends, np.arange(len(ends)))
        return 0.5 + positions(time) / 8 + 0.24 * (1 - np.cos(2 * np.pi * fraction))

    time = np.arange(0, ends[-1], 1 / HZ)
    captures = np.arange(-0.36, ends[-1], 0.36)
    lag = np.resize([0.02, 0.07, 0.16, 0.06, 0.03], len(captures))
    rng = np.random.default_rng(42)
    truth = profile(time)
    values = profile(captures - 0.03) + rng.normal(0, noise, len(captures))
    measured = values[previous_indices(captures + lag, time)]
    hold_windows = (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    held = [(time >= end - 1) & (time < end) for _, end in hold_windows]
    near_turn = [(time >= start) & (time < start + 1) for start, _ in hold_windows]
    bands = {
        "slow": (time >= ends[0]) & (time < ends[4]),
        "fast": (time >= ends[6]) & (time < ends[-1]),
    }
    result = {}
    for name, estimate in zip(
        ("uncorrected", *LABELS), readouts(measured, weights), strict=True
    ):
        later = np.array([np.median(estimate[w]) for w in held])
        targets = np.array([np.median(truth[w]) for w in held])
        result[name] = {
            "worst_first_second_mae": max(
                float(np.mean(abs(estimate[w] - truth[w]))) for w in near_turn
            ),
            "worst_fourth_second_error": max(
                float(np.max(abs(estimate[w] - truth[w]))) for w in held
            ),
            "worst_fourth_second_motion": max(float(np.ptp(estimate[w])) for w in held),
            "small_adjustment_gain": (
                (later[2:] - later[:2]) / (targets[2:] - targets[:2])
            ).tolist(),
        }
        for band, keep in bands.items():
            r = waveform(truth[keep], estimate[keep])["signed_r"]
            cycles = cycle_score(time[keep], truth[keep], estimate[keep], 0.10)
            result[name][f"{band}_r"] = r
            result[name][f"{band}_plv"] = cycles["phase_locking"]
    return result


def report(data, replay):
    weights = tuple(design(*setting) for setting in SETTINGS)

    def build(streams, timeline, parent, tracker, settings):
        base, vibration = levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        ).T
        native = pilot_terminal_bank(
            streams,
            timeline,
            parent,
            tracker,
            settings,
            tracer=partial(terminal_trace, methods=REPLAY_MEAN_METHODS[1:2]),
        )[DIRECT]
        return np.column_stack(
            (base, *readouts(vibration, weights), *readouts(native, weights))
        )

    pilots = read_pilots(data, replay, build, chronological=True)
    development, _ = summarize(pilots, True, names=NAMES)
    reserved, rests = summarize(pilots, False, names=NAMES)
    selection = {BASE: development[VIBRATION]}
    selection.update(
        (name, development[name]) for name in NAMES if name not in (BASE, VIBRATION)
    )
    selected, eligible = choose(selection, names=tuple(selection))
    width = np.concatenate([r["motion"] for r in rests])
    error = np.concatenate([r["errors"] for r in rests])
    for col, method in enumerate(NAMES):
        reserved[method]["quiet_height_and_motion_pass"] = int(
            ((width[:, col] <= PRIMARY) & (error[:, col] <= PRIMARY)).sum()
        )
        reserved[method]["pace"] = pace_in_pilot_rests(rests, col)
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "design": {
            "lags_s": (LAGS / HZ).tolist(),
            "weights": dict(zip(LABELS, [w.tolist() for w in weights], strict=True)),
            "near_dc_advance_s": dict(
                zip(LABELS, [float(w @ LAGS / HZ) for w in weights], strict=True)
            ),
        },
        "selected": VIBRATION if selected == BASE else selected,
        "eligible": [VIBRATION if name == BASE else name for name in eligible],
        "reserved": reserved,
        "simulation_clean": simulated(weights, 0),
        "simulation_noise": simulated(weights, 0.02),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
