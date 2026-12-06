# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Model how cable friction can mask a small force adjustment on a fixed stand."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_tension_rotor import (
    BENCH_HIGH_N,
    BENCH_LOW_N,
    BOX_FORCES,
    BOX_TIMES,
    HOLDS,
    RINGDOWN_S,
    SMALL_STEP_N,
    SOURCE_HZ,
    archived_load_benchmark,
    pilot_force_profiles,
    virtual_polar,
)
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

SPRING = 0.6
PLAY_MM = 0.03
BEND_LOSS = (0, 0.0005, 0.001, 0.002, 0.005, 0.01)


def sheath_output(input_force, bend_loss):
    """Keep the last output inside the capstan's moving static-friction bounds."""
    force = np.asarray(input_force, dtype=float)
    if not len(force) or not np.isfinite(force).all() or np.any(force < 0):
        raise ValueError("The passive cable model requires nonnegative tension")
    loss = np.broadcast_to(np.asarray(bend_loss, dtype=float), force.shape)
    if not np.isfinite(loss).all() or np.any(loss < 0):
        raise ValueError("The friction-by-bend product must be finite and nonnegative")
    lower, upper = force * np.exp(-loss), force * np.exp(loss)
    output = np.empty_like(force)
    output[0] = force[0]
    for i, (low, high) in enumerate(zip(lower[1:], upper[1:], strict=True), 1):
        output[i] = min(max(output[i - 1], low), high)
    return output


def friction_budget(force, desired_reversal):
    """Largest constant bend-loss product still transmitting a downward reversal."""
    step = SMALL_STEP_N
    ratio = (
        np.sqrt(desired_reversal**2 + 4 * (force - step) * force) - desired_reversal
    ) / (2 * (force - step))
    return float(np.log(ratio))


def box_score(bend_loss):
    time = np.arange(round(BOX_TIMES[-1] * SOURCE_HZ)) / SOURCE_HZ
    given = np.interp(time, BOX_TIMES, BOX_FORCES)
    delivered = sheath_output(given, bend_loss)
    base = [(time >= end - 1) & (time < end) for _, end in HOLDS]
    end = np.array([np.median(delivered[mask]) for mask in base])
    cable = (end[2:] - end[:2]) / [-SMALL_STEP_N, SMALL_STEP_N]
    overall = []
    for phase in (0, 12, 24):
        clock, readout = virtual_polar(
            delivered, SPRING, rate=200, phase=phase, play=PLAY_MM, ringdown=RINGDOWN_S
        )
        observed = np.array(
            [np.median(readout[(clock >= end - 1) & (clock < end)]) for _, end in HOLDS]
        )
        overall.append((observed[2:] - observed[:2]) / [-SMALL_STEP_N, SMALL_STEP_N])
    return {
        "cable_gain_high_low": cable.tolist(),
        "overall_median_gain_high_low": np.median(overall, axis=0).tolist(),
    }


def changing_bend():
    time = np.arange(1000) / SOURCE_HZ
    loss = np.interp(time, (0, 5, 5.5, 10), (0.01, 0.01, 0.001, 0.001))
    changes = {}
    for hold in (BENCH_LOW_N, BENCH_HIGH_N):
        # Enter the hold by increasing the input, so it sits on the lower friction bound.
        given = np.interp(time, (0, 1, 2, 10), (0.75 * hold, 0.75 * hold, hold, hold))
        transmitted = sheath_output(given, loss)
        changes[str(hold)] = float(transmitted[-1] - transmitted[499])
    return changes


def report(data, replay):
    profiles, _ = pilot_force_profiles(data, replay)
    rows = {}
    for loss in BEND_LOSS:
        moved = [
            (time, reference, sheath_output(force, loss), span)
            for time, reference, force, span in profiles
        ]
        rows[str(loss)] = {
            "steady_load_reversals": box_score(loss),
            "archived_loads": archived_load_benchmark(moved, SPRING, play=PLAY_MM),
        }
    return {
        "modeled_friction_times_bend": rows,
        "high_bend_loss_budget_at_80_percent_cable_gain": friction_budget(
            BENCH_HIGH_N, 0.8 * SMALL_STEP_N
        ),
        "high_bend_loss_budget_allowing_rotor_play": friction_budget(
            BENCH_HIGH_N, 0.8 * SMALL_STEP_N + SPRING * PLAY_MM
        ),
        "false_drum_step_n_when_bend_loss_changes_0p01_to_0p001": changing_bend(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
