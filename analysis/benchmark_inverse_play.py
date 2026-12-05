# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test a causal, level-preserving inverse for partly transmitted strap movement."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import FALL, RISE, read_pilots, summarize, uncued_pace
from benchmark_packet_coupling import levels
from benchmark_packet_endpoint import (
    REPLAY_MEAN_METHODS,
    pilot_terminal_bank,
    terminal_trace,
)
from benchmark_quiet_levels import PRIMARY
from benchmark_tilt_hysteresis import inverse_play_readout, play_readout
from polar_repeat_setup import HZ
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

SOURCES = ("vibration-corrected tilt", "120 ms packet mean")
SETTINGS = {
    f"radius {width:g}, direct {direct:g}": (width, direct)
    for width in (0.05, 0.10, 0.20)
    for direct in (0.50, 0.75, 0.90)
}
NAMES = tuple(
    name
    for source in SOURCES
    for name in (source, *(f"{source}; {k}" for k in SETTINGS))
)


def build_levels(streams, timeline, parent, tracker, settings):
    _, vibration = levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    ).T

    def trace(*args):
        return terminal_trace(*args, methods=REPLAY_MEAN_METHODS[-1:])

    packet = pilot_terminal_bank(
        streams, timeline, parent, tracker, settings, tracer=trace
    )
    return np.column_stack(
        [
            estimate
            for base in (vibration, packet["mean 120 ms"])
            for estimate in (
                base,
                *(inverse_play_readout(base, *s) for s in SETTINGS.values()),
            )
        ]
    )


def select(summary, baseline, options):
    reference = summary[baseline]["paced"]
    eligible = []
    for name in options:
        row = summary[name]["paced"]
        if (
            row["r"] >= reference["r"] - 0.015
            and row["plv"] >= reference["plv"] - 0.015
            and all(
                abs(1 - row[key]) <= abs(1 - reference[key]) + 0.03
                for key in (RISE, FALL)
            )
            and all(
                row[key] <= reference[key] + 0.02
                for key in (
                    "upper_mae_at_vernier_peak",
                    "lower_mae_at_vernier_trough",
                )
            )
        ):
            eligible.append(name)
    return min(
        eligible,
        key=lambda name: (
            -summary[name]["joint_quiet"],
            summary[name]["median_quiet_mae"],
            sum(
                summary[name]["paced"][k]
                for k in (
                    "upper_mae_at_vernier_peak",
                    "lower_mae_at_vernier_trough",
                )
            ),
            -summary[name]["paced"]["r"],
        ),
    )


def simulations():
    clock = np.arange(245) / HZ
    time = [0, 4, 5, 9, 9.3, 10.1, 14.1, 14.5, 18.5, 19.7, 24.4]
    height = [-0.5, -0.5, 1.6, 1.6, 1.54, 1.57, 1.57, -0.3, -0.3, -0.24, -0.24]
    truth = np.interp(clock, time, height)
    width, direct = SETTINGS["radius 0.1, direct 0.5"]
    mechanical = play_readout(truth, width, direct)
    noise = 0.02 * np.sin(2 * np.pi * 1.6 * clock)
    out = {}
    for name, measured in (
        ("partly transmitted movement", mechanical),
        ("partly transmitted movement with noise", mechanical + noise),
        ("direct movement with noise", truth + noise),
    ):
        curves = {
            "measured": measured,
            "inverse": inverse_play_readout(measured, width, direct),
        }
        out[name] = {}
        for label, curve in curves.items():
            holds = [
                curve[(clock >= start) & (clock < start + 4)] for start in (5, 14.5)
            ]
            step = np.searchsorted(clock, [9, 9.3, 18.5, 19.7])
            out[name][label] = {
                "mae": float(np.mean(abs(curve - truth))),
                "high_low_hold_mae": [
                    float(np.mean(abs(v - p)))
                    for v, p in zip(holds, (1.6, -0.3), strict=True)
                ],
                "hold_width": [float(np.ptp(v)) for v in holds],
                "small_fall_and_rise_gain": (
                    (curve[step[1::2]] - curve[step[::2]]) / np.array([-0.06, 0.06])
                ).tolist(),
            }
    return out


def report(data, replay):
    pilots = read_pilots(data, replay, build_levels, chronological=True)
    results = {"paced_trials": {}}
    for development, key in ((True, "development"), (False, "reserved")):
        results["paced_trials"][key] = sum(
            (repeat < 5) == development for paced, _ in pilots for repeat, _ in paced
        )
        summary, rests = summarize(pilots, development, names=NAMES)
        joint = np.concatenate(
            [(r["motion"] <= PRIMARY) & (r["errors"] <= PRIMARY) for r in rests]
        ).sum(axis=0)
        for index, (row, count) in enumerate(zip(summary.values(), joint, strict=True)):
            row.update(joint_quiet=int(count), pace=uncued_pace(rests, index))
        results[key] = summary
    results["selected"] = {
        source: select(
            results["development"], source, [n for n in NAMES if n.startswith(source)]
        )
        for source in SOURCES
    }
    results["simulated"] = simulations()
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
