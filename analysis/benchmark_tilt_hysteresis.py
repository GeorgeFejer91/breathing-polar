# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Measure the steadiness, amplitude loss and path dependence of a causal play operator."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_motion_agreement import FALL, RISE, paced_scores
from benchmark_paired_deviations import evaluate
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_quiet_levels import PRIMARY, TICKS, group_quiet, level_windows
from benchmark_rest_breaks import rest_breaks
from polar_stage_centers import StageCenterTracker, stage_center_readouts
from reconstruct_pilot_feedback import ROOT, read_recording
from test_stage_centers import fixture
from threadpoolctl import threadpool_limits

PARENT = "rest-adjusted tilt, paced midpoint"
SETTINGS = {
    f"width {d:.2f}, direct {p:.2f}": (d, p)
    for d in (0.05, 0.10, 0.20)
    for p in (0.25, 0.50)
}


def play_readout(values, width, direct):
    """Track one level of memory. A constant input holds and each new movement passes at least direct."""
    if not (np.isfinite(width) and width >= 0 and 0 < direct <= 1):
        raise ValueError(
            "Require finite nonnegative width and a direct fraction in (0,1]"
        )
    out = np.full(len(values), np.nan)
    last = None
    for i, x in enumerate(values):
        if not np.isfinite(x):
            last = None
            continue
        last = x if last is None else min(x + width, max(x - width, last))
        out[i] = direct * x + (1 - direct) * last
    return out


def inverse_play_readout(measured, width, direct):
    """Invert direct × height + (1 − direct) × play(height) on each available run."""
    measured = np.asarray(measured, dtype=float)
    # In measurement units the remembered level is still a play operator,
    # with a radius scaled by the direct fraction of the forward response.
    reversed_step = play_readout(measured, direct * width, direct)
    return measured + (measured - reversed_step) / direct


def waves_for(parent):
    return {
        PARENT: parent,
        **{k: play_readout(parent, *s) for k, s in SETTINGS.items()},
    }


def select(paced, quiet):
    ref = paced[PARENT]
    eligible = [
        name
        for name, row in paced.items()
        if all(
            row[k] >= ref[k] - loss
            for k, loss in (("r", 0.02), ("plv", 0.02), (RISE, 0.05), (FALL, 0.05))
        )
        and row["level_rmse"] <= ref["level_rmse"] + 0.02
    ]

    def rank(name):
        width, direct = SETTINGS.get(name, (0, 1))
        return (
            -quiet[name]["polar_also_quiet"],
            quiet[name]["median_polar_motion"],
            width * (1 - direct),
        )

    return {"selected": min(eligible, key=rank), "eligible": eligible}


def simulated_levels():
    tracker = StageCenterTracker.fit(*fixture())
    angles = (0, 0.007, 0, -0.007, 0, 0.12, -0.12, 0)
    samples = [
        tracker.step([np.sin(a), 0.0, np.cos(a)])[1] for a in angles for _ in range(80)
    ]
    out = {}
    for name, wave in waves_for(np.asarray(samples)).items():
        steps = wave.reshape(-1, 80)
        out[name] = {
            "angles_rad": angles,
            "last_levels": steps[:, -1].tolist(),
            "last_four_second_spread": np.ptp(steps[:, -40:], axis=1).tolist(),
        }
    return out


def benchmark(data, replay):
    files = sorted(data.glob("*/metadata.json"))
    trials = load_trials(replay)
    parts = {
        "development": [t for t in trials if t.repeat <= 4 and t.number <= 18],
        "reserved": [t for t in trials if t.repeat in (5, 6)],
    }
    if len(files) != 2 or [len(x) for x in parts.values()] != [34, 24]:
        raise ValueError("Expected the two original pilots and the fixed trial split")
    methods = [PARENT, *SETTINGS]
    observations = {split: {} for split in parts}
    attempts = {}
    for pilot, file in enumerate(files, 1):
        streams = read_recording(file.parent)
        tl, belt = prepare_baselines(streams)
        _, parent = stage_center_readouts(
            tl.packet,
            tl.xyz,
            tl.range_setup,
            tl.clock,
            tl.periods["pre_baseline"],
            tl.windows[0][-2],
        )
        waves = waves_for(parent)
        for num, ix in tl.trial_indices(t for t in trials if t.pilot == pilot).items():
            attempts[pilot, num] = {k: v[ix] for k, v in waves.items()}
        blocks = [
            (n, a, b)
            for n, a, b, _ in rest_breaks(
                *streams["markers"][:2], tl.windows, streams["stim"][0]
            )
        ]
        for after, a, b in [*blocks, ("final", *tl.periods["post_baseline"])]:
            mask = (tl.clock >= a) & (tl.clock < b)
            split = "development" if after == 9 else "reserved"
            for name in methods:
                rows = level_windows(
                    str(after),
                    b - a,
                    tl.clock[mask] - a,
                    belt[mask],
                    waves[name][mask],
                    streams["Respiration"][0] - a,
                    tl.packet - a,
                    TICKS,
                )
                observations[split].setdefault((pilot, name), []).extend(rows)
    output = {"synthetic": simulated_levels()}
    for split, subset in parts.items():
        paced = paced_scores(subset, attempts, methods)
        by_pilot = observations[split]
        quiet = {
            key: {
                k: group_quiet([r for p in pilots for r in by_pilot[p, k]], PRIMARY)[
                    "low"
                ]
                for k in methods
            }
            for key, pilots in (("1", [1]), ("2", [2]), ("both", [1, 2]))
        }
        output[split] = {"paced": paced, "quiet": quiet}
        if split == "development":
            output["selection"] = select(paced["balanced"]["methods"], quiet["both"])
    chosen = output["selection"]["selected"]
    compare = list(dict.fromkeys((PARENT, chosen)))
    bank = {
        key: np.column_stack([waves[k] for k in compare])
        for key, waves in attempts.items()
    }
    output["reserved"]["repeat_changes"] = evaluate(parts["reserved"], bank, compare)[
        "balanced"
    ]
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(benchmark(args.data, args.replay), indent=2, allow_nan=False))
