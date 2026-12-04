# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test a frozen tilt projection learned from two repeated Polar setup cycles."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import (
    FAST,
    final_readouts,
    measure,
    prepare_baselines,
    score_reserved,
)
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import packet_grid
from polar_repeat_setup import (
    MATCHED_TIMING,
    PRIMARY,
    REGULARIZATIONS,
    STRONG,
    RepeatSetupTracker,
    output_level,
)
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits


def repeat_setup_inputs(
    packet, xyz, range_setup, clock, start, raw_mg, *, projection_matched=False, motion_rate=None,
    cycle_axis=False,
):
    """Run each offline comparison on the same fitted state and ticks as the live pair.

    The optional motion alternatives consume native XYZ rows in mg at motion_rate.
    The existing between-packet correction uses only the completed packet means in g.
    """
    projection_matched = projection_matched or motion_rate is not None
    tracker = RepeatSetupTracker.fit(
        packet, xyz, range_setup, clock, start, projection_matched=projection_matched,
        cycle_axis=cycle_axis,
    )
    grid, fresh, _ = packet_grid(packet, xyz, clock)
    points = np.full((len(clock), 2), np.nan)
    motion = np.full(len(clock), np.nan)
    waves = {MATCHED_TIMING: np.full(len(clock), np.nan)} if projection_matched else {}
    for i in np.flatnonzero(clock - start >= 20):
        points[i], motion[i] = tracker.step_components(grid[i] if fresh[i] else None)
        if projection_matched:
            waves[MATCHED_TIMING][i] = tracker.projection_matched_level()
    weights = tracker.weights
    for name, _ in REGULARIZATIONS:
        sideways = weights[name]
        waves[name] = output_level(points, motion, sideways)
        waves[name + " static"] = output_level(points, 0.0, sideways)
        if name in (PRIMARY, STRONG):
            gain = weights[name + " cue gain"]
            center = weights[name + " cue center"]
            for label, offset in (("cue scale", 0.0), ("cue anchors", center)):
                waves[name + " " + label] = (
                    np.full(len(clock), np.nan)
                    if gain is None
                    else output_level(points, motion, sideways, gain, offset)
                )
    if projection_matched:
        weights = {**weights, MATCHED_TIMING: tracker.projection_matched_parameters()}
    if motion_rate is not None:
        from polar_setup_motion_screen import alternatives

        waves.update(alternatives(packet, xyz, range_setup, clock, start, raw_mg, motion_rate, tracker=tracker))
    return waves, weights


def repeat_setup_readouts(timeline, raw_mg, *, projection_matched=False, motion_rate=None):
    return repeat_setup_inputs(
        timeline.packet,
        timeline.xyz,
        timeline.range_setup,
        timeline.clock,
        timeline.windows[0][-2],
        raw_mg,
        projection_matched=projection_matched,
        motion_rate=motion_rate,
    )


def report(data, replay, *, projection_matched=False, motion_alternatives=False):
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    files = sorted(data.glob("*/metadata.json"))
    if len(files) != 2 or len(trials) != 24:
        raise ValueError("Expected both original pilots and 24 reserved trials")
    weights, baselines, attempts = {}, {}, {}
    for pilot, file in enumerate(files, 1):
        streams = read_recording(file.parent)
        t, belt = prepare_baselines(streams)
        raw = streams["Accelerometer"][1]
        waves, weights[pilot] = repeat_setup_readouts(
            t, raw, projection_matched=projection_matched,
            motion_rate=streams["Accelerometer"][2] if motion_alternatives else None,
        )
        begin, stop = t.periods["post_baseline"]
        waves[FAST] = final_readouts(
            t.packet, t.xyz, {30: t.range_setup}, t.windows, t.clock, raw, stop
        )[FAST]
        names = list(waves)
        bank = np.column_stack(list(waves.values()))
        active = (t.clock >= begin) & (t.clock < stop)
        shared, rows = measure(belt[active], bank[active])
        baselines[pilot] = {**shared, "methods": dict(zip(names, rows, strict=True))}
        ix = t.trial_indices(trial for trial in trials if trial.pilot == pilot)
        attempts.update({(pilot, n): bank[indices] for n, indices in ix.items()})
    paced, paired = score_reserved(trials, attempts, names)
    return {
        "setup_parameters": weights,
        "baselines": baselines,
        "paced": paced,
        "paired": paired,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--projection-matched",
        action="store_true",
        help="also score the experimental projection-matched timing readout",
    )
    cli.add_argument(
        "--motion-alternatives",
        action="store_true",
        help="compare nonlinear motion and completed native packet histories",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(
                    args.data,
                    args.replay,
                    projection_matched=args.projection_matched,
                    motion_alternatives=args.motion_alternatives,
                ),
                indent=2,
                allow_nan=False,
            )
        )
