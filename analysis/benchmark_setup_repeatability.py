# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare two disjoint Polar calibrations from the same first paced trial."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_paired_deviations import correlation
from benchmark_pilot_baselines import measure, prepare_baselines, score_reserved
from benchmark_polar_correlation import load_trials
from benchmark_repeat_setup import repeat_setup_inputs
from polar_repeat_setup import MATCHED_TIMING
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

METHODS = ("first two breaths", "last two breaths", "equal mean of both fits")


def paired_fits(packet, xyz, range_setup, clock, start, *, cycle_axis=False):
    levels = []
    for offset in (0, 20):
        waves, _ = repeat_setup_inputs(
            packet,
            xyz,
            range_setup,
            clock,
            start + offset,
            None,
            projection_matched=True,
            cycle_axis=cycle_axis,
        )
        levels.append(waves[MATCHED_TIMING])
    first, last = levels
    return np.column_stack((first, last, (first + last) / 2))


def setup_agreement(clock, start, belt, stimulus, first_fit):
    """Audit the setup proxy after the fact. These values never set estimator weights."""
    stamps, values, _ = stimulus
    rows = []
    for offset in (0, 20):
        use = (clock >= start + offset) & (clock < start + offset + 20)
        if use.sum() != 200 or not np.isfinite(belt[use]).all():
            raise ValueError("Both original setup windows need continuous paired data")
        cue = np.sin(2 * np.pi * 0.1 * (clock[use] - start))
        emitted = (stamps >= start + offset) & (stamps < start + offset + 20)
        if emitted.sum() < 2:
            raise ValueError("Missing recorded setup cue")
        cue_at_emission = np.sin(2 * np.pi * 0.1 * (stamps[emitted] - start))
        rows.append(
            {
                "start_s": offset,
                "ticks": int(use.sum()),
                "target_emissions": int(emitted.sum()),
                "recorded_target_vs_clock_r": correlation(
                    values[emitted, 0], cue_at_emission
                ),
                "vernier_vs_clock_r": correlation(belt[use], cue),
                "already_fitted_polar_vs_clock_r": correlation(first_fit[use], cue)
                if offset
                else None,
                "already_fitted_polar_vs_vernier_r": correlation(
                    first_fit[use], belt[use]
                )
                if offset
                else None,
            }
        )
    return rows


def report(data, replay, *, cycle_axis=False):
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    files = sorted(data.glob("*/metadata.json"))
    if len(files) != 2 or len(trials) != 24:
        raise ValueError("Expected the two original pilots and 24 reserved trials")
    attempts, baselines, agreement = {}, {}, {}
    for pilot, file in enumerate(files, 1):
        streams = read_recording(file.parent)
        timeline, belt = prepare_baselines(streams)
        start, end = timeline.windows[0][-2:]
        if end - start < 40:
            raise ValueError("Both fits must finish inside the reserved setup trial")
        bank = paired_fits(
            timeline.packet, timeline.xyz, timeline.range_setup, timeline.clock, start,
            cycle_axis=cycle_axis,
        )
        agreement[pilot] = setup_agreement(
            timeline.clock, start, belt, streams["stim"], bank[:, 0]
        )
        ix = timeline.trial_indices(t for t in trials if t.pilot == pilot)
        attempts.update({(pilot, n): bank[indices] for n, indices in ix.items()})
        begin, stop = timeline.periods["post_baseline"]
        active = (timeline.clock >= begin) & (timeline.clock < stop)
        shared, rows = measure(belt[active], bank[active])
        baselines[pilot] = {**shared, "methods": dict(zip(METHODS, rows, strict=True))}
    paced, paired = score_reserved(trials, attempts, METHODS)
    return {
        "setup_agreement": agreement,
        "paced": paced,
        "paired": paired,
        "final_rest": baselines,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--cycle-axis", action="store_true",
        help="choose the tilt direction with most shared sine/cosine motion across both setup breaths",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay, cycle_axis=args.cycle_axis), indent=2, allow_nan=False))
