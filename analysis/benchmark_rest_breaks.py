# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare frozen Polar readouts with Vernier during the two pilots' six inter-block rests."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import measure, prepare_baselines
from benchmark_repeat_setup import repeat_setup_readouts
from benchmark_uncued_breaths import score as score_breaths
from polar_repeat_setup import HZ, MATCHED_TIMING
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

METHODS = (MATCHED_TIMING, "completed-packet history", "localized motion 1/0.03")
METRICS = (
    "r",
    "plv",
    "depth_ratio_at_vernier_turns",
    "return_ratio_at_vernier_turns",
    "mean_level_difference",
    "level_rmse",
)


def rest_breaks(times, labels, trials, cue_times):
    """Verify recorded break identities, ordering, and absence of target samples."""
    events = []
    for time, label in zip(times, labels, strict=True):
        event, *details = label.split("|")
        if event in ("rest_start", "rest_end"):
            events.append((event, time, dict(d.split("=", 1) for d in details)))
    if len(events) != 6:
        raise ValueError("Expected three marked rest starts and ends per pilot")
    rests = []
    tracking = {number: (start, stop) for number, _, _, start, stop in trials}
    for block, after in enumerate((9, 18, 27), 1):
        (first, start, opening), (last, stop, closing) = events[
            2 * block - 2 : 2 * block
        ]
        if not (
            (first, last) == ("rest_start", "rest_end")
            and opening.get("block") == closing.get("block") == str(block)
            and opening.get("after_trial") == str(after)
            and tracking[after][1] <= start < stop <= tracking[after + 1][0]
        ):
            raise ValueError(f"Invalid inter-block rest markers after trial {after}")
        if np.any((cue_times >= start) & (cue_times < stop)):
            raise ValueError(f"Target samples inside rest after trial {after}")
        rests.append((after, start, stop, closing.get("outcome")))
    return rests


def block_scores(time, belt, waves):
    """Score only contiguous paired observations; never join across a missing tick."""
    bank = np.column_stack([waves[name] for name in METHODS])
    if not np.allclose(np.diff(time), 1 / HZ, rtol=0, atol=1e-7):
        raise ValueError("Missing or irregular 10 Hz rest ticks")
    info, rows = measure(belt, bank)
    return {
        **info,
        "belt_ticks": int(np.isfinite(belt).sum()),
        "methods": {
            name: {
                "polar_ticks": int(np.isfinite(wave).sum()),
                "pace_changes": score_breaths(time, belt, wave)["pace_changes"],
                "pace_changes_polar_smooth_1s": score_breaths(
                    time, belt, wave, polar_smooth_s=1.0
                )["pace_changes"],
                **{key: row[key] if np.isfinite(row[key]) else None for key in METRICS},
            }
            for name, wave, row in zip(METHODS, bank.T, rows, strict=True)
        },
    }


def break_samples(streams):
    """Yield the synchronized samples on the recorded clock relative to each break."""
    timeline, belt = prepare_baselines(streams)
    _, raw_mg, rate = streams["Accelerometer"]
    markers, labels, _ = streams["markers"]
    rests = rest_breaks(markers, labels, timeline.windows, streams["stim"][0])
    waves, _ = repeat_setup_readouts(timeline, raw_mg, motion_rate=rate)
    force_t = streams["Respiration"][0]
    clock = timeline.clock
    for after, start, stop, outcome in rests:
        ix = (clock >= start) & (clock < stop)
        yield (
            {
                "after_trial": after,
                "duration_s": float(stop - start),
                "end_reason": outcome,
                "target_samples": 0,
                "native_packets": int(
                    np.count_nonzero(
                        (timeline.packet >= start) & (timeline.packet < stop)
                    )
                ),
                "vernier_samples": int(
                    np.count_nonzero((force_t >= start) & (force_t < stop))
                ),
            },
            clock[ix] - start,
            belt[ix],
            {name: waves[name][ix] for name in METHODS},
        )


def analyze(streams):
    return [
        {**meta, **block_scores(time, belt, waves)}
        for meta, time, belt, waves in break_samples(streams)
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    args = cli.parse_args()
    files = sorted(args.data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected both original pilot exports")
    with threadpool_limits(1):
        pilots = {
            str(i): analyze(read_recording(f.parent)) for i, f in enumerate(files, 1)
        }
    print(json.dumps({"pilots": pilots}, indent=2, allow_nan=False))
