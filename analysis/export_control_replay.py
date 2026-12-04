# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Export the fixed-center Polar traces for Vernier control comparison."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_feedback_agreement import CONDITIONS
from benchmark_polar_correlation import balanced, load_trials
from benchmark_volitional_feedback import OUTCOMES, ROOT, pilot_inputs, vernier_scores
from benchmark_volitional_posture import posture_bank
from export_replay_winners import REPEATS, trial_rows, write_json
from threadpoolctl import threadpool_limits

COLUMNS = ("control_tilt", "control_tilt_high")
RECIPES = [(0.12, None, 0.03, gain, "fixed") for gain in (0.8, 1.4)]


def build(data, replay):
    observed = load_trials(replay, include_setup=True)
    held_out, score_rows = [], []
    tracks = {}
    waveforms = json.loads((replay / "pilot-waveform-replay.json").read_bytes())
    belt = [
        row[1]
        for slot in waveforms["trials"]
        for track in slot["tracks"]
        for row in track
        if row[1] is not None
    ]
    low, high = min(0.0, min(belt)), max(1.0, max(belt))
    for inputs, scored in pilot_inputs(data, observed):
        *_, windows, clock = inputs
        by_number = {number: (start, end) for number, _, _, start, end in windows}
        bank = posture_bank(*inputs)
        values = np.column_stack([bank[key] for key in RECIPES])
        low = min(low, float(np.nanmin(values)))
        high = max(high, float(np.nanmax(values)))
        for trial, indices in scored:
            begin, end = by_number[trial.number]
            rows = trial_rows(
                clock, values, np.ones(len(clock), dtype=bool), begin, end
            )
            if not np.array_equal([row[0] for row in rows], trial.elapsed_ms):
                raise ValueError("Control replay changed the original inference clock")
            tracks[trial.condition, trial.repeat, trial.pilot] = rows
            if trial.repeat >= 5:
                held_out.append(trial)
                score_rows.append(
                    vernier_scores(
                        trial.references[trial.score_span, 1], values[indices]
                    )
                )
    levels = balanced(np.asarray(score_rows), held_out, range(len(held_out)))
    return {
        "format": "respyra-winner-traces-v1",
        "columns": list(COLUMNS),
        "scale": [
            float(np.floor((low - 0.1) * 2) / 2),
            float(np.ceil((high + 0.1) * 2) / 2),
        ],
        "reserved_trials": len(held_out),
        "scores": dict(
            zip(
                COLUMNS,
                [dict(zip(OUTCOMES, row.tolist(), strict=True)) for row in levels],
                strict=True,
            )
        ),
        "trials": [
            {
                "condition": condition,
                "repeat": repeat,
                "tracks": [tracks[condition, repeat, pilot] for pilot in (1, 2)],
            }
            for condition, repeat in product(CONDITIONS, REPEATS)
        ],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        payload = build(args.data, args.replay)
        metadata = {key: payload.pop(key) for key in ("scale", "reserved_trials", "scores")}
        write_json(args.replay / "pilot-control-scores.json", metadata)
        write_json(args.replay / "pilot-winners-control.json", payload)
