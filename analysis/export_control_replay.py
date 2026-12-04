# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Export the fixed-center Polar traces for Vernier control comparison."""

import argparse
import json
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from benchmark_feedback_agreement import CONDITIONS
from benchmark_paired_deviations import evaluate, released_estimates
from benchmark_polar_correlation import balanced, load_trials
from benchmark_repeat_setup import PRIMARY, repeat_setup_inputs
from benchmark_volitional_asymmetric import FIXED_CENTER_RECIPES
from benchmark_volitional_feedback import OUTCOMES, ROOT, pilot_inputs, vernier_scores
from benchmark_volitional_gravity import calibrate, corrected_inputs
from benchmark_volitional_posture import posture_bank
from benchmark_volitional_smoothing import FAST_CORRECTED, smoothing_candidates
from export_replay_winners import REPEATS, trial_rows, write_json
from polar_repeat_setup import MATCHED_TIMING
from polar_stage_centers import pre_baseline_period, stage_center_readouts
from threadpoolctl import threadpool_limits

TILT_COLUMNS = (
    "control_gravity_base",
    "control_gravity",
    "control_gravity_high",
    "control_tilt",
    "control_tilt_high",
    "control_gravity_fast",
)
MOTION_COLUMNS = {
    "control_packet_history": "completed-packet history",
    "control_local_motion": "localized motion 1/0.03",
}
COLUMNS = (
    *TILT_COLUMNS, "control_repeat_setup", "control_repeat_setup_gain",
    "control_projection_matched", *MOTION_COLUMNS, "control_repeated_axis",
    "control_stage_range", "control_stage_cue",
)
RECIPES = [(0.12, None, 0.03, gain, "fixed") for gain in (0.8, 1.4)]
GRAVITY_RECIPE = FIXED_CENTER_RECIPES[1]
TRIAL_METRICS = (
    "r", "plv", "depth_ratio_at_vernier_turns", "return_ratio_at_vernier_turns", "level_rmse"
)


def control_values(packet, xyz, setup, windows, clock, folder, acceleration):
    baseline = posture_bank(packet, xyz, setup, windows, clock, fixed_only=True)
    _, raw_mg, rate = acceleration
    radius, _, axes = calibrate(packet, xyz, raw_mg, windows[0][-2])
    corrected, anchors = corrected_inputs(
        xyz, setup, axes["between packets"], radius, 1.0
    )
    bank = posture_bank(packet, corrected, anchors, windows, clock, fixed_only=True)
    corrected_track = bank[GRAVITY_RECIPE]
    high = 0.5 + (1.4 / GRAVITY_RECIPE[3]) * (corrected_track - 0.5)
    fast = smoothing_candidates(
        packet,
        corrected,
        anchors,
        windows,
        clock,
        filters=[FAST_CORRECTED[:3]],
        penalties=[FAST_CORRECTED[3]],
        gains=[FAST_CORRECTED[4]],
    )[FAST_CORRECTED]
    repeat, _ = repeat_setup_inputs(
        packet, xyz, setup[30], clock, windows[0][-2], raw_mg, motion_rate=rate
    )
    cycle, _ = repeat_setup_inputs(
        packet, xyz, setup[30], clock, windows[0][-2], None,
        projection_matched=True, cycle_axis=True,
    )
    stage_levels = stage_center_readouts(
        packet, xyz, setup[30], clock, pre_baseline_period(folder), windows[0][-2]
    )
    # Reserve the entire first paced trial for setup, as for the other replayed readouts.
    after_setup_trial = clock >= windows[0][-1]
    return np.column_stack(
        (
            baseline[GRAVITY_RECIPE],
            corrected_track,
            high,
            *(baseline[key] for key in RECIPES),
            fast,
            np.where(after_setup_trial, repeat[PRIMARY], np.nan),
            np.where(after_setup_trial, repeat["repeat setup 0.03 cue anchors"], np.nan),
            np.where(after_setup_trial, repeat[MATCHED_TIMING], np.nan),
            *(np.where(after_setup_trial, repeat[name], np.nan) for name in MOTION_COLUMNS.values()),
            np.where(after_setup_trial, cycle[MATCHED_TIMING], np.nan),
            *(np.where(after_setup_trial, wave, np.nan) for wave in stage_levels),
        )
    )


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
    matched_index = COLUMNS.index("control_projection_matched")
    # Preserve the older banks' floating-point reduction order. New readouts
    # have their own one-column scores.
    score_edges = (
        0, len(TILT_COLUMNS), matched_index, matched_index + 1,
        *range(COLUMNS.index("control_repeated_axis"), len(COLUMNS) + 1),
    )
    for inputs, scored in pilot_inputs(data, observed, with_raw=True):
        windows, clock = inputs[3:5]
        by_number = {number: (start, end) for number, _, _, start, end in windows}
        values = control_values(*inputs)
        for trial, indices in scored:
            begin, end = by_number[trial.number]
            rows = trial_rows(
                clock, values, np.ones(len(clock), dtype=bool), begin, end
            )
            if not np.array_equal([row[0] for row in rows], trial.elapsed_ms):
                raise ValueError("Control replay changed the original inference clock")
            tracks[trial.condition, trial.repeat, trial.pilot] = rows
            plotted = np.asarray(rows, dtype=float)[:, 1:]
            low = float(np.fmin.reduce(plotted, axis=None, initial=low))
            high = float(np.fmax.reduce(plotted, axis=None, initial=high))
            if trial.repeat >= 5:
                held_out.append(trial)
                reference = trial.references[trial.score_span, 1]
                waves = values[indices]
                score_rows.append(np.vstack([
                    vernier_scores(reference, waves[:, start:stop])
                    for start, stop in pairwise(score_edges)
                ]))
    levels = balanced(np.asarray(score_rows), held_out, range(len(held_out)))
    cue_rows = [
        vernier_scores(t.references[t.score_span, 1], t.references[t.score_span, :1])
        for t in held_out
    ]
    cue = balanced(np.asarray(cue_rows), held_out, range(len(held_out)))[0]
    metric_indices = [OUTCOMES.index(key) for key in TRIAL_METRICS]
    trial_scores = []
    for t, polar, cue_row in zip(held_out, score_rows, cue_rows, strict=True):
        metrics = np.vstack((polar, cue_row))[:, metric_indices]
        trial_scores.append({
            "pilot": t.pilot,
            "number": t.number,
            "condition": t.condition,
            "repeat": t.repeat,
            "scores": dict(zip((*COLUMNS, "recorded_cue"), metrics.tolist(), strict=True)),
        })
    projection = {
        "format": "respyra-winner-traces-v1",
        "columns": list(COLUMNS),
        "scale": [
            float(np.floor((low - 0.1) * 2) / 2),
            float(np.ceil((high + 0.1) * 2) / 2),
        ],
        "reserved_trials": len(held_out),
        "trial_scores": {"columns": list(TRIAL_METRICS), "trials": trial_scores},
        "cue_scores": dict(zip(OUTCOMES, cue.tolist(), strict=True)),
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
    estimates, methods = released_estimates(
        replay, held_out, control_projection=projection
    )
    paired = evaluate(held_out, estimates, methods)["balanced"]
    projection["repeat_differences"] = {
        "pairs": paired["pairs"],
        "scored_ticks": paired["scored_ticks"],
        "scores": {
            method: {key: scores[key] for key in ("delta_r", "delta_slope")}
            for method, scores in paired["methods"].items()
        },
    }
    return projection


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        payload = build(args.data, args.replay)
        metadata = {
            key: payload.pop(key)
            for key in ("scale", "reserved_trials", "scores", "cue_scores", "repeat_differences", "trial_scores")
        }
        write_json(args.replay / "pilot-control-scores.json", metadata)
        write_json(args.replay / "pilot-winners-control.json", payload)
