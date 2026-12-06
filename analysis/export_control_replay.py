# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.4",
#     "scikit-learn==1.8.0", "scipy==1.17.0",
# ]
# ///
"""Export the fixed-center Polar traces for Vernier control comparison."""

import argparse
import json
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from benchmark_feedback_agreement import CONDITIONS
from benchmark_paired_deviations import evaluate, released_estimates
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import balanced, load_trials
from benchmark_quiet_levels import LOW, SECONDS, TICKS, group_quiet, level_windows
from benchmark_quiet_levels import PRIMARY as QUIET_LIMIT
from benchmark_repeat_setup import PRIMARY, repeat_setup_inputs
from benchmark_rest_breaks import rest_breaks
from benchmark_volitional_asymmetric import FIXED_CENTER_RECIPES
from benchmark_volitional_feedback import OUTCOMES, ROOT, pilot_inputs, vernier_scores
from benchmark_volitional_gravity import calibrate, corrected_inputs
from benchmark_volitional_posture import posture_bank
from benchmark_volitional_smoothing import FAST_CORRECTED, smoothing_candidates
from export_replay_winners import REPEATS, trial_rows, write_json
from polar_pose_step import POSE_MIDPOINT_COLUMN, pose_midpoint_setup
from polar_repeat_setup import MATCHED_TIMING
from polar_setup_tempo import normal_center_shift
from polar_stage_centers import (
    NormalCenterTracker,
    limit_timing_to_packet,
    packet_static_level,
    pause_setup_readout,
    pre_baseline_period,
    stage_center_readouts,
)
from reconstruct_pilot_feedback import read_recording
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
COUPLING_COLUMN = "control_packet_coupling"
PACKET_MEAN_COLUMNS = (
    "control_packet_mean_30ms", "control_packet_mean_60ms", "control_packet_mean_120ms",
)
POSTURE_COLUMNS = ("control_posture_half", "control_posture_full")
RECALIBRATION_COLUMNS = ("control_setup_median_span", "control_setup_consensus_direction")
POSE_STEP_COLUMN = "control_pose_step_half"
CONTROL_FORMAT = "respyra-control-traces-v2"
COLUMNS = (
    *TILT_COLUMNS, "control_repeat_setup", "control_repeat_setup_gain",
    "control_projection_matched", *MOTION_COLUMNS, "control_repeated_axis",
    "control_stage_range", "control_stage_cue", "control_stage_pause", "control_stage_normal_center",
    "control_hold_stable", COUPLING_COLUMN, *PACKET_MEAN_COLUMNS, *POSTURE_COLUMNS,
    *RECALIBRATION_COLUMNS, POSE_STEP_COLUMN, POSE_MIDPOINT_COLUMN,
)
RECIPES = [(0.12, None, 0.03, gain, "fixed") for gain in (0.8, 1.4)]
GRAVITY_RECIPE = FIXED_CENTER_RECIPES[1]
TRIAL_METRICS = (
    "r", "plv", "depth_ratio_at_vernier_turns", "return_ratio_at_vernier_turns", "level_rmse"
)
ENDPOINT_TICKS = 5
SMALL_CHANGE, LARGE_CHANGE = 0.05, 0.20


def normal_center_readout(pause, windows, clock):
    """Expose the frozen offset only after the entire first normal/color trial."""
    normal = next((w for w in windows if w[1] == "normal"), None)
    if normal is None or not np.any(clock >= normal[-1]):
        return np.full_like(pause, np.nan)
    shift = 0.0
    if normal[0] != windows[0][0]:
        elapsed = clock - normal[-2]
        setup = (elapsed >= 0) & (elapsed < 20)
        try:
            shift = normal_center_shift(pause[setup], 0.25 * np.sin(0.2 * np.pi * elapsed[setup]))
        except ValueError:
            return np.full_like(pause, np.nan)
    return np.where(clock >= normal[-1], pause + shift, np.nan)


def static_packet_readout(stage_inputs, pause, parent):
    """Settled level of the latest fresh packet on the parent's frozen scale and clock."""
    ready = np.flatnonzero(np.isfinite(parent))
    if not len(ready):
        return np.full_like(parent, np.nan)
    packet, xyz, _, clock, _, _ = stage_inputs
    tracker = NormalCenterTracker.fit(*stage_inputs)
    # Both estimates were built from the same paused readout and only differ by
    # the fixed offset. The first available normal estimate follows its setup.
    tracker.normal_shift = parent[ready[0]] - pause[ready[0]]
    static = packet_static_level(tracker, xyz)
    indices = np.searchsorted(packet, clock[ready], side="right") - 1
    if np.any(indices < 0):
        raise ValueError("A published level precedes its first H10 packet")
    values = np.full_like(parent, np.nan)
    values[ready] = static[indices]
    return values


def hold_stable_readout(stage_inputs, pause, parent):
    """Keep the live timing estimate within 0.05 of the latest packet's settled level."""
    return limit_timing_to_packet(parent, static_packet_readout(stage_inputs, pause, parent))


def control_values(packet, xyz, setup, windows, clock, folder, acceleration, *, rest_end=None):
    # Trial starts alone update posture weights. Score the breaks by keeping the
    # preceding trial's weights in effect until the next original start.
    legacy_windows = windows
    if rest_end is not None:
        next_starts = [w[-2] for w in windows[1:]]
        legacy_windows = [
            (*w[:-1], stop) for w, stop in zip(windows, [*next_starts, rest_end], strict=True)
        ]
    baseline = posture_bank(packet, xyz, setup, legacy_windows, clock, fixed_only=True)
    _, raw_mg, rate = acceleration
    radius, _, axes = calibrate(packet, xyz, raw_mg, windows[0][-2])
    corrected, anchors = corrected_inputs(
        xyz, setup, axes["between packets"], radius, 1.0
    )
    bank = posture_bank(packet, corrected, anchors, legacy_windows, clock, fixed_only=True)
    corrected_track = bank[GRAVITY_RECIPE]
    high = 0.5 + (1.4 / GRAVITY_RECIPE[3]) * (corrected_track - 0.5)
    fast = smoothing_candidates(
        packet,
        corrected,
        anchors,
        legacy_windows,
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
    stage_inputs = (packet, xyz, setup[30], clock, pre_baseline_period(folder), windows[0][-2])
    pause = pause_setup_readout(*stage_inputs)
    parent = normal_center_readout(pause, windows, clock)
    stage_levels = (*stage_center_readouts(*stage_inputs), pause, parent,
                    hold_stable_readout(stage_inputs, pause, parent))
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


def quiet_plot(pilot, after, rows, time, belt, values):
    """Plot the exact sample slice of a scored window; a failed coverage check masks the trace."""
    first = rows[0]
    take = slice(first.first, first.first + TICKS)
    elapsed = time[take] - first.start_s
    reference = belt[take]
    if len(elapsed) != TICKS or elapsed[0] < 0 or elapsed[-1] >= SECONDS:
        raise ValueError("Quiet plot samples moved outside their scored window")
    polar, spread, mae = [], [], []
    for row, wave in zip(rows, values[take].T, strict=True):
        if row.first != first.first or row.start_s != first.start_s:
            raise ValueError("Quiet plot methods disagree on the sample window")
        if np.isfinite(row.mae):
            excursion = np.ptp(np.quantile(wave, (.05, .95)))
            error = np.mean(np.abs(wave - reference))
            if not np.allclose([excursion, error], [row.polar_motion, row.mae], rtol=0, atol=1e-12):
                raise ValueError("Quiet plot samples disagree with full-precision scoring")
            polar.append(wave.round(4).tolist())
            spread.append(row.polar_motion)
            mae.append(row.mae)
        else:
            # Missing native source coverage can invalidate a window even when
            # individual inference ticks have finite carried-forward positions.
            polar.append([None] * TICKS)
            spread.append(None)
            mae.append(None)
    return {"pilot": pilot, "after": after, "start_s": first.start_s,
            "t": elapsed.round(4).tolist(), "vernier": reference.round(4).tolist(),
            "polar": polar, "spread": spread, "mae": mae}


def rest_change(rows, reference, values):
    """Signed endpoint changes on one original window, preserving native per-channel coverage."""
    first = rows[0].first
    take = slice(first, first + TICKS)

    def step(samples):
        return np.median(samples[-ENDPOINT_TICKS:], axis=0) - np.median(samples[:ENDPOINT_TICKS], axis=0)

    belt = step(reference[take]) if np.isfinite(rows[0].belt_level) else np.nan
    covered = np.array([np.isfinite(row.mae) for row in rows])
    polar = np.full(len(rows), np.nan)
    if covered.any():
        polar[covered] = step(values[take][:, covered])
    return belt, polar


def rest_change_scores(windows):
    """Group by Vernier movement only. Missing Polar channels never remove a reference opportunity."""
    belt = np.array([ref for ref, _ in windows])
    polar = np.asarray([wave for _, wave in windows]).reshape(len(belt), len(COLUMNS))
    amplitude = np.abs(belt)
    bands = {"small": (amplitude >= SMALL_CHANGE) & (amplitude < LARGE_CHANGE),
             "large": amplitude >= LARGE_CHANGE}
    methods = {name: {} for name in COLUMNS}
    for band, mask in bands.items():
        gains = polar[mask] / belt[mask, None]
        for name, gain in zip(COLUMNS, gains.T, strict=True):
            valid = gain[np.isfinite(gain)]
            methods[name][band] = {"covered": len(valid), "correct": int((valid > 0).sum()),
                                   "median_gain": float(np.median(valid)) if len(valid) else None}
    return {"window_seconds": SECONDS, "endpoint_ticks": ENDPOINT_TICKS,
            "thresholds": {"small": SMALL_CHANGE, "large": LARGE_CHANGE},
            "reference_windows": int(np.isfinite(belt).sum()),
            "opportunities": {band: int(mask.sum()) for band, mask in bands.items()},
            "methods": methods}


def quiet_rest_windows(folder, original, scored, pilot, streams, t, belt, packet_readouts):
    final = t.periods["post_baseline"]
    continuous = np.column_stack((control_values(
        t.packet, t.xyz, {30: t.range_setup}, t.windows, t.clock, folder,
        streams["Accelerometer"], rest_end=final[1],
    ), packet_readouts))
    for trial, ix in scored:
        if not np.allclose(continuous[ix], original[ix], rtol=0, atol=1e-10, equal_nan=True):
            raise ValueError(f"Continuous rest scoring changed original trial {trial.number}")

    intervals = [(n, a, b) for n, a, b, _ in
                 rest_breaks(*streams["markers"][:2], t.windows, streams["stim"][0])]
    groups = {name: [] for name in COLUMNS}
    plotted = []
    changes = []
    for after, start, stop in [*intervals, ("final", *final)]:
        mask = (t.clock >= start) & (t.clock < stop)
        time, ref, values = t.clock[mask] - start, belt[mask], continuous[mask]
        block = []
        for name, wave in zip(COLUMNS, values.T, strict=True):
            rows = level_windows(
                str(after), stop - start, time, ref, wave,
                streams["Respiration"][0] - start, t.packet - start, TICKS,
            )
            groups[name].extend(rows)
            block.append(rows)
        for rows in zip(*block, strict=True):
            if after in (18, 27, "final"):
                changes.append(rest_change(rows, ref, values))
            if rows[0].belt_level <= LOW and rows[0].belt_motion <= QUIET_LIMIT:
                plotted.append(quiet_plot(pilot, after, rows, time, ref, values))
    return groups, plotted, changes


def quiet_rest_scores(pilots):
    methods = {}
    for name in COLUMNS:
        rows = [r for groups in pilots for r in groups[name]]
        low = group_quiet(rows, QUIET_LIMIT)["low"]
        methods[name] = {
            "covered": low["polar_covered"],
            "steady": low["polar_also_quiet"],
            "median_level_mae": low["median_window_mae"],
        }
    # Each candidate was evaluated on the same Vernier-defined non-overlapping windows.
    reference = [groups[COLUMNS[0]] for groups in pilots]
    counts = {str(i): group_quiet(rows, QUIET_LIMIT)["low"]["belt_quiet"]
              for i, rows in enumerate(reference, 1)}
    return {"window_seconds": SECONDS, "possible_windows": sum(map(len, reference)),
            "reference_windows": sum(counts.values()), "pilot_reference_windows": counts,
            "methods": methods}


def quiet_plot_asset(windows, scores):
    if len(windows) != scores["reference_windows"] or any(
        sum(w["pilot"] == int(pilot) for w in windows) != n
        for pilot, n in scores["pilot_reference_windows"].items()
    ):
        raise ValueError("Quiet plot counts disagree with the Vernier selection")
    for i, name in enumerate(COLUMNS):
        spread = [w["spread"][i] for w in windows if w["spread"][i] is not None]
        errors = [w["mae"][i] for w in windows if w["mae"][i] is not None]
        summary = {"covered": len(spread), "steady": sum(bool(v <= QUIET_LIMIT) for v in spread),
                   "median_level_mae": float(np.median(errors)) if errors else None}
        if summary != scores["methods"][name]:
            raise ValueError(f"{name} quiet plots disagree with the replay table")
    return {"columns": list(COLUMNS), "windows": windows}


def build(data, replay):
    from benchmark_emowear_back_reference import h10_posture_readouts
    from benchmark_packet_endpoint import replay_packet_means
    from benchmark_polar_pose_recalibration import METHODS as POSE_METHODS
    from benchmark_polar_pose_recalibration import pilot_readouts as pose_readouts
    from benchmark_polar_pose_steps import HALF_STEP_METHOD
    from benchmark_polar_pose_steps import NAMES as STEP_METHODS
    from benchmark_polar_pose_steps import pilot_readout as pose_step_readout
    from verify_rest_gain_live import incremental_parent

    observed = load_trials(replay, include_setup=True)
    setup = json.loads((replay / "pilot-rest-gain.json").read_bytes())["pilots"]
    held_out, score_rows = [], []
    quiet_windows = []
    quiet_plots = []
    rest_changes = []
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
    for pilot, (inputs, scored) in enumerate(pilot_inputs(data, observed, with_raw=True), 1):
        windows, clock = inputs[3:5]
        by_number = {number: (start, end) for number, _, _, start, end in windows}
        folder = inputs[5]
        streams = read_recording(folder)
        timeline, reference = prepare_baselines(streams)
        np.testing.assert_array_equal(timeline.clock[:len(clock)], clock)
        settings = setup[str(pilot)]
        parent, tracker = incremental_parent(timeline)
        coupling, full, half, _ = h10_posture_readouts(streams, timeline, parent, tracker, settings).T
        means = replay_packet_means(streams, timeline, settings)
        reserved_trials = {t.number for t in observed if t.pilot == pilot and t.repeat >= 5}
        recalibration = pose_readouts(
            streams, timeline, parent, tracker, settings, reserved_trials, []
        )
        np.testing.assert_allclose(
            recalibration[:, POSE_METHODS.index("original_vibration")],
            coupling, atol=1e-12, rtol=0, equal_nan=True,
        )
        published = [POSE_METHODS.index(name) for name in ("median_span", "consensus_direction")]
        recalibration = recalibration[:, published]
        pose_steps = pose_step_readout(streams, timeline, parent, tracker, settings, [])
        np.testing.assert_allclose(
            pose_steps[:, 0], coupling, atol=1e-12, rtol=0, equal_nan=True,
        )
        gain_start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
        gain_ticks = (timeline.clock >= gain_start) & (timeline.clock < gain_start + 20)
        midpoint = pose_midpoint_setup(parent[gain_ticks], settings["first_rest"], settings["gain"])
        half_step = pose_steps[:, STEP_METHODS.index(HALF_STEP_METHOD)]
        packet_readouts = np.column_stack((
            coupling, means, half, full, recalibration, half_step, half_step + midpoint["shift"],
        ))
        values = np.column_stack((control_values(*inputs), packet_readouts[:len(clock)]))
        groups, plotted, changes = quiet_rest_windows(
            folder, values, scored, pilot, streams, timeline, reference, packet_readouts,
        )
        quiet_windows.append(groups)
        quiet_plots.extend(plotted)
        rest_changes.extend(changes)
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
        "format": CONTROL_FORMAT,
        "columns": list(COLUMNS),
        "scale": [
            float(np.floor((low - 0.1) * 2) / 2),
            float(np.ceil((high + 0.1) * 2) / 2),
        ],
        "reserved_trials": len(held_out),
        "quiet_rest": quiet_rest_scores(quiet_windows),
        "rest_changes": rest_change_scores(rest_changes),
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
    projection["quiet_plots"] = quiet_plot_asset(quiet_plots, projection["quiet_rest"])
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
            for key in ("scale", "reserved_trials", "scores", "cue_scores", "repeat_differences", "trial_scores", "quiet_rest", "rest_changes")
        }
        write_json(args.replay / "pilot-quiet-windows.json", payload.pop("quiet_plots"))
        write_json(args.replay / "pilot-control-scores.json", metadata)
        write_json(args.replay / "pilot-winners-control.json", payload)
