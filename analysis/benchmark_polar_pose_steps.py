# /// script
# requires-python = ">=3.11"
# dependencies = ["h5py==3.16.0", "numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "threadpoolctl==3.6.0"]
# ///
"""Compare fixed height, continuous posture correction, and discrete pose steps."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    choose,
    read_pilots,
    recorded_rest_blocks,
    replay_with_marked_rest,
    summarize,
)
from benchmark_breath_error_components import readout
from benchmark_joint_correction import turn_limits
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_error_timescales import block_selection
from benchmark_polar_height_correction import (
    fit_nuisance,
    one_second_means,
    trailing_features,
)
from benchmark_polar_only import unit
from benchmark_polar_pose_recalibration import timeline_rest_marks
from benchmark_quiet_discrimination import normalized_axes
from benchmark_quiet_levels import PRIMARY
from benchmark_tilt_axis import calibration_axis
from benchmark_volitional_feedback import belt_extrema
from polar_pose_step import ConfirmedPoseStep, fit_sideways_coupling, pose_steps
from polar_repeat_setup import HZ
from polar_stage_centers import components
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

THRESHOLDS = (0.45, 0.90, 1.50)
PATH_FRACTIONS = (0.10, 0.25, 0.50)
HALF_STEP_METHOD = "confirmed pose step 0.90 half"
NAMES = (
    BASE,
    "continuous lateral",
    *(f"pose step {min_step:.2f}" for min_step in THRESHOLDS),
    *(f"confirmed pose step {min_step:.2f}" for min_step in THRESHOLDS),
    HALF_STEP_METHOD,
    "confirmed pose step 0.90 quarter",
    *(f"path-consistent pose step {fraction:.2f}" for fraction in PATH_FRACTIONS),
    "path-consistent pose step 0.25 half",
)


def correction_bank(side, height, anchor, coupling):
    filtered = trailing_features(side[:, None], HZ)[:, 0]
    correction = [
        (np.where(np.isfinite(filtered), filtered, anchor) - anchor) * coupling
    ]
    detections = []
    for primary in (None, height):
        for threshold in THRESHOLDS:
            recorded, ticks = pose_steps(
                side, anchor, threshold, height=primary, coupling=coupling
            )
            correction.append((recorded - anchor) * coupling)
            detections.append(ticks)
    chosen = correction[NAMES.index("confirmed pose step 0.90") - 1]
    correction.extend((0.5 * chosen, 0.25 * chosen))
    for fraction in PATH_FRACTIONS:
        recorded, ticks = pose_steps(
            side, anchor, 0.90, height=height, coupling=coupling, path_fraction=fraction
        )
        correction.append((recorded - anchor) * coupling)
        detections.append(ticks)
    chosen = correction[NAMES.index("path-consistent pose step 0.25") - 1]
    correction.append(0.5 * chosen)
    return np.column_stack(correction), detections


def pose_replay_inputs(streams, timeline, parent, tracker, settings):
    """Return the common fixed Polar level, sideways scale, and earlier rest fit."""
    clock = timeline.clock
    axis = normalized_axes(timeline, tracker, settings)[:, 1]
    points, _ = components(tracker, timeline.packet, timeline.xyz, clock)
    height = (points @ tracker.direction) * (tracker.pause_gain * settings["gain"])
    early = interval(clock, *timeline.periods["pre_baseline"])
    coupling = fit_sideways_coupling(height[early], axis[early])
    vibration = readout(streams, timeline, parent, tracker, settings)[:, 1]
    fixed = replay_with_marked_rest(streams, timeline, parent, vibration, settings)
    return fixed, axis, coupling


def pose_replay_episodes(streams, timeline, fixed, axis):
    """Use only scored episodes preceded by a complete sideways rest mark."""
    clock = timeline.clock
    marks = timeline_rest_marks(streams, timeline)
    arms = [
        ("trial", number, *marks[number], start, stop)
        for number, _, _, start, stop in timeline.windows
    ]
    arms.extend(
        ("rest", name, start, start + 10, start + 10, stop)
        for name, start, stop in recorded_rest_blocks(streams, timeline)
    )
    for kind, identifier, rest_start, rest_stop, start, stop in arms:
        take = interval(clock, start, stop)
        if not np.isfinite(fixed[take]).any() or rest_stop > start:
            continue
        rest = interval(clock, rest_start, rest_stop)
        if not np.isfinite(axis[rest]).all():
            continue
        yield kind, identifier, take, rest


def pilot_readout(
    streams, timeline, parent, tracker, settings, diagnostics, *, audit=False
):
    clock = timeline.clock
    fixed, axis, coupling = pose_replay_inputs(streams, timeline, parent, tracker, settings)
    bank = np.repeat(fixed[:, None], len(NAMES), axis=1)
    episodes = []
    checked_ticks = 0
    for kind, identifier, take, rest in pose_replay_episodes(streams, timeline, fixed, axis):
        anchor = float(np.median(axis[rest]))
        correction, ticks = correction_bank(axis[take], fixed[take], anchor, coupling)
        bank[take, 1:] -= correction
        episodes.append((kind, identifier, [len(t) for t in ticks]))
        if audit:
            live = ConfirmedPoseStep(coupling=coupling)
            live.reset(anchor)
            emitted = np.array(
                [
                    live.step(stamp, side, level)
                    for stamp, side, level in zip(
                        clock[take], axis[take], fixed[take], strict=True
                    )
                ]
            )
            expected = bank[take, NAMES.index(HALF_STEP_METHOD)]
            np.testing.assert_array_equal(emitted, expected)
            checked_ticks += int(np.isfinite(expected).sum())
    report = {"nuisance_coupling": coupling, "episodes": episodes}
    if audit:
        if not checked_ticks:
            raise ValueError("No matching Polar pose episodes to audit")
        report["exact_streaming_matches"] = checked_ticks
    diagnostics.append(report)
    return bank


def pilot_report(data, replay, *, audit=False):
    diagnostics = []
    slow_errors = []
    turns_passed = []

    def build(streams, timeline, parent, tracker, settings):
        return pilot_readout(
            streams, timeline, parent, tracker, settings, diagnostics, audit=audit
        )

    def observe(trial, _ticks, reference, wave):
        if trial.repeat >= 5:
            time = trial.elapsed_ms[trial.score_span] / 1000
            ticks = block_selection(time, reference, wave[:, 0], 0).ravel()
            error = (wave[ticks] - reference[ticks, None]).reshape(-1, HZ, len(NAMES))
            slow_errors.append((trial.pilot, np.mean(error.mean(axis=1) ** 2, axis=0)))
            span = np.ptp(np.quantile(reference, (0.05, 0.95)))
            matrix, upper = turn_limits(
                wave[:, 0], reference, belt_extrema(reference, span)
            )
            turns_passed.append(
                np.all(matrix @ (wave - wave[:, :1]) <= upper[:, None] + 1e-10, axis=0)
            )

    pilots = read_pilots(
        data,
        replay,
        build,
        chronological=True,
        observe_trial=observe,
        fixed_columns=range(len(NAMES)),
    )
    development, _ = summarize(pilots, True, names=NAMES)
    best, candidates = choose(development, names=NAMES)
    scores, rests = summarize(pilots, False, names=NAMES)
    error, sway = (
        np.concatenate([row[key] for row in rests]) for key in ("errors", "motion")
    )
    slow_mse = np.mean(
        [
            np.mean([row for p, row in slow_errors if p == pilot], axis=0)
            for pilot in (1, 2)
        ],
        axis=0,
    )
    turns_passed = np.sum(turns_passed, axis=0)
    for i, method in enumerate(NAMES):
        scores[method]["quiet_pass"] = int(
            ((error[:, i] <= PRIMARY) & (sway[:, i] <= PRIMARY)).sum()
        )
        scores[method]["pace"] = pace_in_pilot_rests(rests, i)
        scores[method]["one_second_rmse"] = float(np.sqrt(slow_mse[i]))
        scores[method]["joint_turn_trials"] = int(turns_passed[i])
    return {
        "reserved_trials": len(slow_errors),
        "baseline": "vibration-corrected tilt with live rest + gain",
        "development_selection": best,
        "eligible_on_development": candidates,
        "reserved_scores": scores,
        "diagnostics": diagnostics,
    }


def other_chest_recordings(root):
    from benchmark_polar_level_filter import external_window, fixed_scale, participant

    people = []
    for person in range(1, 16):
        sessions = participant(root, person)
        if not sessions or not {"BASELINE", "CLEAN_BASELINE"}.issubset(sessions):
            continue
        time, gravity, _, ref = sessions["BASELINE"]
        setup = (time >= 5) & (time < 35)
        train = (time >= 35) & (time < 95)
        if setup.sum() != 30 * HZ or train.sum() != 60 * HZ:
            continue
        axis = calibration_axis(gravity[setup], None)
        axis *= np.copysign(1, -axis[0])
        sideways = unit(np.cross(unit(np.median(gravity[setup], axis=0)), axis))
        directions = np.column_stack((axis, sideways))
        center, width = fixed_scale(gravity[setup] @ directions)
        ref_center, ref_width = fixed_scale(ref[setup])
        if np.min(width) < 0.001 or ref_width < 1:
            continue
        older = one_second_means((gravity[train] @ directions - center) / width)
        coupling = float(fit_nuisance(np.split(older, 2), np.zeros(1), 0.1)[0])
        time, gravity, _, ref = sessions["CLEAN_BASELINE"]
        rest = (time >= 5) & (time < 15)
        score = (time >= 15) & (time < 75)
        if rest.sum() != 10 * HZ or score.sum() != 60 * HZ:
            continue
        main, side = (((gravity @ directions) - center) / width).T
        height = main[score] - np.median(main[rest])
        target = (ref[score] - ref_center) / ref_width
        if np.ptp(target) <= 0.05:
            continue
        delta, events = correction_bank(
            side[score], height, np.median(side[rest]), coupling
        )
        results, quiet = external_window(
            target, np.column_stack((height, height[:, None] - delta))
        )
        people.append((results, quiet, [len(ticks) for ticks in events]))
    if not people:
        raise ValueError("No matching earlier and later seated PPG-DaLiA segments")
    keys = (
        "r",
        "phase_locking",
        "rise_gain",
        "fall_gain",
        "peak_mae",
        "trough_mae",
        "rmse",
    )
    passes = np.sum([row[1][1] for row in people], axis=0)
    stats = {}
    for i, method in enumerate(NAMES):
        summary = {}
        for key in keys:
            values = [row[0][i][key] for row in people]
            finite = [v for v in values if v is not None and np.isfinite(v)]
            summary[key] = float(np.median(finite)) if finite else None
        stats[method] = {**summary, "quiet_pass": int(passes[i])}
    return {
        "baseline": "fixed RespiBAN tilt with a later seated interval as the rest anchor",
        "people": len(people),
        "quiet_windows": int(sum(row[1][0] for row in people)),
        "step_detections": np.sum([row[2] for row in people], axis=0).tolist(),
        "metrics": stats,
    }


def synthetic():
    breaths = np.repeat([1.40, 1.52, 1.52, -0.80, -0.92, -0.92], 4 * HZ)
    side_step = np.repeat([0, 0, 1.20, 1.20, 1.20, 0], 4 * HZ)
    breath_first = np.r_[side_step[2:], side_step[-2:]]
    side_pulse = np.zeros_like(side_step)
    side_pulse[20:24] = 1.20
    perturbations = {
        "isolated_side_step": (breaths, side_step, 0.8 * side_step),
        "short_side_pulse": (breaths, side_pulse, 0.8 * side_pulse),
        "posture_parallel_to_breathing": (
            breaths,
            np.zeros_like(side_step),
            0.8 * side_step,
        ),
        "side_step_without_height_bias": (breaths, side_step, np.zeros_like(side_step)),
        "voluntary_change_matches_pose_model": (
            breaths + 0.8 * side_step,
            side_step,
            np.zeros_like(side_step),
        ),
        "voluntary_change_before_side_step_without_height_bias": (
            breaths + 0.8 * breath_first,
            side_step,
            np.zeros_like(side_step),
        ),
        "voluntary_change_before_side_step_with_height_bias": (
            breaths + 0.32 * breath_first,
            side_step,
            0.8 * side_step,
        ),
    }
    results = {}
    for name, (desired, side, bias) in perturbations.items():
        base = desired + bias
        delta, detections = correction_bank(side, base, 0, 0.8)
        waves = np.column_stack((base, base[:, None] - delta))
        plateaus = waves.reshape(-1, 4 * HZ, len(NAMES))[:, -HZ:]
        expected = desired.reshape(-1, 4 * HZ)[:, -HZ:]
        results[name] = {
            "detection_ticks": detections,
            "last_second_error": np.max(
                abs(plateaus - expected[..., None]), axis=(0, 1)
            ).tolist(),
            "last_second_width": np.ptp(plateaus, axis=1).max(axis=0).tolist(),
            "held_levels": np.median(plateaus, axis=1).tolist(),
        }
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--dalia", type=Path, help="Local PPG-DaLiA raw chest HDF5 and activity files"
    )
    cli.add_argument(
        "--audit-streaming",
        action="store_true",
        help="compare incremental and batch output on both native pilot clocks",
    )
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        result = pilot_report(args.data, args.replay, audit=args.audit_streaming)
        result["simulation"] = synthetic()
        if args.dalia:
            result["dalia"] = other_chest_recordings(args.dalia)
        print(json.dumps(result, indent=2, allow_nan=False))
