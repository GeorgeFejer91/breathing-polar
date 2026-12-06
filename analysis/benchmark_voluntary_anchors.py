# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay the live anchor tracker using paced setup proxies in the two pilots."""

import argparse
import json
from functools import partial
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from benchmark_polar_correlation import balanced, load_trials
from benchmark_volitional_feedback import OUTCOMES, ROOT, pilot_inputs, vernier_scores
from polar_depth_posture import (
    anchor_weights,
    combine_posture_repeats,
    correction_can_still_pass,
    fit_balanced_posture,
    fit_depth_dependent_posture,
    fit_two_lean_sizes,
    tilt_coordinates,
    validate_posture_repeats,
)
from polar_voluntary_tracker import (
    ANGLE_SEPARATION,
    POSTURE_NOISE_GAIN,
    POSTURE_PROMPTS,
    CausalReadout,
    ThreeLevelCalibration,
    fit_posture_calibration,
)
from threadpoolctl import threadpool_limits

SETTINGS = tuple(product((0.25, 0.75, 1.25), (0.12, 0.35)))


def proxy_anchors(packet, xyz_packets, setup_start, delay):
    """Use only the first 20 s of existing paced instructions as a proxy for the anchor capture."""
    relative = packet - setup_start
    setup = (relative >= 0) & (relative < 20)
    cue = np.sin(2 * np.pi * 0.1 * (relative[setup] - delay))
    samples = xyz_packets[setup]
    return ThreeLevelCalibration.fit(
        samples[cue < -0.75].reshape(-1, 3),
        samples[np.abs(cue) < 0.3].reshape(-1, 3),
        samples[cue > 0.75].reshape(-1, 3),
    )


def stream_replay(reader, packet, stamps, axes, clock, calibration_end):
    wave = np.full(len(clock), np.nan)
    first = np.searchsorted(clock, calibration_end)
    packet_index = np.searchsorted(packet, calibration_end - 0.75)
    for i in range(first, len(clock)):
        now = clock[i]
        while packet_index < len(packet) and packet[packet_index] <= now:
            reader.observe(
                packet[packet_index], stamps[packet_index], axes[packet_index]
            )
            packet_index += 1
        emitted = reader.step(now)
        if emitted is not None:
            wave[i] = emitted
    return wave


def synthetic_posture_report(*, depth_check=False, balanced_setup=False):
    """Exercise the actual live tracker on paced, freely timed, and held movements."""

    def orientation(breath, side):
        x, y = np.broadcast_arrays(breath, side)
        vector = np.column_stack((x, y, np.ones_like(x)))
        return 1000 * vector / np.linalg.norm(vector, axis=1, keepdims=True)

    levels = [orientation(np.full(30, depth), 0) for depth in (-0.025, 0, 0.025)]
    direct = ThreeLevelCalibration.fit(*levels)
    sample_rate = 100
    packet = np.arange(0, 55, 0.30)
    stamps = packet[:, None] + np.arange(-29, 1) / sample_rate
    clock = np.arange(0, 54.5, 0.10)
    times = (0, 4, 8, 12, 16, 18, 19, 21, 22, 27, 38, 42, 54)
    chosen = (
        -0.02,
        0.05,
        0.05,
        -0.035,
        -0.035,
        0.015,
        0.015,
        -0.015,
        -0.015,
        0.068,
        0.068,
        -0.06,
        -0.06,
    )
    raw_breath = np.interp(stamps, times, chosen)
    actual = np.asarray(
        [direct.level(row) for row in orientation(np.interp(clock, times, chosen), 0)]
    )
    poses = {
        "distinct_direction": np.array(
            [[0.016, 0.030], [-0.016, -0.030], [0.008, 0.015], [-0.008, -0.015]]
        ),
        "different_lean_directions": np.array(
            [[0.027, 0.012], [-0.027, -0.012], [0.004, 0.032], [-0.004, -0.032]]
        ),
        "same_as_breath": np.array([[0.025, 0], [-0.025, 0], [0.012, 0], [-0.012, 0]]),
    }
    if depth_check or balanced_setup:
        poses["depth_dependent_lean"] = poses["distinct_direction"]
        poses["incompatible_depths"] = poses["distinct_direction"]

    def at_depth(pose, depth, interaction):
        return pose * (1 + interaction * np.tanh(np.asarray(depth)[..., None] / 0.025))

    depths = (-0.025, 0, 0.025)
    directions = ("lean_forward", "lean_backward", "lean_left", "lean_right")
    results = {}
    for label, marks in poses.items():
        interaction = {
            "depth_dependent_lean": np.array([0.75, -0.3]),
            "incompatible_depths": np.array([1.7, 0]),
        }.get(label, np.zeros(2))

        capture = {
            str(index): orientation(np.full(30, forward), side)
            for index, (forward, side) in enumerate(marks)
        }
        selected, details = fit_posture_calibration(levels, capture)
        fits = {"direct": direct, "selected": selected}
        depth_details = None
        balanced_details = None
        if depth_check:
            outer = {}
            for target, depth in ((0, -0.025), (1, 0.025)):
                outer[target] = {}
                for index in (0, 2):
                    forward, side = at_depth(marks[index], depth, interaction)
                    outer[target][f"{target}_{index}"] = orientation(
                        np.full(30, depth + forward), side
                    )
            fits["depth_checked"], depth_details = fit_posture_calibration(
                levels, capture, outer_postures=outer
            )
            posture_dependent = None
            posture_fit_error = None
            try:
                posture_dependent = fit_depth_dependent_posture(levels, capture, outer)
            except ValueError as error:
                posture_fit_error = str(error)
            fits["posture_dependent_anchors"] = posture_dependent or direct
        if balanced_setup:
            def sweep(fraction, interaction=interaction, marks=marks):
                return [
                    {
                        direction: orientation(np.full(30, depth + forward), side)
                        for direction, (forward, side) in zip(
                            directions, at_depth(marks * fraction, depth, interaction), strict=True,
                        )
                    }
                    for depth in depths
                ]

            variants, balanced_details = fit_balanced_posture(
                levels, sweep(1), levels, sweep(0.8)
            )
            fits.update({f"balanced_{name}": fit for name, fit in variants.items() if fit is not None})
            fits["balanced_selected"] = variants[balanced_details["selected"]]
        fraction = np.interp(
            stamps, [0, 31, 33, 36, 41, 47, 49, 55], [0, 0, 1.2, 1.2, 0, 0, -0.8, -0.8]
        )
        lean = np.maximum(0, fraction)[..., None] * at_depth(
            marks[0], raw_breath, interaction
        ) + np.minimum(0, fraction)[..., None] * at_depth(
            marks[2], raw_breath, interaction
        )
        xyz = orientation(
            (raw_breath + lean[..., 0]).ravel(), lean[..., 1].ravel()
        ).reshape(*stamps.shape, 3)
        scores = {}
        for name, calibration in fits.items():
            feedback = stream_replay(
                CausalReadout(calibration, sample_rate), packet, stamps, xyz, clock, 0
            )
            early = (clock >= 29) & (clock < 31)
            high_lean = (clock >= 34) & (clock < 36)
            late_low = (clock >= 50) & (clock < 54)
            scores[name] = {
                "r": float(np.corrcoef(actual, feedback)[0, 1]),
                "high_hold_false_change": float(
                    np.median(feedback[high_lean]) - np.median(feedback[early])
                ),
                "upper_hold_level_error": float(
                    np.mean(feedback[high_lean] - actual[high_lean])
                ),
                "lower_hold_level_error": float(
                    np.mean(feedback[late_low] - actual[late_low])
                ),
                "highest_level": float(np.max(feedback)),
                "lowest_level": float(np.min(feedback)),
            }
        results[label] = {
            "correction_selected": details["correction_selected"],
            **scores,
        }
        if depth_details is not None:
            results[label]["depth_correction_selected"] = depth_details[
                "correction_selected"
            ]
            results[label]["posture_dependent_anchors_fit"] = (
                posture_dependent is not None
            )
            if posture_fit_error is not None:
                results[label]["posture_dependent_anchors_error"] = posture_fit_error
        if balanced_details is not None:
            results[label]["balanced_default"] = balanced_details["selected"]
            results[label]["balanced_repeat_validation"] = balanced_details["validation"]
    return results


def guarded_posture_extension(model, row, blend, keep_relative_slopes):
    """Investigate continued anchor motion while bounding the adjacent spacing."""
    tilt, side = tilt_coordinates(model.calibration, row)
    edge = np.clip(side, *model.cross_range)
    slopes = np.asarray(model.slopes)
    anchors = model.anchor_tilt + (edge - model.anchor_cross_tilt) * slopes
    excess = side - edge
    extension = np.full(3, excess * slopes[1])
    if keep_relative_slopes:
        fitted_width = np.diff(model.anchor_tilt)
        minimum = np.maximum(ANGLE_SEPARATION, fitted_width / POSTURE_NOISE_GAIN)
        maximum = fitted_width * POSTURE_NOISE_GAIN
        change = excess * np.diff(slopes)
        allowance = np.where(change > 0, maximum, minimum) - np.diff(anchors)
        fractions = np.divide(allowance, change, out=np.ones_like(change), where=change != 0)
        extension += np.clip(fractions.min(), 0, 1) * excess * (slopes - slopes[1])
    low, middle, high = anchors + blend * extension
    width = high - middle if tilt >= middle else middle - low
    return 0.5 + 0.5 * (tilt - middle) / width


def posture_range_samples(level, side, scenario, jitter=0, side_jitter=0):
    slopes = np.array([0.18, 0.48, 0.23])
    beta = (anchor_weights(np.asarray(level).ravel()) @ slopes).reshape(np.shape(level))
    edge = np.clip(side, -0.03, 0.03)
    beyond = side - edge
    extra = {
        "saturation": 0,
        "common_shift": slopes[1],
        "depth_coupling": beta,
        "asymmetric_shift": (0.24 + 0.27 * beta) * np.where(side >= 0, 1, 0.6),
        "curved_shift": 0.12 + (beta - 0.12) * np.exp(-abs(beyond) / 0.022),
    }[scenario]
    tilt = (level - 0.5) * 0.05 + edge * beta + beyond * extra + jitter
    x, y = np.broadcast_arrays(np.tan(tilt), np.tan(side + side_jitter))
    xyz = np.stack((x, y, np.ones_like(x)), axis=-1)
    return xyz * (1000 / np.linalg.norm(xyz, axis=-1, keepdims=True))


def score_posture_range_readouts(
    readouts, scenario, *, noise=0, rng=None, hold_leans=(0.058, -0.064), forward_shift=None
):
    """Replay the same held levels past both breath anchors using the live causal readout."""
    rate = 100
    packets = np.arange(0, 55, 0.30)
    stamps = packets[:, None] + np.arange(-29, 1) / rate
    ticks = np.arange(0, 54, 0.10)
    heights = np.array([0.46, -0.20, 0.26, 1.15, 0.42, 1.10, 0.64, -0.15, 0.48])
    positions = np.r_[0, np.repeat(hold_leans, 4)]
    starts = np.arange(len(heights)) * 6
    knots = np.column_stack((starts, starts + 4)).ravel()
    truth = np.interp(ticks, knots, np.repeat(heights, 2))
    breath = np.interp(stamps, knots, np.repeat(heights, 2))
    side = np.interp(stamps, knots, np.repeat(positions, 2))
    since_hold = ticks[:, None] - starts
    steady = (since_hold >= 1) & (since_hold < 4)
    early = steady & (since_hold < 2)
    late = steady & (since_hold >= 3)
    same_lean = np.diff(positions) == 0
    jitter, side_jitter = (
        (0, 0) if rng is None else
        (rng.normal(0, noise, breath.shape), rng.normal(0, noise / 2, side.shape))
    )
    if forward_shift is not None:
        jitter = jitter + forward_shift(side)
    xyz = posture_range_samples(breath, side, scenario, jitter, side_jitter)
    scores = {}
    for key, model in readouts.items():
        if model is None:
            scores[key] = None
            continue
        signal = stream_replay(CausalReadout(model, rate), packets, stamps, xyz, ticks, 0)
        holds = np.array([np.mean(signal[mask]) for mask in steady.T])
        error = holds[1:] - heights[1:]
        gains = np.diff(holds)[same_lean] / np.diff(heights)[same_lean]
        drift = [np.mean(signal[end]) - np.mean(signal[start])
                 for start, end in zip(early.T[1:], late.T[1:], strict=True)]
        scores[key] = {
            "signed_r": float(np.corrcoef(truth, signal)[0, 1]),
            "worst_hold_error": float(np.max(np.abs(error))),
            "hold_rmse": float(np.sqrt(np.mean(error**2))),
            "min_same_lean_gain": float(np.min(gains)),
            "max_same_lean_gain": float(np.max(gains)),
            "max_hold_drift": float(np.max(np.abs(drift))),
        }
    return scores


def synthetic_posture_range_report():
    """Compare extrapolation and measured anchors on identical four-second holds."""
    leans = dict(zip(POSTURE_PROMPTS, (0.03, -0.03, 0.017, -0.017), strict=True))
    setup_levels = (0, 0.5, 1)
    jitter = np.linspace(-0.0002, 0.0002, 31)
    rng = np.random.default_rng(6924)

    def sweep(strength, scenario, noise=0):
        return [
            {
                cue: posture_range_samples(
                    level, amount * strength, scenario,
                    jitter + rng.normal(0, noise, len(jitter)),
                    rng.normal(0, noise / 2, len(jitter)),
                )
                for cue, amount in leans.items()
            }
            for level in setup_levels
        ]

    upright = [posture_range_samples(level, 0, "saturation", jitter) for level in setup_levels]
    fitted, chosen = fit_balanced_posture(
        upright, sweep(1, "saturation"), upright, sweep(0.8, "saturation")
    )
    depth = fitted["depth"]
    readouts = {
        "direct": fitted["direct"],
        "single_correction": fitted["single"],
        "setup_choice": fitted[chosen["selected"]],
        **{
            name: SimpleNamespace(level=partial(
                guarded_posture_extension, depth, blend=blend, keep_relative_slopes=relative
            ))
            for name, blend, relative in (
                ("continue_midpoint", 1, False),
                ("guarded_extension", 1, True),
                ("half_guarded_extension", 0.5, True),
            )
        },
    }
    result = {}
    stress = {}
    for name, scenario, noise in (
        ("saturation", "saturation", 0),
        ("common_shift", "common_shift", 0),
        ("depth_coupling", "depth_coupling", 0),
        ("asymmetric_shift", "asymmetric_shift", 0),
        ("curved_with_noise", "curved_shift", 0.001),
        ("coupling_with_high_noise", "depth_coupling", 0.009),
    ):
        near, far = sweep(1, scenario, noise), sweep(2.2, scenario, noise)
        near_repeat, far_repeat = sweep(0.82, scenario, noise), sweep(1.82, scenario, noise)
        wide, repeat_check = fit_two_lean_sizes(
            upright, near, far, upright, near_repeat, far_repeat
        )
        alternatives = {
            **readouts, "wider_setup": wide[repeat_check["wider_selected"]],
            "two_lean_sizes": wide["two_lean_sizes"],
        }
        destination = stress if noise else result
        destination[name] = {
            "wider_selected": repeat_check["wider_selected"],
            "combined_repeat_selected": repeat_check["selected"],
            "two_lean_sizes_repeat": repeat_check["validation"]["two_lean_sizes"],
            "two_lean_sizes_fit_error": repeat_check["table_setup_error"],
            "scores": score_posture_range_readouts(alternatives, scenario, noise=noise, rng=rng),
        }
    return {"standard_selected": chosen["selected"], "scenarios": result, "stress_scenarios": stress}


def synthetic_lean_repeatability_report():
    """Change the correlation of pose errors across marks without changing their marginal size."""
    rng = np.random.default_rng(6925)
    drift_rng = np.random.default_rng(719)
    levels = (0, 0.5, 1)
    leans = dict(zip(POSTURE_PROMPTS, (0.03, -0.03, 0.017, -0.017), strict=True))
    scales = (1, 2.2, 0.82, 1.82)
    scenario = "curved_shift"
    upright = [posture_range_samples(level, 0, scenario, np.linspace(-0.0004, 0.0004, 31))
               for level in levels]
    conditions = {}
    pairs = 24
    for side_sd, forward_sd in ((0.003, 0), (0.006, 0), (0.006, 0.001), (0.006, 0.0025)):
        runs = {"reacquire_each_level": [], "stay_in_lean": [], "stay_in_lean_with_drift": []}
        for _ in range(pairs):
            pose_error = rng.normal(size=(4, 3, 4, 2))
            depth_bias = rng.normal(0, 0.012, (4, 3, 4))
            forward_noise = rng.normal(0, 0.00050, (4, 3, 4, 31))
            side_noise = rng.normal(0, 0.00035, (4, 3, 4, 31))
            shared = np.repeat(pose_error[:, 1:2], 3, axis=1)
            offsets_by_mode = {
                "reacquire_each_level": pose_error,
                "stay_in_lean": shared,
                "stay_in_lean_with_drift": np.sqrt(0.75) * shared
                + np.sqrt(0.25) * drift_rng.normal(size=pose_error.shape),
            }
            for mode, offsets in offsets_by_mode.items():
                sweeps = [
                    [
                        {
                            cue: posture_range_samples(
                                level + depth_bias[phase, height, i],
                                amount * scale + side_sd * offsets[phase, height, i, 0],
                                scenario,
                                forward_sd * offsets[phase, height, i, 1] + forward_noise[phase, height, i],
                                side_noise[phase, height, i],
                            )
                            for i, (cue, amount) in enumerate(leans.items())
                        }
                        for height, level in enumerate(levels)
                    ]
                    for phase, scale in enumerate(scales)
                ]
                near, far, repeat_near, repeat_far = sweeps
                models, setup = fit_two_lean_sizes(upright, near, far, upright, repeat_near, repeat_far)
                chosen = setup["selected"]
                scores = score_posture_range_readouts({chosen: models[chosen]}, scenario)[chosen]
                spans = setup["side_tilt_span_rad_by_lean"]
                runs[mode].append({
                    "mapping": chosen,
                    "table_available": models["two_lean_sizes"] is not None,
                    "max_setup_side_tilt_span_rad": max(max(mark.values()) for mark in spans.values()),
                    **scores,
                })
        conditions[f"{side_sd:g},{forward_sd:g}"] = {
            mode: {
                "table_available": sum(row["table_available"] for row in rows),
                "table_selected": sum(row["mapping"] == "two_lean_sizes" for row in rows),
                "r_at_least_0_90_and_gain_at_least_0_80": sum(
                    row["signed_r"] >= 0.90 and row["min_same_lean_gain"] >= 0.80 for row in rows
                ),
                "medians": {
                    key: float(np.median([row[key] for row in rows]))
                    for key in ("signed_r", "worst_hold_error", "min_same_lean_gain", "max_setup_side_tilt_span_rad")
                },
                "runs": rows,
            }
            for mode, rows in runs.items()
        }
    return {"pairs_per_condition": pairs, "by_side_and_forward_pose_sd_rad": conditions}


def synthetic_short_repeat_report():
    """Use identical fits and vary only the independent posture checks used to select feedback."""
    rng = np.random.default_rng(6928)
    levels = (0, 0.5, 1)
    cues = tuple(POSTURE_PROMPTS)
    leans = dict(zip(cues, (0.03, -0.03, 0.017, -0.017), strict=True))
    scenario = "curved_shift"
    upright = [posture_range_samples(level, 0, scenario, np.linspace(-0.0004, 0.0004, 31))
               for level in levels]
    pair_count = 24
    error_margin = 0.04
    conditions = {}
    for name, center, width, amplitude, hold_leans in (
        ("stable", 0, 1, 0, (0.018, -0.021)),
        ("broad_positive", 0.018, 0.011, -0.014, (0.018, -0.021)),
        ("broad_negative", -0.021, 0.011, 0.014, (0.018, -0.021)),
        ("near_left", 0.014, 0.004, -0.015, (0.014, -0.021)),
        ("near_forward", 0.0245, 0.004, -0.015, (0.0245, -0.021)),
    ):
        def pitch_shift(side, center=center, width=width, amplitude=amplitude):
            return amplitude * np.exp(-((side - center) / width)**2)

        observations = []
        for _ in range(pair_count):
            pose_error = rng.normal(size=(4, 4, 2))
            depth_bias = rng.normal(0, 0.006, (4, 3, 4))
            forward_noise = rng.normal(0, 0.00050, (4, 3, 4, 31))
            side_noise = rng.normal(0, 0.00035, (4, 3, 4, 31))
            sweeps = []
            for phase, strength in enumerate((1, 2.2, 0.82, 1.82)):
                sizes = [
                    (cue, i, amount * strength + 0.0015 * pose_error[phase, i, 0])
                    for i, (cue, amount) in enumerate(leans.items())
                ]
                sweeps.append([
                    {
                        cue: posture_range_samples(
                            level + depth_bias[phase, height, i], side, scenario,
                            forward_noise[phase, height, i] + 0.0003 * pose_error[phase, i, 1]
                            + (pitch_shift(side) if phase >= 2 else 0),
                            side_noise[phase, height, i],
                        )
                        for cue, i, side in sizes
                    }
                    for height, level in enumerate(levels)
                ])
            near, far, repeat_near, repeat_far = sweeps
            models, full = fit_two_lean_sizes(upright, near, far, upright, repeat_near, repeat_far)
            far_only = validate_posture_repeats(models, upright, combine_posture_repeats(None, repeat_far))
            skip_near = not correction_can_still_pass(far_only)
            choices = {
                "full": full["selected"],
                "far_only": far_only["selected"],
                "stop_failed_repeat": "direct" if skip_near else full["selected"],
            }
            for tag, pair in (("near_forward_back", cues[:2]), ("near_left_right", cues[2:])):
                subset = [{cue: captures[cue] for cue in pair} for captures in repeat_near]
                repeat = combine_posture_repeats(subset, repeat_far)
                choices[tag] = validate_posture_repeats(models, upright, repeat)["selected"]
            scores = score_posture_range_readouts(
                {key: models[key] for key in {"direct", *choices.values()}}, scenario,
                hold_leans=hold_leans, forward_shift=pitch_shift,
            )
            observations.append({
                "choices": choices, "skipped_near": skip_near, "scores": scores,
            })

        conditions[name] = {
            "skipped_near": sum(row["skipped_near"] for row in observations),
            "summary": {
                method: {
                    "selected_as_full": sum(
                        row["choices"][method] == row["choices"]["full"] for row in observations
                    ),
                    "worse_than_direct_by_margin": sum(
                        row["scores"][row["choices"][method]]["worst_hold_error"]
                        > row["scores"]["direct"]["worst_hold_error"] + error_margin
                        for row in observations
                    ),
                    "median_worst_hold_error": float(np.median([
                        row["scores"][row["choices"][method]]["worst_hold_error"] for row in observations
                    ])),
                }
                for method in choices
            },
            "runs": observations,
        }
    return {"paired_setups_per_condition": pair_count, "worse_by_setup_spans": error_margin,
            "conditions": conditions}


def report(data, replay):
    trials = load_trials(replay)
    outcomes = {setting: [] for setting in SETTINGS}
    failures = {setting: {} for setting in SETTINGS}
    for inputs, scored in pilot_inputs(data, trials, with_raw=True):
        packet, _, _, windows, clock, _, (stamps, xyz, rate) = inputs
        stamps = stamps.reshape(len(packet), -1)
        axes = xyz.reshape(len(packet), -1, 3)
        setup_start = windows[0][-2]
        pilot = scored[0][0].pilot
        for delay, smoothing in SETTINGS:
            setting = delay, smoothing
            try:
                calibration = proxy_anchors(packet, axes, setup_start, delay)
            except ValueError as error:
                failures[setting][pilot] = str(error)
                continue
            reader = CausalReadout(calibration, rate, smoothing_s=smoothing)
            emitted = stream_replay(
                reader, packet, stamps, axes, clock, setup_start + 20
            )
            for trial, indices in scored:
                estimates = emitted[indices, None]
                if not np.isfinite(estimates).all():
                    raise ValueError(
                        "No complete output on the shared pilot scoring interval"
                    )
                measure = vernier_scores(
                    trial.references[trial.score_span, 1], estimates
                )[0]
                outcomes[setting].append((trial, measure))
    result = {}
    for setting, data_rows in outcomes.items():
        result[str(setting)] = {"setup_failures": failures[setting]}
        if failures[setting]:
            continue
        observed, measures = zip(*data_rows, strict=True)
        matrix = np.asarray(measures)
        for name, indices in (
            ("development", [i for i, t in enumerate(observed) if t.repeat <= 4]),
            ("reserved", [i for i, t in enumerate(observed) if t.repeat >= 5]),
        ):
            result[str(setting)][name] = {
                "trials": len(indices),
                "scores": dict(
                    zip(
                        OUTCOMES,
                        balanced(matrix, observed, indices).tolist(),
                        strict=True,
                    )
                ),
            }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument("--simulate-posture-setup", action="store_true")
    cli.add_argument("--simulate-lean-repeatability", action="store_true")
    cli.add_argument("--simulate-short-repeat", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(1):
        results = report(args.data, args.replay)
        if args.simulate_posture_setup:
            results["simulated_posture_setup"] = synthetic_posture_report()
            results["simulated_depth_posture_setup"] = synthetic_posture_report(
                depth_check=True
            )
            results["simulated_balanced_posture_setup"] = synthetic_posture_report(
                balanced_setup=True
            )
            results["simulated_balanced_posture_range"] = synthetic_posture_range_report()
        if args.simulate_lean_repeatability:
            results["simulated_lean_repeatability"] = synthetic_lean_repeatability_report()
        if args.simulate_short_repeat:
            results["simulated_short_repeat"] = synthetic_short_repeat_report()
        print(json.dumps(results, indent=2, allow_nan=False))
