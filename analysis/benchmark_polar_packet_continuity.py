# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Compare drift within H10 packets with drift between them on a common causal clock."""

import argparse
import json
from functools import partial
from itertools import pairwise
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import pilot_data, replay_with_marked_rest, summarize
from benchmark_marked_rest_offset import interval
from benchmark_native_stillness import BOTH as LEGACY_BOTH
from benchmark_native_stillness import HISTORY, measured_features, window_features
from benchmark_native_stillness import MEAN as LEGACY_MEAN
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_polar_envelope_selector import impose_change_limits
from benchmark_polar_only import packet_grid
from benchmark_polar_pose_steps import HALF_STEP_METHOD, NAMES, pilot_readout
from benchmark_quiet_discrimination import (
    classifier_metrics,
    decision_threshold,
    joined,
    window_groups,
)
from benchmark_quiet_levels import PRIMARY
from benchmark_quiet_packet_band import minimum_width_trace, quantile_width
from numpy.lib.stride_tricks import sliding_window_view
from polar_pose_step import pose_midpoint_setup
from polar_repeat_setup import MAX_AGE, unit
from polar_stage_centers import packet_static_level
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT, read_recording
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from verify_rest_gain_live import incremental_parent

BASE = "sideways half correction with fixed midpoint"
STATIC = "same correction, static tilt"
MEAN, NATIVE, CONTINUITY, BOTH = VARIANTS = (
    "packet means",
    "means and native magnitudes",
    "means and packet continuity",
    "means, native magnitudes and packet continuity",
)
FEATURE_COUNT = 8
PACKET_WINDOWS = (3, 5)
STATIC_FRACTIONS = (0.25, 0.5)
FIXED = tuple(f"{value:.0%} static tilt" for value in STATIC_FRACTIONS)


def continuity_features(stamps, data, rate, count):
    """Fit the same vector motion inside packets and across the packet means."""
    dt = np.diff(stamps)
    if data.shape[0] != len(stamps) or not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("Expected complete samples with ordered packet times")
    result = np.full((len(stamps), FEATURE_COUNT), np.nan)
    native_time = (np.arange(data.shape[1]) - (data.shape[1] - 1) / 2) / rate
    bounds = np.r_[0, np.flatnonzero(dt > MAX_AGE) + 1, len(dt) + 1]
    for lo, hi in pairwise(bounds):
        if hi - lo < count:
            continue
        samples = data[lo:hi]
        # Remove a fixed anchor before averaging so stationary input gives zero drift.
        local = samples - samples[0, 0]
        means = local.mean(axis=1)
        within = samples - samples[:, :1]
        within -= within.mean(axis=1, keepdims=True)
        date = stamps[lo:hi] - stamps[lo]
        dates = sliding_window_view(date, count)
        centered = dates - dates.mean(axis=1, keepdims=True)
        blocks = sliding_window_view(means, count, axis=0).transpose(0, 2, 1)
        blocks = blocks - blocks[:, :1]
        between = (
            np.einsum("ni,nij->nj", centered, blocks)
            / np.sum(centered**2, axis=1)[:, None]
        )
        local_slope = (native_time @ within) / (native_time @ native_time)
        speed = sliding_window_view(local_slope, count, axis=0).mean(axis=-1)
        jumps = np.diff(blocks, axis=1)
        residual = jumps - np.diff(dates, axis=1)[..., None] * speed[:, None]
        dispersed = sliding_window_view(within, count, axis=0).transpose(0, 3, 1, 2)
        native_error = (
            dispersed - native_time[None, None, :, None] * speed[:, None, None]
        )
        signed = np.where(
            between[:, 0] * speed[:, 0] > 0,
            np.minimum(abs(between[:, 0]), abs(speed[:, 0])),
            0,
        )
        result[lo + count - 1 : hi] = np.column_stack(
            (
                between[:, 0],
                speed[:, 0],
                abs(between[:, 0] - speed[:, 0]),
                np.sqrt(np.mean(residual[..., 0] ** 2, axis=1)),
                np.sqrt(np.mean(native_error[..., 0] ** 2, axis=(1, 2))),
                signed,
                np.linalg.norm(between[:, 1:], axis=1),
                np.linalg.norm(speed[:, 1:], axis=1),
            )
        )
    return result


def native_evidence(streams, timeline, tracker, settings):
    stamps, raw, rate = streams["Accelerometer"]
    if rate != 100:
        raise ValueError("Expected native 100 Hz H10 data")
    np.testing.assert_array_equal(
        stamps[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], timeline.packet
    )
    accel = raw.reshape(-1, PACKET_SAMPLES, 3) / 1000
    along = unit(tracker.direction)
    basis = tracker.tangent @ np.column_stack((along, [-along[1], along[0]]))
    data = np.concatenate(
        (unit(accel) @ basis, np.linalg.norm(accel, axis=-1)[..., None]), axis=-1
    )
    begin = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    select = (timeline.packet >= begin) & (timeline.packet < begin + 20)
    if select.sum() < max(PACKET_WINDOWS):
        raise ValueError("Need both normal setup breaths of Polar packets")
    spread = np.ptp(
        np.quantile(data[select].mean(axis=1), (0.05, 0.95), axis=0), axis=0
    )
    data /= np.maximum(spread, 0.001)
    legacy = measured_features(streams, timeline, tracker, settings)
    evidence = [
        continuity_features(timeline.packet, data, rate, count)
        for count in PACKET_WINDOWS
    ]
    latest, fresh, _ = packet_grid(
        timeline.packet, np.column_stack(evidence), timeline.clock, max_age=MAX_AGE
    )
    return np.column_stack(
        (legacy, np.where(fresh[:, None], latest, np.nan))
    ), legacy.shape[1]


def designs(path, split):
    old = window_features(path[:, :, :split])
    direct, combined = old[LEGACY_MEAN], old[LEGACY_BOTH]
    # Signed velocities are antisymmetric between a rise and a fall. The
    # detector should make the same quiet decision for equally sized motions.
    motion = np.median(abs(path[:, -HISTORY:, split:]), axis=1)
    return (
        direct,
        combined,
        np.column_stack((direct, motion)),
        np.column_stack((combined, motion)),
    )


def fit_detectors(path, quiet, split):
    models = []
    for design in designs(path, split):
        fit = make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced")
        )
        fit.fit(design, quiet)
        score = fit.decision_function(design)
        models.append(
            (fit, decision_threshold(score, quiet), max(0.05, float(np.std(score))))
        )
    return models


def gated_feedback(
    streams, timeline, parent, tracker, settings, features, split, donor
):
    pose = pilot_readout(streams, timeline, parent, tracker, settings, [])
    gain = settings["gain"]
    start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = interval(timeline.clock, start, start + 20)
    midpoint = pose_midpoint_setup(parent[setup], settings["first_rest"], gain)["shift"]
    base = pose[:, NAMES.index(HALF_STEP_METHOD)] + midpoint
    xyz, fresh, _ = packet_grid(
        timeline.packet, timeline.xyz, timeline.clock, max_age=MAX_AGE
    )
    static = np.where(fresh, gain * packet_static_level(tracker, xyz), np.nan)
    rest_static = replay_with_marked_rest(streams, timeline, parent, static, settings)
    direct = base + (rest_static - pose[:, 0])
    bank = np.column_stack((base, np.where(np.isfinite(direct), direct, base)))
    histories = sliding_window_view(features, HISTORY, axis=0).transpose(0, 2, 1)
    complete = np.isfinite(histories).all(axis=(1, 2))
    ticks = HISTORY - 1 + np.flatnonzero(complete)
    output = [
        base,
        bank[:, 1],
        *(base + fraction * (bank[:, 1] - base) for fraction in STATIC_FRACTIONS),
    ]
    for design, (fit, threshold, width) in zip(
        designs(histories[complete], split), donor, strict=True
    ):
        estimate = base.copy()
        weight = 0.8 * np.clip(
            (fit.decision_function(design) - threshold) / width, 0, 1
        )
        estimate[ticks] += weight * (bank[ticks, 1] - base[ticks])
        output.append(impose_change_limits(bank, estimate))
    return np.column_stack(output)


def simulation():
    time = np.arange(60) * 0.36
    inner_time = time[:, None] + np.arange(-35, 1) / 100
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.003, inner_time.shape)
    # All cases have the same packet means. Only the samples
    # between those means distinguish a constant drift from packet offsets.
    means = 0.06 * (inner_time.mean(axis=1) - 0.5)
    cases = {}
    for label, heights in (
        ("voluntary drift", 0.06 * (inner_time - 0.5)),
        ("level shifts between packets", means[:, None] + np.zeros_like(inner_time)),
        ("smooth tilt during a hold", 0.06 * (inner_time - 0.5)),
    ):
        height = heights + noise
        data = np.stack((height, height * 0, height * 0), axis=-1)
        scores = continuity_features(time, data, 100, PACKET_WINDOWS[1])[
            PACKET_WINDOWS[1] - 1 :
        ]
        cases[label] = {
            "median_between_rate": float(np.median(scores[:, 0])),
            "median_within_rate": float(np.median(scores[:, 1])),
            "median_supported_rate": float(np.median(scores[:, 5])),
        }
    return cases


def evaluate_detectors(path, quiet, split, models):
    results = {}
    for name, design, (fit, threshold, _) in zip(
        VARIANTS, designs(path, split), models, strict=True
    ):
        scores = fit.decision_function(design)
        metrics = classifier_metrics(scores, quiet, threshold)
        diagnostic = classifier_metrics(
            scores, quiet, decision_threshold(scores, quiet)
        )
        results[name] = {
            **metrics,
            "quiet_under_matched_10pct_budget": diagnostic["recognized_quiet"],
            "small_under_matched_10pct_budget": diagnostic[
                "small_movements_treated_as_quiet"
            ],
        }
    return results


def two_source_quiet_limits(rests):
    """Relax the step limit and find attainable steadiness and height separately."""
    width, height, joint_witness = [], [], []
    for rest in rests:
        for sample, reference in zip(
            rest["quiet_samples"], rest["quiet_reference"], strict=True
        ):
            low, high = sample[:, :2].min(axis=1), sample[:, :2].max(axis=1)
            steady, _ = minimum_width_trace(low, high)
            closest = np.clip(reference, low, high)
            width.append(quantile_width(steady))
            height.append(np.mean(abs(closest - reference)))
            joint_witness.append(
                quantile_width(closest) <= PRIMARY and height[-1] <= PRIMARY
            )
    return {
        "windows": len(width),
        "could_be_steady": int((np.asarray(width) <= PRIMARY).sum()),
        "could_match_height": int((np.asarray(height) <= PRIMARY).sum()),
        "upper_bound_joint_passes": int(
            ((np.asarray(width) <= PRIMARY) & (np.asarray(height) <= PRIMARY)).sum()
        ),
        "joint_passes_from_closest_height": int(np.sum(joint_witness)),
    }


def small_motion_agreement(rests):
    observed = np.concatenate([r["change"][:, :2] for r in rests])
    expected = np.concatenate([r["ref_change"] for r in rests])
    small = (abs(expected) >= 0.05) & (abs(expected) < 0.20)
    timed, static = (observed[small] * expected[small, None] > 0).T
    return {
        "windows": int(small.sum()),
        "both_correct": int((timed & static).sum()),
        "timing_only_correct": int((timed & ~static).sum()),
        "static_only_correct": int((~timed & static).sum()),
        "neither_correct": int((~timed & ~static).sum()),
    }


def report(data, replay):
    setups = json.loads((replay / "pilot-rest-gain.json").read_bytes())["pilots"]
    trials = [t for t in load_trials(replay) if t.repeat >= 2]
    people, models = [], []
    paths = sorted(data.glob("*/metadata.json"))
    if len(paths) != 2:
        raise ValueError("Expected the two original Polar pilot exports")
    for pilot, path in enumerate(paths, 1):
        streams = read_recording(path.parent)
        timeline, belt = prepare_baselines(streams)
        _, tracker = incremental_parent(timeline)
        settings = setups[str(pilot)]
        features, split = native_evidence(streams, timeline, tracker, settings)
        groups = window_groups(streams, timeline, belt, features)
        earlier, early_quiet = joined(groups["development"])
        models.append(fit_detectors(earlier, early_quiet, split))
        people.append((streams, settings, features, split, groups, early_quiet))
    measurements, same_wearer, training, playback = {}, {}, {}, []
    names = (BASE, STATIC, *FIXED, *VARIANTS)
    for p, (streams, settings, features, split, groups, early_quiet) in enumerate(
        people, 1
    ):
        donor = models[2 - p]
        path, quiet = joined(groups["reserved"])
        training[p] = {"windows": len(early_quiet), "quiet": int(early_quiet.sum())}
        measurements[p] = evaluate_detectors(path, quiet, split, donor)
        same_wearer[p] = evaluate_detectors(path, quiet, split, models[p - 1])
        first = min(t.number for t in trials if t.pilot == p and t.repeat >= 5)

        build = partial(gated_feedback, features=features, split=split, donor=donor)
        playback.append(
            pilot_data(
                streams,
                [
                    t
                    for t in trials
                    if t.pilot == p and (t.repeat >= 5 or t.number < first)
                ],
                settings,
                build_levels=build,
                fixed_columns=range(len(names)),
            )
        )
    paced, rests = summarize(playback, development=False, names=names)
    for col, method in enumerate(names):
        paced[method]["uncued_pace"] = pace_in_pilot_rests(rests, col)
        paced[method]["quiet_and_close"] = sum(
            int(
                (
                    (window["motion"][:, col] <= PRIMARY)
                    & (window["errors"][:, col] <= PRIMARY)
                ).sum()
            )
            for window in rests
        )
    return {
        "reserved_trials": sum(
            repeat >= 5 for trials, _ in playback for repeat, _ in trials
        ),
        "earlier_windows_by_donor": training,
        "classification_by_receiver": measurements,
        "diagnostic_same_wearer_earlier_vernier": same_wearer,
        "reserved_feedback": paced,
        "retrospective_relaxed_two_source_quiet_limits": two_source_quiet_limits(rests),
        "small_motion_agreement": small_motion_agreement(rests),
        "simulation": simulation(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
