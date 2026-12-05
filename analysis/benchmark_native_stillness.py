# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test whether native H10 packet motion distinguishes quiet from small changes."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    DIRECT,
    read_pilots,
    summarize,
    uncued_pace,
)
from benchmark_packet_coupling import levels as vibration_levels
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_only import packet_grid
from benchmark_quiet_discrimination import (
    METHODS,
    classifier_metrics,
    decision_threshold,
    features,
    joined,
    normalized_axes,
    window_groups,
)
from benchmark_quiet_levels import PRIMARY
from benchmark_vibration_frame import gravity_frame
from benchmark_vibration_motion import signed_travel
from numpy.lib.stride_tricks import sliding_window_view
from polar_repeat_setup import HZ, MAX_AGE, unit
from polar_stage_centers import packet_static_level
from polar_vibration import REPLAY_RECIPE, describe, spectral_matrices
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT, read_recording
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from verify_rest_gain_live import incremental_parent

HISTORY = 2 * HZ
CORRECTED = "vibration-corrected tilt"
MEAN, TRAVEL, VIBRATION, BOTH = VARIANTS = (
    "packet mean only",
    "mean plus native movement",
    "mean plus native vibration",
    "mean plus both native cues",
)
NAMES = (BASE, DIRECT, CORRECTED, *VARIANTS)


def packet_detail(samples, axle, hz):
    """Separately describe directed travel and detrended vibration in a local gravity frame."""
    if samples.ndim != 3 or samples.shape[1:] != (PACKET_SAMPLES, 3) or hz != 100:
        raise ValueError("Expected complete 36-row 100 Hz packets")
    local = gravity_frame(samples.mean(axis=1), axle)
    thirds = np.median(samples.reshape(-1, 3, 12, 3), axis=2)
    travel = np.column_stack(
        [signed_travel((thirds @ local)[:, :, axis]) for axis in range(3)]
    )
    energy = spectral_matrices(samples, hz)
    vibration = describe(local.transpose(0, 2, 1) @ energy @ local)
    return np.column_stack((np.log1p(1000 * np.abs(travel)), vibration))


def measured_features(streams, timeline, tracker, settings):
    time, raw, rate = streams["Accelerometer"]
    np.testing.assert_array_equal(
        time[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], timeline.packet
    )
    along = unit(tracker.direction)
    axle = tracker.tangent @ [-along[1], along[0]]
    detail = packet_detail(raw.reshape(-1, PACKET_SAMPLES, 3) / 1000, axle, rate)
    begin = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = (timeline.packet >= begin) & (timeline.packet < begin + 20)
    if setup.sum() < 30:
        raise ValueError("Need both normal setup breaths of native data")
    detail -= np.median(detail[setup], axis=0)
    aligned, fresh, _ = packet_grid(
        timeline.packet, detail, timeline.clock, max_age=MAX_AGE
    )
    return np.column_stack(
        (
            normalized_axes(timeline, tracker, settings),
            np.where(fresh[:, None], aligned, np.nan),
        )
    )


def window_features(path):
    mean_history = features(path[:, :, :3], HISTORY)[METHODS[1]]
    native = np.median(path[:, -HISTORY:, 3:], axis=1)
    return {
        MEAN: mean_history,
        TRAVEL: np.column_stack((mean_history, native[:, :3])),
        VIBRATION: np.column_stack((mean_history, native[:, 3:])),
        BOTH: np.column_stack((mean_history, native)),
    }


def fit_detectors(path, quiet):
    result = {}
    for name, design in window_features(path).items():
        model = make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced")
        )
        model.fit(design, quiet)
        score = model.decision_function(design)
        result[name] = (
            model,
            decision_threshold(score, quiet),
            max(0.05, float(np.std(score))),
        )
    return result


def apply_gate(direct, corrected, attenuation):
    """Keep the direct level and soften only the timing correction."""
    return direct + (1 - attenuation) * (corrected - direct)


def feedback(streams, timeline, parent, tracker, settings, fits):
    base, corrected = vibration_levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    ).T
    latest, fresh, _ = packet_grid(
        timeline.packet, timeline.xyz, timeline.clock, max_age=MAX_AGE
    )
    direct = settings["gain"] * packet_static_level(tracker, latest)
    direct = np.where(fresh & np.isfinite(base), direct, np.nan)
    axes = measured_features(streams, timeline, tracker, settings)
    path = sliding_window_view(axes, HISTORY, axis=0).transpose(0, 2, 1)
    setup_end = timeline.windows[settings["gain_setup_trial"] - 1][-1]
    ready = np.isfinite(path).all(axis=(1, 2)) & (
        timeline.clock[HISTORY - 1 :] >= setup_end
    )
    indices = HISTORY - 1 + np.flatnonzero(ready)
    result = [base, direct, corrected]
    for name, design in window_features(path[ready]).items():
        model, threshold, width = fits[name]
        suppression = np.zeros(len(base))
        suppression[indices] = 0.8 * np.clip(
            (model.decision_function(design) - threshold) / width, 0, 1
        )
        result.append(apply_gate(direct, corrected, suppression))
    return np.column_stack(result)


def report(data, replay):
    settings = json.loads((replay / "pilot-rest-gain.json").read_bytes())["pilots"]
    files = sorted(data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected the two original Polar and Vernier recordings")
    wearers = []
    for pilot, file in enumerate(files, 1):
        streams = read_recording(file.parent)
        timeline, belt = prepare_baselines(streams)
        _, tracker = incremental_parent(timeline)
        bank = measured_features(streams, timeline, tracker, settings[str(pilot)])
        wearers.append(window_groups(streams, timeline, belt, bank))
    fits = [fit_detectors(*joined(person["development"])) for person in wearers]
    classification = []
    for i, wearer in enumerate(wearers):
        path, quiet = joined(wearer["reserved"])
        result = {}
        for variant, design in window_features(path).items():
            model, threshold, _ = fits[1 - i][variant]
            scores = model.decision_function(design)
            result[variant] = classifier_metrics(scores, quiet, threshold)
            # Use reserved labels only for this ranking diagnostic, never for a feedback gate.
            threshold = decision_threshold(scores, quiet)
            marked_quiet = scores >= threshold
            result[variant]["reserved_10pct_error_budget"] = {
                "recognized_quiet": int((marked_quiet & quiet).sum()),
                "small_movements_treated_as_quiet": int((marked_quiet & ~quiet).sum()),
            }
        classification.append(result)

    donor = iter(reversed(fits))

    def build(streams, timeline, parent, tracker, settings):
        return feedback(streams, timeline, parent, tracker, settings, next(donor))

    pilots = read_pilots(data, replay, build, chronological=True)
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    for col, name in enumerate(NAMES):
        reserved[name]["uncued_pace"] = uncued_pace(rests, col)
        reserved[name]["quiet_and_close"] = sum(
            int(
                (
                    (r["motion"][:, col] <= PRIMARY) & (r["errors"][:, col] <= PRIMARY)
                ).sum()
            )
            for r in rests
        )
    return {
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "classification_by_receiver": classification,
        "reserved_feedback": reserved,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
