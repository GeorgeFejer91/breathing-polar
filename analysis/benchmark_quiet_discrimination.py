# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Can causal H10 histories distinguish belt-quiet intervals from small uncued moves?"""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, read_pilots, summarize, uncued_pace
from benchmark_marked_rest_offset import interval
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_only import packet_grid
from benchmark_quiet_levels import TICKS, level_windows
from benchmark_quiet_packet_band import minimum_width_trace, quantile_width
from benchmark_rest_breaks import rest_breaks
from numpy.lib.stride_tricks import sliding_window_view
from polar_repeat_setup import MAX_AGE, unit
from polar_stage_centers import packet_static_level
from reconstruct_pilot_feedback import ROOT, read_recording
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from verify_rest_gain_live import incremental_parent

HISTORIES = (20, 40)
METHODS = ("tilt spread", "linear motion summary", "nonlinear three-axis history")
FIXED = "fixed 0.8 timing"
GATES = ("selected donor gate", "four-second nonlinear gate", "two-second linear gate")
STATIC = "same calibration, no timing"


def normalized_axes(timeline, tracker, settings):
    """Use Polar-only setup to put the two wearers in a common tilt and magnitude scale."""
    t = timeline
    along = unit(tracker.direction)
    axes = tracker.tangent @ np.column_stack((along, [-along[1], along[0]]))
    vector, fresh, _ = packet_grid(t.packet, t.xyz, t.clock, max_age=MAX_AGE)

    def project(xyz):
        return np.column_stack((unit(xyz) @ axes, np.linalg.norm(xyz, axis=1)))

    start = t.windows[settings["gain_setup_trial"] - 1][-2]
    samples = project(t.xyz[(t.packet >= start) & (t.packet < start + 20)])
    if len(samples) < 30:
        raise ValueError("Both normal setup breaths are required")
    spread = np.ptp(np.quantile(samples, (0.05, 0.95), axis=0), axis=0)
    spread = np.maximum(spread, [0.001, 0.001, 0.001])
    return np.where(fresh[:, None], project(vector) / spread, np.nan)


def classify_reference(belt):
    """Use distinct labels for steady and small rather than label uncertain windows."""
    step = np.median(belt[:, -5:], axis=1) - np.median(belt[:, :5], axis=1)
    spread = np.ptp(np.quantile(belt, (0.05, 0.95), axis=1), axis=0)
    steady = (abs(step) < 0.05) & (spread <= 0.10)
    small = (abs(step) >= 0.05) & (abs(step) < 0.20)
    return (steady | small), steady


def features(windows, ticks):
    """Use only the last ticks of each window, without the absolute starting height."""
    path = windows[:, -ticks:]
    spread = np.ptp(np.quantile(path, (0.05, 0.95), axis=1), axis=0)
    summary = np.column_stack(
        (
            spread,
            np.sum(abs(np.diff(path, axis=1)), axis=1),
            abs(np.median(path[:, -5:], axis=1) - np.median(path[:, :5], axis=1)),
        )
    )
    centered = path - np.median(path[:, :5], axis=1, keepdims=True)
    return {
        METHODS[0]: spread[:, 0],
        METHODS[1]: summary,
        METHODS[2]: np.column_stack((summary, centered.reshape(len(path), ticks * 3))),
    }


def window_groups(streams, timeline, belt, axes):
    t = timeline
    rest = rest_breaks(*streams["markers"][:2], t.windows, streams["stim"][0])
    periods = [(str(n), a, b) for n, a, b, _ in rest] + [
        ("final", *t.periods["post_baseline"])
    ]
    groups = {"development": [], "reserved": []}
    for name, start, stop in periods:
        full = interval(t.clock, start, stop)
        time = t.clock[full] - start
        ref = belt[full]
        polar = axes[full]
        draft = level_windows(
            name,
            stop - start,
            time,
            ref,
            polar[:, 0],
            streams["Respiration"][0] - start,
            t.packet - start,
            5 if name == "9" else TICKS,
        )
        starts = np.array(
            [w.first for w in draft if w.start_s >= 10 and np.isfinite(w.mae)],
            dtype=int,
        )
        indices = starts[:, None] + np.arange(TICKS)
        eligible, quiet = classify_reference(ref[indices])
        correct = polar[indices[eligible]]
        if not np.isfinite(correct).all():
            raise ValueError("Incomplete three-axis history")
        groups["development" if name == "9" else "reserved"].append(
            (correct, quiet[eligible])
        )
    return groups


def scores(model, values):
    return -values if model is None else model.decision_function(values)


def decision_threshold(prediction, quiet):
    """Set a strict threshold that protects at least 90% of donor small moves."""
    values = np.sort(prediction[~quiet])
    return float(np.nextafter(values[-1 - len(values) // 10], np.inf))


def fit_models(path, quiet):
    if np.unique(quiet).size != 2:
        raise ValueError(
            "The training break needs both quiet and small-movement observations"
        )
    result = {}
    for ticks in HISTORIES:
        for name, values in features(path, ticks).items():
            model = None
            if name == METHODS[1]:
                model = make_pipeline(
                    StandardScaler(), LogisticRegression(class_weight="balanced")
                )
            if name == METHODS[2]:
                model = make_pipeline(
                    StandardScaler(), SVC(C=1, class_weight="balanced")
                )
            if model is not None:
                model.fit(values, quiet)
            pred = scores(model, values)
            threshold = decision_threshold(pred, quiet)
            width = max(0.05, float(np.std(pred)))
            result[ticks, name] = (model, threshold, width)
    return result


def classifier_metrics(pred, quiet, threshold):
    labels = pred >= threshold
    return {
        "auc": float(roc_auc_score(quiet, pred)),
        "quiet_available": int(quiet.sum()),
        "recognized_quiet": int((labels & quiet).sum()),
        "small_movements_available": int((~quiet).sum()),
        "small_movements_treated_as_quiet": int((labels & ~quiet).sum()),
    }


def joined(groups):
    path, quiet = zip(*groups, strict=True)
    return np.concatenate(path), np.concatenate(quiet)


def attenuation(features_per_tick, method, model):
    model, threshold, width = model
    pred = scores(model, features_per_tick[method])
    return 0.8 * np.clip((pred - threshold) / width, 0, 1)


def oracle_mixture(rests):
    """Compare constant and freely changing mixtures with hindsight."""
    quiet = np.concatenate([rest["quiet_samples"] for rest in rests])
    reference = np.concatenate([rest["quiet_reference"] for rest in rests])
    static, full = quiet[:, :, -1], quiet[:, :, 0]
    weights = np.linspace(0, 1, 101)
    bank = static[:, :, None] + (full - static)[:, :, None] * weights
    widths = np.ptp(np.quantile(bank, (0.05, 0.95), axis=1), axis=0)
    best = np.min(widths, axis=1)
    lo, hi = np.minimum(static, full), np.maximum(static, full)
    arbitrary = np.array(
        [
            quantile_width(minimum_width_trace(a, b)[0])
            for a, b in zip(lo, hi, strict=True)
        ]
    )
    if np.any(arbitrary > best + 1e-12):
        raise ValueError(
            "The unconstrained interpolation must do at least as well as a constant mixture"
        )
    height_floor = np.mean(abs(np.clip(reference, lo, hi) - reference), axis=1)
    extra = []
    for floor, ceiling, width in zip(lo, hi, arbitrary, strict=True):
        if width <= 0.10:
            extra.append(0.0)
            continue
        left, right = 0.0, np.max(ceiling) - np.min(floor)
        for _ in range(24):
            margin = (left + right) / 2
            trace, _ = minimum_width_trace(floor - margin, ceiling + margin)
            if quantile_width(trace) <= 0.10:
                right = margin
            else:
                left = margin
        extra.append(float(right))
    return {
        "known_quiet_windows": len(best),
        "current_pass": int((widths[:, -1] <= 0.10).sum()),
        "direct_pass": int((widths[:, 0] <= 0.10).sum()),
        "best_in_hindsight_pass": int((best <= 0.10).sum()),
        "median_best_width": float(np.median(best)),
        "best_per_tick_pass": int((arbitrary <= 0.10).sum()),
        "best_per_tick_median_width": float(np.median(arbitrary)),
        "best_per_tick_median_height_mae": float(np.median(height_floor)),
        "additional_margin_to_reach_quiet": extra,
    }


def report(data, replay):
    setup = json.loads((replay / "pilot-rest-gain.json").read_bytes())["pilots"]
    people = []
    for i, folder in enumerate(sorted(data.glob("*/metadata.json")), 1):
        streams = read_recording(folder.parent)
        t, belt = prepare_baselines(streams)
        _, tracker = incremental_parent(t)
        people.append(
            window_groups(streams, t, belt, normalized_axes(t, tracker, setup[str(i)]))
        )
    if len(people) != 2:
        raise ValueError("Expected the two pilot recordings")
    fits = [fit_models(*joined(person["development"])) for person in people]
    classification = []
    selected = []
    training = []
    for wearer, person in enumerate(people):
        path, quiet = joined(person["reserved"])
        donor = 1 - wearer
        trial = {}
        donor_path, donor_quiet = joined(people[donor]["development"])
        training.append(
            {
                "donor": donor + 1,
                "quiet": int(donor_quiet.sum()),
                "small": int((~donor_quiet).sum()),
            }
        )
        donor_ranks = {}
        for key, (model, threshold, _width) in fits[donor].items():
            ticks, name = key
            pred = scores(model, features(path, ticks)[name])
            trial[f"{ticks / 10:g} s {name}"] = classifier_metrics(
                pred, quiet, threshold
            )
            # There is only one development rest per donor. Choose by
            # its training sensitivity, then audit on the other wearer.
            on_donor = scores(model, features(donor_path, ticks)[name])
            m = classifier_metrics(on_donor, donor_quiet, threshold)
            donor_ranks[key] = (
                m["recognized_quiet"],
                -m["small_movements_treated_as_quiet"],
                -ticks,
            )
        selected.append(max(donor_ranks, key=donor_ranks.get))
        classification.append(trial)

    pilot_index = 0

    def build(_streams, timeline, parent, tracker, settings):
        nonlocal pilot_index
        axes = normalized_axes(timeline, tracker, settings)
        latest, fresh, _ = packet_grid(
            timeline.packet, timeline.xyz, timeline.clock, max_age=MAX_AGE
        )
        full = settings["gain"] * parent
        static = np.where(
            fresh & np.isfinite(full),
            settings["gain"] * packet_static_level(tracker, latest),
            np.nan,
        )
        waves = [full, static + 0.8 * (full - static)]
        for ticks, method in (
            selected[pilot_index],
            (40, METHODS[2]),
            (20, METHODS[1]),
        ):
            path = sliding_window_view(axes, ticks, axis=0).transpose(0, 2, 1)
            ready = np.isfinite(path).all(axis=(1, 2))
            correction = np.zeros(len(full))
            tick = ticks - 1 + np.flatnonzero(ready)
            correction[tick] = attenuation(
                features(path[ready], ticks),
                method,
                fits[1 - pilot_index][ticks, method],
            )
            waves.append(full - correction * (full - static))
        waves.append(static)
        pilot_index += 1
        return np.column_stack(waves)

    names = (BASE, FIXED, *GATES, STATIC)
    pilots = read_pilots(data, replay, build, chronological=True)
    reserved, rests = summarize(pilots, development=False, names=names)
    for col, name in enumerate(names):
        reserved[name]["uncued_pace"] = uncued_pace(rests, col)
    return {
        "selected_donor_models": selected,
        "training_by_receiver": training,
        "classification_by_receiver": classification,
        "reserved_feedback": reserved,
        "oracle_mixture": oracle_mixture(rests),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
