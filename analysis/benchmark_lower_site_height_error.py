# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare transferable height maps and retrospective error limits at the lower site."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots
from benchmark_breath_error_components import ERROR_NAMES, error_terms, positive_affine
from benchmark_chest_array import (
    DEVELOPMENT,
    RESERVED,
    SOURCE_EXCLUSIONS,
    WINDOW,
    paired_depth_correlations,
)
from benchmark_lower_site_pilot_replay import (
    MARKED_LEAD_READOUT,
    NAMES,
    VIBRATION,
    build_levels,
)
from benchmark_lower_site_posture_budget import apply_case, prepare, waveform
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_signal_processing import HZ, ema
from reconstruct_pilot_feedback import ROOT, previous_indices
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits

MAX_LAG_TICKS = 6
MAPS = (
    "current scale",
    "shared center and gain",
    "shared scale and sideways tilt",
    "fixed center and limited gain",
)


def build_features(model, time, stamps, packets):
    observed = ema(packets[previous_indices(stamps, time)], 0.12)
    side = np.cross(model.center, model.tangent)
    side_angle = np.arctan2(observed @ side, observed @ model.center)
    side_span = side_angle / (model.high_angle - model.low_angle)
    return np.column_stack((waveform(model, time, stamps, packets) - 0.5, side_span))


def fit_shared(records, *, lateral):
    """Freeze a scale fitted across different people, weighted equally per person."""
    columns = 2 if lateral else 1
    inputs = []
    targets = []
    for reference, features in records:
        weight = 1 / np.sqrt(len(reference))
        inputs.append(
            np.column_stack((np.ones(len(reference)), features[:, :columns])) * weight
        )
        targets.append(reference * weight)
    lower = [-np.inf, 0.25, -1.0][: columns + 1]
    upper = [np.inf, np.inf, 1.0][: columns + 1]
    fitted = lsq_linear(
        np.concatenate(inputs), np.concatenate(targets), bounds=(lower, upper)
    )
    if not fitted.success:
        raise ValueError(fitted.message)
    return fitted.x if lateral else np.r_[fitted.x, 0.0]


def apply_map(features, parameters):
    return parameters[0] + features @ parameters[1:]


def fit_center_locked_gain(records):
    centered = [(y - y.mean(), x - x.mean(axis=0)) for y, x in records]
    gain = fit_shared(centered, lateral=False)[1]
    # Keep errors from the gain change within 0.10 spans up to one span
    # from center. The sample values themselves still have no output cap.
    return np.array([0.5, np.clip(gain, 0.90, 1.10), 0.0])


def hindsight(reference, source):
    """Use the same reference ticks for all lags, including the unshifted baseline."""
    lag = MAX_LAG_TICKS
    core = slice(lag, len(reference) - lag)
    reference = reference[core]
    fits = {
        offset: positive_affine(
            source[lag + offset : len(source) - lag + offset], reference
        )
        for offset in sorted(range(-lag, lag + 1), key=abs)
    }
    offset = min(fits, key=lambda offset: np.mean((fits[offset] - reference) ** 2))
    return reference, source[core], fits[0], fits[offset], offset


def scores(reference, estimate):
    result = dict(
        zip(OUTCOMES, vernier_scores(reference, estimate[:, None])[0], strict=True)
    )
    for direction, value in zip(
        ("rise", "fall"), paired_depth_correlations(reference, estimate), strict=True
    ):
        result[f"{direction}_depth_r"] = np.nan if value is None else value
    return result


def aggregate(records, *, median=True):
    reduce = np.median if median else np.mean
    output = {}
    for metric in records[0]:
        values = np.asarray([row[metric] for row in records], dtype=float)
        values = values[np.isfinite(values)]
        output[metric] = float(reduce(values)) if len(values) else None
    return output


def diagnose(records):
    shifts, errors, traces = [], [], [[], [], []]
    for reference, estimate in records:
        y, raw, affine, shifted, lag = hindsight(reference, estimate)
        errors.append(error_terms(raw, y))
        shifts.append(lag / HZ)
        for group, values in zip(traces, (raw, affine, shifted), strict=True):
            group.append(scores(y, values))
    power = np.mean(errors, axis=0)
    return {
        "recorded_error_fraction": dict(
            zip(ERROR_NAMES, power / power.sum(), strict=True)
        ),
        "reference_assisted_shift_s": {
            "q25": float(np.quantile(shifts, 0.25)),
            "median": float(np.median(shifts)),
            "q75": float(np.quantile(shifts, 0.75)),
        },
        "matched_scores": dict(
            zip(
                ("recorded", "affine hindsight", "affine and shift hindsight"),
                (aggregate(group) for group in traces),
                strict=True,
            )
        ),
    }


def array_results(folder):
    inputs = {
        i: prepare(folder, i) for i in (*DEVELOPMENT, *RESERVED, *SOURCE_EXCLUSIONS)
    }
    selections = {}
    for i, (model, time, reference, stamps, packets) in inputs.items():
        use = (time >= WINDOW[1]) & (time < time[-1] - 1)
        selections[i] = (
            reference[use],
            build_features(model, time, stamps, packets)[use],
        )
    sign = np.copysign(
        1,
        np.median(
            [
                np.corrcoef(y, x[:, 0])[0, 1]
                for y, x in (selections[i] for i in DEVELOPMENT)
            ]
        ),
    )
    selections = {i: (y, sign * x) for i, (y, x) in selections.items()}
    training = [selections[i] for i in DEVELOPMENT]
    fits = {
        MAPS[0]: np.array([0.5, 1.0, 0.0]),
        MAPS[1]: fit_shared(training, lateral=False),
        MAPS[2]: fit_shared(training, lateral=True),
        MAPS[3]: fit_center_locked_gain(training),
    }
    observed_models = [
        (
            replace(
                inputs[i][0], tangent=tuple(sign * np.asarray(inputs[i][0].tangent))
            ),
            *inputs[i][1:],
        )
        for i in RESERVED
    ]

    def mapped_readout(model, time, stamps, packets, parameters):
        return apply_map(build_features(model, time, stamps, packets), parameters)

    result = {
        "development_polarity": sign,
        "parameters_intercept_gain_lateral": {
            name: p.tolist() for name, p in fits.items()
        },
        "posture_and_generated_holds": {
            name: {
                f"{degrees:.2f} deg at {direction} deg": apply_case(
                    observed_models,
                    direction,
                    degrees,
                    readout=partial(mapped_readout, parameters=parameters),
                )
                for direction, degrees in ((0, 0.0), (0, 0.25), (45, 0.25), (90, 0.25))
            }
            for name, parameters in fits.items()
        },
    }
    for label, participants in (
        ("development", DEVELOPMENT),
        ("reserved", RESERVED),
        ("including_source_quality_exclusions", (*RESERVED, *SOURCE_EXCLUSIONS)),
    ):
        records = [selections[i] for i in participants]
        result[label] = {
            "wearers": len(records),
            "recorded_diagnostics": diagnose([(y, x[:, 0] + 0.5) for y, x in records]),
            "mapping_scores": {
                name: aggregate([scores(y, apply_map(x, fit)) for y, x in records])
                for name, fit in fits.items()
            },
        }
    return result


def pilot_diagnostics():
    records = {name: [] for name in (VIBRATION, MARKED_LEAD_READOUT)}

    def observe(trial, _indices, reference, bank):
        if trial.repeat >= 5:
            for name, rows in records.items():
                rows.append((reference, bank[:, NAMES.index(name)]))

    read_pilots(
        ROOT / "data/xdf-csv",
        ROOT / "docs/replay",
        build_levels,
        chronological=True,
        observe_trial=observe,
        fixed_columns=tuple(range(2, len(NAMES))),
    )
    return {
        name: {"trials": len(pairs), **diagnose(pairs)}
        for name, pairs in records.items()
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "directory", type=Path, help="directory with the original Munck v2 MAT files"
    )
    cli.add_argument(
        "--pilots", action="store_true", help="also diagnose the original H10 pilots"
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        result = {"chest_array": array_results(args.directory)}
        if args.pilots:
            result["pilot"] = pilot_diagnostics()
    print(json.dumps(result, indent=2, allow_nan=False))
