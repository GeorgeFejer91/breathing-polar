# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Select fixed display bounds from Polar practice and test them on later motion."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from benchmark_display_range import HIGH, LOW, SCALES, display_windows
from benchmark_polar_correlation import load_trials
from polar_control_display import METER_BOTTOM, METER_TOP, DisplayScale
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits
from waveform_agreement import wave_metrics

TAIL_QUANTILE = 0.005
STEP = 0.1
BOUND_INCREMENT = 0.25
MARGIN = SCALES["compressed"].margin
COMPARISON_MARGINS = (0.75, 1.0, 1.25, 2.0, 2.5, 3.0)
MIN_WINDOW_HEIGHT = 400


def fit_practice_scale(levels):
    observed = np.asarray(levels, dtype=float)
    observed = observed[np.isfinite(observed)]
    if len(observed) < 2:
        raise ValueError("Expected at least two finite Polar practice observations")
    low, high = np.quantile(observed, [TAIL_QUANTILE, 1 - TAIL_QUANTILE])
    lower = min(LOW, BOUND_INCREMENT * np.floor((low - STEP) / BOUND_INCREMENT))
    upper = max(HIGH, BOUND_INCREMENT * np.ceil((high + STEP) / BOUND_INCREMENT))
    return DisplayScale(float(lower), float(upper), 0.25, "compressed", MARGIN)


def polar_practice_values(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"source", "level"} <= set(reader.fieldnames or ()):
            raise ValueError("Expected a tracker CSV with source and level columns")
        return [
            float(row["level"])
            for row in reader
            if row["source"] == "polar" and row["level"]
        ]


def scale_settings(scale):
    low, high = scale.viewport
    meter_height = (METER_BOTTOM - METER_TOP) * MIN_WINDOW_HEIGHT
    return {
        "linear_bounds": [scale.lower, scale.upper],
        "outer_margin": scale.margin if scale.mapping == "compressed" else None,
        "logical_pixels_per_linear_span_at_400": float(meter_height / (high - low)),
    }


def screen_score(windows, scale):
    # Keep adjacency within each recorded window and through finite observations only.
    level, reference = (
        np.concatenate([np.r_[window[index], np.nan] for window in windows])
        for index in (5, 4)
    )
    shown = np.array(
        [scale.shown_level(raw) if np.isfinite(raw) else np.nan for raw in level]
    )
    finite = np.isfinite(level)
    shared = finite & np.isfinite(reference)
    outside = (level < scale.lower) | (level > scale.upper)
    beyond_setup = ((level[:-1] >= 1) & (level[1:] >= 1)) | (
        (level[:-1] <= 0) & (level[1:] <= 0)
    )
    raw_step = np.diff(level)
    measured = beyond_setup & np.isfinite(raw_step) & (np.abs(raw_step) >= STEP - 1e-10)
    shown_step = np.diff(shown)[measured]
    movement_px = (
        np.abs(shown_step)
        * scale_settings(scale)["logical_pixels_per_linear_span_at_400"]
    )
    metrics = wave_metrics(reference[shared], shown[shared]) if shared.any() else {}
    raw_metrics = wave_metrics(reference[shared], level[shared]) if shared.any() else {}
    r = metrics.get("pearson_r")
    raw_r = raw_metrics.get("pearson_r")
    return {
        "paired_ticks": int(shared.sum()),
        "polar_ticks": int(finite.sum()),
        "polar_ticks_outside_linear_range": int((finite & outside).sum()),
        "p90_absolute_display_distortion": (
            float(np.quantile(np.abs(shown[finite] - level[finite]), 0.90))
            if finite.any()
            else None
        ),
        "changed_steps_at_least_0_1": int(measured.sum()),
        "changed_steps_below_one_logical_pixel_at_400": int((movement_px < 1).sum()),
        "median_displayed_gain": (
            float(np.median(shown_step / raw_step[measured]))
            if measured.any()
            else None
        ),
        "signed_vernier_r": r if r is not None and np.isfinite(r) else None,
        "raw_polar_signed_vernier_r": raw_r
        if raw_r is not None and np.isfinite(raw_r)
        else None,
        "vernier_level_rmse": metrics.get("rmse"),
    }


def benchmark(data, replay):
    files = sorted(data.glob("*/metadata.json"))
    trials = load_trials(replay)
    if len(files) != 2 or sum(trial.repeat in (5, 6) for trial in trials) != 24:
        raise ValueError("Expected both original pilots and 24 reserved trials")
    pilots = {}
    for pilot, file in enumerate(files, 1):
        streams = read_recording(file.parent)
        earlier = [t for t in trials if t.pilot == pilot and t.number < 19]
        reserved = [t for t in trials if t.pilot == pilot and t.repeat in (5, 6)]
        practice = [
            w[5]
            for w in display_windows(streams, earlier)
            if w[0] == "reserved" or w[1] == "after_9"
        ]
        scale = fit_practice_scale(np.concatenate(practice))
        later = list(display_windows(streams, reserved))
        groups = {
            "reserved_trials": [w for w in later if w[0] == "reserved"],
            "later_uncued": [
                w for w in later if w[0] == "final" or w[1] in ("after_18", "after_27")
            ],
        }
        settings = {**SCALES, "practice": scale}
        settings.update(
            {
                f"practice_margin_{margin:g}": DisplayScale(
                    scale.lower, scale.upper, scale.max_age_s, "compressed", margin
                )
                for margin in COMPARISON_MARGINS
            }
        )
        pilots[pilot] = {
            "settings": {key: scale_settings(meter) for key, meter in settings.items()},
            **{
                group: {
                    key: screen_score(windows, meter) for key, meter in settings.items()
                }
                for group, windows in groups.items()
            },
        }
    return pilots


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--practice", type=Path, nargs="+", help="unscored Polar tracker CSVs"
    )
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    try:
        with threadpool_limits(1):
            if args.practice:
                practice = [
                    value
                    for path in args.practice
                    for value in polar_practice_values(path)
                ]
                report = scale_settings(fit_practice_scale(practice))
            else:
                report = benchmark(args.data, args.replay)
    except (OSError, ValueError) as error:
        cli.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
