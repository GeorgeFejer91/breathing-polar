# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0"]
# ///
"""Test fixed chest and waist transmission ratios against independent airflow."""

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path
from statistics import median

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import lfilter

STYLES = ("norm", "deep", "pant")
CHEST_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
SETUP_S = 20
MIN_BREATH_S = 0.25
MIN_SPAN_FRACTION = 0.05
ROTOR_RADIUS_MM = 15.0
FIXTURE_TRAVEL_MM = 15.0
MIN_SETUP_ANGLE_DEG = 5.0
REDUCTIONS = (1.0, 2.0, 4.0, 8.0)
MODELED_REDUCTION = 4.0
TRANSPORTS = {
    "instant": (0, 0),
    "packet_100_ms": (10, 0),
    "packet_360_ms": (36, 0),
    "packet_360_ms_smooth_025": (36, 0.25),
}


def load_trials(directory):
    manifest = {
        name: sha
        for sha, name in (
            line.split(maxsplit=1)
            for line in (directory / "SHA256SUMS.txt").read_text().splitlines()
        )
    }
    for participant in range(1, 31):
        trials = {}
        for style in STYLES:
            name = f"processed-data/0cmH2O_{style}/Subject_{participant}_0cmH20_{style}_breaths.csv"
            path = directory / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]:
                raise ValueError(f"PhysioNet checksum disagrees for {name}")
            time, flow, chest, waist, marker = np.loadtxt(
                path, delimiter=",", skiprows=1, usecols=(0, 2, 4, 5, 6), unpack=True
            )
            indices = marker[marker > 0] - 1
            if (
                not np.isfinite([time, flow, chest, waist, marker]).all()
                or not np.allclose(np.diff(time), 0.01, rtol=0, atol=1e-8)
                or np.any(indices != np.floor(indices))
                or np.any(np.diff(indices) <= 0)
                or np.any(indices >= len(time))
            ):
                raise ValueError(f"Unexpected acquisition values in {name}")
            breaths = reference_breaths(time, flow, indices.astype(int))
            trials[style] = (time, chest, waist, breaths)
        yield participant, trials


def reference_breaths(time, flow, indices):
    breaths = []
    for start, stop in pairwise(indices):
        if time[stop] - time[start] < MIN_BREATH_S:
            continue
        # Exclude the next inspiration's first sample from the current breath.
        volume = cumulative_trapezoid(flow[start:stop], x=time[start:stop], initial=0)
        breaths.append((start, stop, volume))
    return breaths


def robust_span(samples):
    return float(np.ptp(np.quantile(samples, [0.05, 0.95])))


def median_or_none(values):
    return float(median(values)) if len(values) else None


def score_breaths(time, motion, breaths, setup_span, reference_span):
    measure = {
        key: []
        for key in ("median_r", "rise_gain", "fall_gain", "rise", "reference_rise")
    }
    delays, phases = [], []
    for start, stop, volume in breaths:
        peak = int(np.argmax(volume))
        rise, fall = (volume[peak] - volume[[0, -1]]) / reference_span
        if min(rise, fall) < MIN_SPAN_FRACTION:
            continue
        estimate = motion[start:stop] / setup_span
        if not np.isfinite(estimate).all():
            continue
        pred_rise, pred_fall = estimate[peak] - estimate[[0, -1]]
        measure["rise"].append(pred_rise)
        measure["reference_rise"].append(rise)
        measure["rise_gain"].append(pred_rise / rise)
        measure["fall_gain"].append(pred_fall / fall)
        if np.ptp(estimate) > 1e-10:
            measure["median_r"].append(np.corrcoef(volume, estimate)[0, 1])
        maxima = np.flatnonzero(estimate == estimate.max())
        if 0 < maxima[0] and maxima[-1] < len(estimate) - 1:
            delay = float(np.median(time[start + maxima]) - time[start + peak])
            delays.append(delay)
            phases.append(2 * np.pi * delay / (time[stop] - time[start]))
    return {
        "scored_breaths": len(measure["rise"]),
        "correlation_breaths": len(measure["median_r"]),
        "matched_peaks": len(delays),
        "median_peak_delay_s": median_or_none(delays),
        "peak_phase_locking": float(abs(np.mean(np.exp(1j * np.asarray(phases)))))
        if len(phases) >= 3
        else None,
        **{key: median_or_none(values) for key, values in measure.items()},
    }


def travel_budget(setup_motion, trials, reduction):
    setup_span = robust_span(setup_motion) / reduction
    travel = max(map(robust_span, trials)) / reduction
    return {
        "setup_visible": bool(
            np.degrees(setup_span / ROTOR_RADIUS_MM) >= MIN_SETUP_ANGLE_DEG
        ),
        "fits_all": travel <= FIXTURE_TRAVEL_MM,
        "max_trial_span_mm": travel,
    }


def rotor_samples(travel, center):
    angle = (travel - center) / ROTOR_RADIUS_MM
    y = np.rint(1000 * np.sin(angle))
    x = np.rint(1000 * np.cos(angle))
    return ROTOR_RADIUS_MM * np.unwrap(np.arctan2(y, x))


def rotor_readout(travel, center, packet_samples, smoothing_s):
    end = np.arange(packet_samples - 1, len(travel), packet_samples)
    decoded = rotor_samples(travel[end], center)
    if smoothing_s and len(decoded):
        alpha = -np.expm1(-packet_samples / (100 * smoothing_s))
        decoded = decoded[0] + lfilter([alpha], [1, alpha - 1], decoded - decoded[0])
    observed = np.full(len(travel), np.nan)
    observed[packet_samples - 1 :] = np.repeat(decoded, packet_samples)[
        : len(travel) - packet_samples + 1
    ]
    return observed


def evaluate_wearer(trials, weight, transport=None):
    motion = {
        style: weight * chest + (1 - weight) * waist
        for style, (_, chest, waist, _) in trials.items()
    }
    time, _, _, breaths = trials["norm"]
    setup = motion["norm"][time < SETUP_S]
    budget = {
        ratio: travel_budget(setup, motion.values(), ratio) for ratio in REDUCTIONS
    }
    if transport is not None:
        fit = budget[MODELED_REDUCTION]
        if not (fit["fits_all"] and fit["setup_visible"]):
            return None
        samples, smoothing = transport
        if samples:
            center = np.median(setup) / MODELED_REDUCTION
            motion = {
                style: rotor_readout(
                    trace / MODELED_REDUCTION, center, samples, smoothing
                )
                for style, trace in motion.items()
            }
            setup = motion["norm"][(time < SETUP_S) & np.isfinite(motion["norm"])]
    volume = [trace for _, end, trace in breaths if time[end] <= SETUP_S]
    reference_span = robust_span(np.concatenate(volume)) if volume else 0
    setup_span = robust_span(setup)
    if min(setup_span, reference_span) <= 1e-10:
        return None
    scores = {}
    for style, (time, _, _, breaths) in trials.items():
        test_start = (
            SETUP_S if style == "norm" else 0.36 if transport is not None else 0
        )
        scored = [(a, b, v) for a, b, v in breaths if time[a] >= test_start]
        scores[style] = score_breaths(
            time, motion[style], scored, setup_span, reference_span
        )
    return scores, budget


def summarize(results):
    summaries = {}
    for style in STYLES:
        rows = [scores[style] for scores, _ in results]
        valid = [row for row in rows if row["median_r"] is not None]
        summaries[style] = {
            "recordings_scored": len(valid),
            "recordings_r_at_least_090": sum(row["median_r"] >= 0.90 for row in valid),
            "scored_breaths": sum(row["scored_breaths"] for row in rows),
            "correlation_breaths": sum(row["correlation_breaths"] for row in rows),
            "matched_peaks": sum(row["matched_peaks"] for row in rows),
            **{
                key: median_or_none([row[key] for row in rows if row[key] is not None])
                for key in (
                    "median_r",
                    "rise_gain",
                    "fall_gain",
                    "median_peak_delay_s",
                    "peak_phase_locking",
                )
            },
        }
    changes = []
    for scores, _ in results:
        normal, deep = scores["norm"], scores["deep"]
        if normal["reference_rise"] is not None and deep["reference_rise"] is not None:
            change = deep["reference_rise"] - normal["reference_rise"]
            if change >= MIN_SPAN_FRACTION:
                changes.append((deep["rise"] - normal["rise"]) / change)
    return {
        "setup_passed": len(results),
        "styles": summaries,
        "depth_increases": {
            "opportunities": len(changes),
            "same_direction": sum(change > 0 for change in changes),
            "median_signed_gain": median_or_none(changes),
        },
        "travel": {
            str(ratio): {
                "median_max_trial_span_mm": median_or_none(
                    [budget[ratio]["max_trial_span_mm"] for _, budget in results]
                ),
                "fits": sum(budget[ratio]["fits_all"] for _, budget in results),
                "fits_with_setup_span": sum(
                    budget[ratio]["fits_all"] and budget[ratio]["setup_visible"]
                    for _, budget in results
                ),
            }
            for ratio in REDUCTIONS
        },
    }


def run(directory):
    cohorts = {"development": [], "held_out": []}
    for participant, trials in load_trials(directory):
        cohorts["development" if participant % 3 == 0 else "held_out"].append(trials)
    result = {
        name: {
            weight: summarize(
                [
                    row
                    for trials in cohort
                    if (row := evaluate_wearer(trials, weight)) is not None
                ]
            )
            for weight in CHEST_WEIGHTS
        }
        for name, cohort in cohorts.items()
    }
    development = result["development"]
    selected = max(
        (0.5, 0.25, 0.75),
        key=lambda weight: min(
            development[weight]["styles"][style]["median_r"] for style in STYLES
        ),
    )
    result["selected_chest_weight"] = selected
    result["held_out_with_modeled_travel"] = {
        name: summarize(
            [
                row
                for trials in cohorts["held_out"]
                if (row := evaluate_wearer(trials, selected, transport)) is not None
            ]
        )
        for name, transport in TRANSPORTS.items()
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", type=Path, help="PhysioNet 1.0.0 root with checksum manifest"
    )
    args = parser.parse_args()
    print(json.dumps(run(args.dataset), indent=2, allow_nan=False))
