# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "tzdata"]
# ///
"""Compare fixed-level and moving-baseline readouts on chest depth and belt holds."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.signal import detrend
from score_wearer_control import cycle_score, observed_at, waveform

DATASET = "https://doi.org/10.58032/AGH/EGVPXQ"
SETUP_START = 10
SETUP_STOP = 40
MAX_AGE = 0.20
QUIET_RANGE = 0.10
ELIGIBLE_DISTANCE = 0.15
CLOCK_REFINEMENTS = np.round(np.linspace(-2, 2, 81), 2)
METHODS = ("position", "smoothed_position", "moving_baseline")


def load_columns(path, names):
    with path.open(encoding="utf-8-sig", newline="") as file:
        values = np.array(
            [[float(row[k]) for k in names] for row in csv.DictReader(file)]
        )
    if (
        len(values) < 3
        or not np.isfinite(values).all()
        or np.any(np.diff(values[:, 0]) <= 0)
    ):
        raise ValueError(f"{path.name}: expected finite samples on an increasing clock")
    return values.T


def metadata(root, file):
    with (root / file).open(encoding="utf-8-sig", newline="") as stream:
        return {
            r["participant_id"]: r
            for r in csv.DictReader(stream)
            if r["modality"] == "tof"
        }


def candidate_levels(time, position):
    smoothed = position.copy()
    gains = -np.expm1(-np.diff(time) / 0.20)
    for i, gain in enumerate(gains, start=1):
        smoothed[i] = smoothed[i - 1] + gain * (position[i] - smoothed[i - 1])
    start = np.searchsorted(time, time - 5)
    stop = np.arange(1, len(time) + 1)
    total = np.r_[0, np.cumsum(smoothed)]
    moving = (total[stop] - total[start]) / (stop - start)
    return dict(zip(METHODS, (position, smoothed, smoothed - moving), strict=True))


def prepare(time, readings, start, stop):
    setup = readings[(time >= start) & (time < stop)]
    if len(setup) < 30:
        raise ValueError("Missing complete setup window")
    low, high = np.quantile(setup, [0.05, 0.95])
    if high <= low:
        raise ValueError("Missing measurable setup excursion")
    return (readings - (low + high) / 2) / (high - low)


def align_setup(camera_time, position, belt_time, resistance, nominal_offset):
    earlier = (belt_time >= nominal_offset + SETUP_START) & (
        belt_time < nominal_offset + SETUP_STOP
    )
    clock, reference = belt_time[earlier], detrend(resistance[earlier])
    best = None
    for offset in nominal_offset + CLOCK_REFINEMENTS:
        aligned = observed_at(
            np.column_stack((camera_time + offset, position)), clock, MAX_AGE
        )
        if not np.isfinite(aligned).all():
            continue
        r = waveform(reference, detrend(aligned))["signed_r"]
        if r is not None and (best is None or r > best[0]):
            best = r, float(offset)
    if best is None:
        raise ValueError("No complete setup overlap for the clock comparison")
    return best


def measure_hold(time, reference, estimates, start):
    use = (time >= start) & (time < start + 4)
    clock, gauge = time[use], reference[use]
    if len(gauge) < 60 or not np.isfinite(gauge).all():
        return None
    width = float(np.ptp(np.quantile(gauge, [0.05, 0.95])))
    level = float(np.median(gauge))
    out = {}
    for name, estimate in estimates.items():
        signal = estimate[use]
        if not np.isfinite(signal).all():
            continue
        signal_range = float(np.ptp(np.quantile(signal, [0.05, 0.95])))
        height_error = float(np.mean(abs(signal - gauge)))
        first = signal[clock < start + 1]
        fourth = signal[clock >= start + 3]
        out[name] = {
            "range": signal_range,
            "level_mae": height_error,
            "drift": float(np.median(fourth) - np.median(first)),
            "level": float(np.median(signal)),
            "steady_and_close": bool(
                signal_range <= QUIET_RANGE and height_error <= QUIET_RANGE
            ),
        }
    return {
        "belt_range": width,
        "belt_level": level,
        "belt_quiet": width <= QUIET_RANGE,
        "belt_high_or_low": abs(level) >= ELIGIBLE_DISTANCE,
        "readouts": out,
    }


def opposite_through_clock_sweep(
    camera_time, estimate, hold_time, belt_level, nominal_offset
):
    for offset in nominal_offset + CLOCK_REFINEMENTS:
        aligned = observed_at(
            np.column_stack((camera_time + offset, estimate)), hold_time, MAX_AGE
        )
        if not np.isfinite(aligned).all() or np.median(aligned) * belt_level >= 0:
            return False
    return True


def score(root, person, recording, phases):
    date = recording["sensor_date"].replace("-", "")
    camera_time, depth = load_columns(
        root / f"RR_Tof_{person}_{date}.csv", ("TimeUnix_s", "Distance_mm")
    )
    time, belt = load_columns(
        root / f"RR_Belt_{person}_Tof_{date}.csv", ("Time_s", "Resistance_kOhm")
    )
    started = datetime.fromisoformat(recording["session_start"]).replace(
        tzinfo=ZoneInfo("Europe/Warsaw")
    )
    nominal_offset = float(camera_time[0]) - started.timestamp()
    camera_time = camera_time - camera_time[0]
    position = -depth
    setup_r, offset = align_setup(camera_time, position, time, belt, nominal_offset)
    reference = prepare(time, belt, offset + SETUP_START, offset + SETUP_STOP)
    levels = {
        name: prepare(camera_time, trace, SETUP_START, SETUP_STOP)
        for name, trace in candidate_levels(camera_time, position).items()
    }
    estimates = {
        name: observed_at(
            np.column_stack((camera_time + offset, trace)),
            time,
            MAX_AGE,
        )
        for name, trace in levels.items()
    }
    hold_start, hold_end = (float(phases[k]) for k in ("apnea_start_s", "apnea_stop_s"))
    before_hold = (time >= offset + SETUP_STOP) & (time < hold_start)
    metrics = {}
    for name, estimate in estimates.items():
        c, r, e = time[before_hold], reference[before_hold], estimate[before_hold]
        shape = waveform(r, e)
        turn = cycle_score(c, r, e, 0.15)
        metrics[name] = {
            **shape,
            **{k: turn[k] for k in ("phase_locking", "peak_mae", "trough_mae")},
        }
    late_start = hold_start + 15
    late_hold = (
        measure_hold(time, reference, estimates, late_start)
        if hold_end >= late_start + 4
        else None
    )
    if late_hold and late_hold["belt_quiet"] and late_hold["belt_high_or_low"]:
        hold_time = time[(time >= late_start) & (time < late_start + 4)]
        late_hold["opposite_through_clock_sweep"] = opposite_through_clock_sweep(
            camera_time,
            levels["smoothed_position"],
            hold_time,
            late_hold["belt_level"],
            nominal_offset,
        )
    return {
        "setup_r": setup_r,
        "clock_refinement_s": offset - nominal_offset,
        "before_hold": metrics,
        "early_hold": measure_hold(time, reference, estimates, hold_start + 3)
        if hold_end - hold_start >= 7
        else None,
        "late_hold": late_hold,
    }


def median(values):
    valid = [v for v in values if v is not None]
    return float(np.median(valid)) if valid else None


def cohort(records):
    summaries = {
        "setup_r": median([r["setup_r"] for r in records]),
        "before_hold": {
            name: {
                k: median([r["before_hold"][name][k] for r in records])
                for k in (
                    "signed_r",
                    "phase_locking",
                    "peak_mae",
                    "trough_mae",
                    "coverage",
                )
            }
            for name in METHODS
        },
    }
    for phase in ("early_hold", "late_hold"):
        windows = [r[phase] for r in records if r[phase]]
        eligible = [r for r in windows if r["belt_quiet"] and r["belt_high_or_low"]]
        outcomes = {}
        for name in METHODS:
            scored = [r["readouts"][name] for r in eligible if name in r["readouts"]]
            outcomes[name] = {
                "scored": len(scored),
                "steady_and_close": sum(r["steady_and_close"] for r in scored),
                "median_mae": median([r["level_mae"] for r in scored]),
                "median_range": median([r["range"] for r in scored]),
                "median_abs_drift": median([abs(r["drift"]) for r in scored]),
            }
        summaries[phase] = {
            "observed": len(windows),
            "quiet_belt": sum(r["belt_quiet"] for r in windows),
            "quiet_high": sum(r["belt_level"] >= ELIGIBLE_DISTANCE for r in eligible),
            "quiet_low": sum(r["belt_level"] <= -ELIGIBLE_DISTANCE for r in eligible),
            "smoothed_position_on_opposite_side_at_all_clock_offsets": sum(
                r.get("opposite_through_clock_sweep", False) for r in eligible
            )
            if phase == "late_hold"
            else None,
            "outcomes": outcomes,
        }
    return summaries


def report(root):
    recordings = metadata(root, "02_recordings.csv")
    phases = metadata(root, "03_protocol-phases.csv")
    records = [
        score(root, person, recordings[person], event)
        for person, event in sorted(phases.items())
        if event["status"] == "segmented"
        and event["clock"] == "belt_seconds_from_first_sample"
    ]
    return {
        "dataset": DATASET,
        "recordings": len(records),
        "summary": cohort(records),
        "details": records,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    print(json.dumps(report(cli.parse_args().directory), indent=2, allow_nan=False))
