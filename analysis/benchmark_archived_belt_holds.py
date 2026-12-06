# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Drive an ideal H10 rotor with raw archived belt motion across pace and holds."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_confirmed_packet_lead import METHODS, replay_confirmed_motion
from benchmark_linkage_packets import NS, simulated_packets
from benchmark_packet_endpoint import REPLAY_MEAN_METHODS, terminal_trace
from benchmark_polar_only import spans
from reconstruct_pilot_feedback import previous_indices
from scipy.signal import butter, sosfilt, sosfilt_zi
from score_wearer_control import (
    REFERENCE_GAP_S,
    cycle_depth_agreement,
    cycle_intervals,
    cycle_score,
    waveform,
)
from threadpoolctl import threadpool_limits

PROTOCOL = "03_protocol-phases.csv"
ANCHORS = np.array([-1.0, 0.0, 1.0])
PACKET_ROWS = 36
UPDATE_HZ = 10
BASELINE_S = 30
MIN_BREATH = 0.1
RATES = (100, 200)
FIXED_DELAY_ROWS = (36, 20)
HOLDS = {"first": (0, 1), "fourth": (3, 4), "later": (10, 14)}


def load_belt(path):
    data = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8-sig")
    stamps, resistance = data["Time_s"], data["Resistance_kOhm"]
    if not np.isfinite(resistance).all() or not np.allclose(np.diff(stamps), 0.064):
        raise ValueError(f"Expected a continuous 15.625 Hz belt signal in {path.name}")
    low, high = np.quantile(resistance[stamps < BASELINE_S], (0.05, 0.95))
    if high <= low:
        raise ValueError(f"Invalid early belt range in {path.name}")
    return stamps, (resistance - low) / (high - low)


def bandpass(levels):
    """Use a causal comparison with the published belt band, on the 10 Hz clock."""
    filter_sos = butter(3, (0.05, 1.5), btype="bandpass", fs=UPDATE_HZ, output="sos")
    output = np.full_like(levels, np.nan)
    for run in spans(np.isfinite(levels)):
        z = sosfilt_zi(filter_sos) * levels[run.start]
        output[run] = 0.5 + sosfilt(filter_sos, levels[run], zi=z)[0]
    return output


def known_travel(time, level):
    # Interpolate the known mechanical input, before applying causal packet timing.
    source = np.arange(round(time[-1] * 100) + 1) / 100
    travel = np.interp(source, time, level) * np.ptp(ANCHORS) + ANCHORS[0]
    if np.max(abs(travel)) >= np.pi * ROTOR_RADIUS_MM:
        raise ValueError("The known travel would wrap the rotor's gravity angle")
    return travel


def replay(time, travel, rate, rows, phase, *, fixed_delay=False):
    calibration, sensor, packets = simulated_packets(
        travel, ANCHORS, rate, rows, phase, noise_mg=0
    )
    delay = (
        0.02 if fixed_delay else np.resize([0.02, 0.07, 0.16, 0.06, 0.03], len(sensor))
    )
    receipts = sensor / NS + delay
    ticks = np.arange(0, time[-1], 1 / UPDATE_HZ)
    stamps = sensor + NS
    rules = REPLAY_MEAN_METHODS[:1] if fixed_delay else REPLAY_MEAN_METHODS
    out = terminal_trace(
        calibration, rate, stamps, receipts, packets, ticks, methods=rules
    )
    if not fixed_delay:
        predicted = replay_confirmed_motion(
            calibration, rate, stamps, receipts, packets, ticks
        )
        out.update(zip(METHODS, predicted.T, strict=True))
        out["causal bandpass of mean 60 ms"] = bandpass(out["mean 60 ms"])
    indices = previous_indices(ticks, time)
    return {name: values[indices] for name, values in out.items()}


def comparison(time, ref, estimate, rapid, hold_start):
    rapid_clock, rapid_ref, rapid_est = time[rapid], ref[rapid], estimate[rapid]
    agreement = waveform(rapid_ref, rapid_est)
    phase = cycle_score(rapid_clock, rapid_ref, rapid_est, MIN_BREATH)
    offset = phase["mean_phase_offset_degrees"]
    cycles = cycle_intervals(rapid_clock, rapid_ref, MIN_BREATH, REFERENCE_GAP_S)
    depth = cycle_depth_agreement(rapid_ref, rapid_est, cycles, MIN_BREATH)
    results = {
        "fast_r": agreement["signed_r"],
        "fast_plv": phase["phase_locking"],
        "fast_abs_phase_offset_deg": abs(offset) if offset is not None else None,
        "fast_reference_bpm": phase["reference_median_bpm"],
        "fast_phase_coverage": phase["phase_coverage"],
        "fast_peak_mae": phase["peak_mae"],
        "fast_trough_mae": phase["trough_mae"],
        "fast_depth_r": depth["signed_depth_r"],
        "fast_rise_gain": depth["median_rise_gain"],
        "fast_fall_gain": depth["median_fall_gain"],
        "fast_coverage": agreement["coverage"],
        "fast_complete_cycles": depth["complete_cycles"] if rapid.any() else None,
    }
    for label, (a, b) in HOLDS.items():
        held = (time >= hold_start + a) & (time < hold_start + b)
        error = abs(estimate[held] - ref[held])
        results[f"{label}_hold_error_p95"] = (
            float(np.quantile(error, 0.95))
            if len(error) > 2 and np.isfinite(error).all()
            else None
        )
    return results


def aggregate(rows):
    """Give each wearer equal weight across both sessions and three packet phases."""
    reports = {}
    for key in next(iter(rows.values()))[0]:
        summaries = [
            median(values)
            for group in rows.values()
            if (values := [row[key] for row in group if row[key] is not None])
        ]
        reports[key] = median(summaries) if summaries else None
        reports[f"{key}_wearers"] = len(summaries)
    return reports


def report(folder):
    with (folder / PROTOCOL).open(newline="", encoding="utf-8-sig") as file:
        protocol = list(csv.DictReader(file))
    groups = defaultdict(lambda: defaultdict(list))
    raw_levels = []
    fast_sessions = 0
    for item in protocol:
        if item["status"] != "segmented":
            continue
        person, modality = item["participant_id"], item["modality"].title()
        (belt,) = folder.glob(f"RR_Belt_{person}_{modality}_*.csv")
        time, level = load_belt(belt)
        travel = known_travel(time, level)
        hold, hold_end = float(item["apnea_start_s"]), float(item["apnea_stop_s"])
        if not BASELINE_S <= hold < hold + 14 < hold_end <= time[-1]:
            raise ValueError(f"Unexpected phase durations in {belt.name}")
        rapid = np.zeros(len(time), dtype=bool)
        if item["hyperventilation_start_s"]:
            start = float(item["hyperventilation_start_s"])
            stop = float(item["hyperventilation_stop_s"])
            if not BASELINE_S <= start < stop <= hold:
                raise ValueError(f"Invalid fast breathing interval in {belt.name}")
            rapid = (time >= start) & (time < stop)
            fast_sessions += 1
        later = level[(time >= hold + 10) & (time < hold + 14)]
        raw_levels.append(
            {
                "median": float(np.median(later)),
                "p95_p05": float(np.ptp(np.quantile(later, (0.05, 0.95)))),
            }
        )
        delivery = [(rate, PACKET_ROWS, False) for rate in RATES]
        delivery += [(200, rows, True) for rows in FIXED_DELAY_ROWS]
        for rate, rows, fixed in delivery:
            suffix = f" {rows} rows · 20 ms delay" if fixed else ""
            for phase in (0, rows // 3, 2 * rows // 3):
                outputs = replay(time, travel, rate, rows, phase, fixed_delay=fixed)
                for name, estimate in outputs.items():
                    result = comparison(time, level, estimate, rapid, hold)
                    groups[f"{rate} Hz {name}{suffix}"][person].append(result)
    return {
        "sessions": len(raw_levels),
        "fast_breathing_sessions": fast_sessions,
        "wearers": len(
            {row["participant_id"] for row in protocol if row["status"] == "segmented"}
        ),
        "later_recorded_hold_below_setup": sum(row["median"] < 0 for row in raw_levels),
        "later_recorded_hold_above_setup": sum(row["median"] > 1 for row in raw_levels),
        "median_later_hold_belt_motion": median(row["p95_p05"] for row in raw_levels),
        "readouts": {name: aggregate(rows) for name, rows in groups.items()},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "archive", type=Path, help="Raw belt CSVs and protocol-phase table"
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.archive), indent=2, allow_nan=False))
