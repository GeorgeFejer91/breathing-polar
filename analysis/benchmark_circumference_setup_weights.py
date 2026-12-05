# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pandas==3.0.1"]
# ///
"""Compare fixed and motion-only setup weights for chest and waist tapes."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import (
    SETUP_S,
    evaluate_wearer,
    load_trials,
    median_or_none,
    robust_span,
    rotor_readout,
    score_breaths,
    summarize,
)
from benchmark_circumference_timing import aeration_breaths
from benchmark_circumference_transfer import (
    SETUP_END,
    SETUP_START,
    independent_aeration,
    modeled_linkage,
    prepare_flow,
    source_recordings,
)
from benchmark_linkage_headroom import (
    CHEST_WEIGHT,
    feedback_scores,
    motion_limits,
    range_result,
    setup_drive,
)
from scipy.ndimage import uniform_filter1d
from score_wearer_control import cycle_intervals

METHODS = (
    "25% chest",
    "50% chest",
    "balanced setup spans",
    "half toward balance",
    "short variability with fallback",
)
PACKET_ROWS = 18  # 180 ms at the archive's 100 Hz sample rate.
FAST_DIAGNOSTICS = {
    "10 ms, 0.10 mm play": (1, 0.10),
    "180 ms, zero play": (PACKET_ROWS, 0),
}
METRICS = (
    "median_r",
    "rise_gain",
    "fall_gain",
    "peak_phase_locking",
    "median_peak_delay_s",
)


def setup_weights(time, tapes):
    """Set all weights from completed tape observations in the setup interval."""
    spans = np.array([robust_span(axis) for axis in tapes.T])
    balanced = float(spans[1] / spans.sum()) if spans.min() > 0 else CHEST_WEIGHT
    smoothed = uniform_filter1d(tapes, size=11, axis=0, mode="nearest")
    average = smoothed.mean(axis=1)
    prominence = 0.1 * robust_span(average)
    cycles = cycle_intervals(time, average, prominence, 0.015)
    left, top, _ = cycles.T
    rises = smoothed[top] - smoothed[left]
    weight = CHEST_WEIGHT
    accepted = False
    if len(rises) >= 3:
        total = rises.sum(axis=1)
        selected = rises[abs(total - np.mean(total)) <= np.std(total, ddof=1)]
        if len(selected) >= 3:
            deviation = np.std(selected, ddof=1, axis=0)
            if deviation.min() > 0.05:
                weight = float(deviation[1] / deviation.sum())
                accepted = True
    return dict(
        zip(
            METHODS,
            (CHEST_WEIGHT, 0.5, balanced, (CHEST_WEIGHT + balanced) / 2, weight),
            strict=True,
        )
    ), accepted


def setup_distribution(rows):
    return {
        method: {
            "median_chest_weight": median_or_none([w[method] for w in rows]),
            "range_chest_weight": [
                min(w[method] for w in rows),
                max(w[method] for w in rows),
            ]
            if rows
            else None,
        }
        for method in METHODS
    }


def metrics_across_recordings(rows):
    return {
        metric: median_or_none([row[metric] for row in rows if row[metric] is not None])
        for metric in METRICS
    }


def depth_archive(directory):
    fitted, differences = [], {method: [] for method in METHODS}
    immediate, virtual, readable = [], [], dict.fromkeys(METHODS, 0)
    diagnostic_rows = {
        label: {method: [] for method in METHODS} for label in FAST_DIAGNOSTICS
    }
    accepted_count = 0
    for participant, trials in load_trials(directory):
        if participant % 3 == 0:
            continue  # Preserve the reserved split from the original tape study.
        time, chest, waist, _ = trials["norm"]
        early = time < SETUP_S
        repeat = (time >= SETUP_S) & (time < 2 * SETUP_S)
        channels = np.column_stack((chest, waist))
        weights, accepted = setup_weights(time[early], channels[early])
        later, later_accepted = setup_weights(time[repeat], channels[repeat])
        accepted_count += accepted
        fitted.append(weights)
        for method in METHODS:
            if method != METHODS[-1] or (accepted and later_accepted):
                differences[method].append(abs(weights[method] - later[method]))
        tape_scores, rotor_scores, fitted_drives = {}, {}, {}
        for method, weight in weights.items():
            source = evaluate_wearer(trials, weight)
            if source is None:
                continue
            tape_scores[method] = source
            paths = {
                style: weight * c + (1 - weight) * w
                for style, (_, c, w, _) in trials.items()
            }
            center = np.median(paths["norm"][early])
            motion = {style: signal - center for style, signal in paths.items()}
            setup = motion["norm"][early]
            drive = setup_drive(setup, (2, 3, 4), 20, -2.5)
            if drive is None:
                continue
            coverage = range_result(drive, motion_limits(setup, motion.values()))
            if not (coverage["visible_setup"] and coverage["full_range"]):
                continue
            result = feedback_scores(
                drive, trials, motion, 0.10, packet_samples=PACKET_ROWS
            )
            if result is not None:
                rotor_scores[method] = result, source[1]
                fitted_drives[method] = drive, motion
                readable[method] += 1
        if len(tape_scores) == len(METHODS):
            immediate.append(tape_scores)
        if len(rotor_scores) == len(METHODS):
            virtual.append(rotor_scores)
            for label, (packet_rows, play_mm) in FAST_DIAGNOSTICS.items():
                for method, (drive, motion) in fitted_drives.items():
                    result = feedback_scores(
                        drive, trials, motion, play_mm, packet_samples=packet_rows
                    )
                    if result is not None:
                        diagnostic_rows[label][method].append(result["pant"])
    return {
        "setup_weights": setup_distribution(fitted),
        "short_variability_setups_without_fallback": accepted_count,
        "repeat_setup": {
            method: {
                "people": len(values),
                "median_absolute_weight_change": median_or_none(values),
            }
            for method, values in differences.items()
        },
        "matched_input": {
            method: summarize([scores[method] for scores in immediate])
            for method in METHODS
        },
        "modeled_rotor_individual_coverage": readable,
        "matched_modeled_rotor": {
            method: summarize([scores[method] for scores in virtual])
            for method in METHODS
        },
        "fast_rotor_diagnostics": {
            label: {
                method: {"recordings": len(rows), **metrics_across_recordings(rows)}
                for method, rows in methods.items()
            }
            for label, methods in diagnostic_rows.items()
        },
    }


def transfer_archive(directory):
    by_reference = {
        ref: {mode: [] for mode in ("tape", "rotor")} for ref in ("flow", "aeration")
    }
    fitted = []
    accepted_count = 0
    for _, raw, released in source_recordings(directory):
        experiment, _ = prepare_flow(raw)
        if experiment is None:
            continue
        time, tapes, flow_cycles, flow_scale = experiment
        early = (time >= SETUP_START) & (time < SETUP_END)
        active = time >= SETUP_START
        weights, accepted = setup_weights(time[early], tapes[early])
        fitted.append(weights)
        accepted_count += accepted
        references = {}
        if flow_scale is not None:
            references["flow"] = (flow_cycles, flow_scale)
        observed = independent_aeration(raw, released, time, start_s=SETUP_START)
        if observed is not None:
            aeration = np.full(len(time), np.nan)
            aeration[active] = observed[1]  # Published alignment.
            cycles, span = aeration_breaths(time, aeration)
            if len(cycles) >= 3:
                references["aeration"] = cycles, span
        signals = {"tape": {}, "rotor": {}}
        for method, weight in weights.items():
            travel = tapes @ [weight, 1 - weight]
            signals["tape"][method] = travel
            drive, _, rotor = modeled_linkage(time, travel)
            if rotor is not None:
                prediction = np.full(len(time), np.nan)
                prediction[active] = drive.distance(
                    rotor_readout(rotor, 0, PACKET_ROWS, 0)
                )
                signals["rotor"][method] = prediction
        for name, (cycles, scale) in references.items():
            for mode, estimates in signals.items():
                matching = {}
                for method, values in estimates.items():
                    span = robust_span(values[early & np.isfinite(values)])
                    if span > 1e-10:
                        score = score_breaths(time, values, cycles, span, scale)
                        if score["correlation_breaths"] >= 3:
                            matching[method] = score
                by_reference[name][mode].append(matching)
    result = {}
    for name, by_mode in by_reference.items():
        result[name] = {}
        for mode, rows in by_mode.items():
            matched = [row for row in rows if len(row) == len(METHODS)]
            result[name][mode] = {
                "matched_recordings": len(matched),
                "individual_coverage": {
                    method: sum(method in row for row in rows) for method in METHODS
                },
                "scores": {
                    method: metrics_across_recordings([r[method] for r in matched])
                    for method in METHODS
                },
            }
    return {
        "setup_weights": setup_distribution(fitted),
        "setup_recordings": len(fitted),
        "short_variability_setups_without_fallback": accepted_count,
        "references": result,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("depth_archive", type=Path)
    cli.add_argument("transfer_archive", type=Path)
    args = cli.parse_args()
    result = {
        "depth": depth_archive(args.depth_archive),
        "transfer": transfer_archive(args.transfer_archive),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
