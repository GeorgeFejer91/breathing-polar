# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "scipy==1.17.0"]
# ///
"""Compare H10 rotor timing methods against airflow and independent aeration."""

import argparse
import json
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import (
    MIN_SPAN_FRACTION,
    median_or_none,
    robust_span,
    rotor_samples,
    score_breaths,
)
from benchmark_circumference_transfer import (
    CHEST_WEIGHT,
    SETUP_END,
    SETUP_START,
    independent_aeration,
    modeled_linkage,
    prepare_flow,
    source_recordings,
)
from scipy.signal import find_peaks

RECIPES = tuple(product((10, 36), ("latest", "linear", "consistent")))
METRICS = (
    "median_r",
    "rise_gain",
    "fall_gain",
    "peak_phase_locking",
    "median_peak_delay_s",
)
GAIN_CONTROL = "100 ms latest"


def packet_prediction(trace, packet_samples, mode):
    """Transmitted samples become usable together at the end of each packet."""
    count = len(trace) // packet_samples
    packets = trace[: count * packet_samples].reshape(count, packet_samples)
    held = np.full(len(trace), np.nan)
    if not count:
        return held
    if mode == "latest":
        shift = 0
    elif mode == "linear":
        width = min(packet_samples, 12)
        grid = np.arange(width, dtype=float) - (width - 1) / 2
        # Center around the final measured sample so a constant packet gives zero slope.
        slopes = (packets[:, -width:] - packets[:, -1:]) @ grid / (grid @ grid)
        shift = (packet_samples / 2) * slopes
    elif mode == "consistent":
        third = min(packet_samples // 3, 5)
        medians = np.median(packets[:, -3 * third :].reshape(count, 3, third), axis=2)
        first, second = np.diff(medians, axis=1).T
        slope = np.where(
            first * second > 0,
            np.copysign(np.minimum(abs(first), abs(second)), second),
            0,
        )
        shift = slope * packet_samples / (2 * third)
    else:
        raise ValueError(f"Unknown packet prediction method: {mode}")

    estimate = packets[:, -1] + shift
    held[packet_samples - 1 :] = np.repeat(estimate, packet_samples)[
        : len(trace) - packet_samples + 1
    ]
    return held


def aeration_breaths(time, signal):
    early = (time >= SETUP_START) & (time < SETUP_END)
    late = time >= SETUP_END
    scale = robust_span(signal[early])
    if scale <= 0 or not np.isfinite(scale):
        return [], None
    late_start = np.flatnonzero(late)[0]
    troughs = find_peaks(-signal[late], prominence=0.10 * scale, distance=100)[0]
    return [
        (a, b, signal[a:b] - signal[a]) for a, b in pairwise(troughs + late_start)
    ], scale


def reference_balance(breaths, scale):
    ratios = []
    for _, _, volume in breaths:
        rise, fall = np.max(volume) - volume[[0, -1]]
        if min(rise, fall) >= MIN_SPAN_FRACTION * scale:
            ratios.append(fall / rise)
    ratio = np.array(ratios)
    return {
        "total": len(ratio),
        "balanced": int(np.count_nonzero((ratio >= 0.8) & (ratio <= 1.2))),
        "median_fall_to_rise": median_or_none(ratio),
    }


def matched_cycle_ratios(flow, aeration):
    """Compare the two references on overlapping complete breaths."""
    ratios = []
    for start, stop, volume in flow:
        for a, b, values in aeration:
            overlap = min(stop, b) - max(start, a)
            union = max(stop, b) - min(start, a)
            if overlap / union < 0.65:
                continue
            rise, fall = np.max(volume) - volume[[0, -1]]
            aeration_rise, aeration_fall = np.max(values) - values[[0, -1]]
            if min(rise, fall, aeration_rise, aeration_fall) > 0:
                ratios.append([fall / rise, aeration_fall / aeration_rise])
    return ratios


def label(recipe):
    count, mode = recipe
    return f"{count * 10} ms {mode}"


def signal_scores(time, signals, cycles, reference_scale, setup_scales):
    return {
        name: score_breaths(time, signal, cycles, setup_scales[name], reference_scale)
        for name, signal in signals.items()
    }


def predictions(time, tapes):
    tape = tapes @ [CHEST_WEIGHT, 1 - CHEST_WEIGHT]
    drive, _, travel = modeled_linkage(time, tape)
    if travel is None:
        return {}, {}
    early = (time >= SETUP_START) & (time < SETUP_END)
    active = time >= SETUP_START
    decoded = rotor_samples(travel, 0)
    signals = {
        "raw tape": tape,
        **{
            label(recipe): np.r_[
                np.full(np.count_nonzero(~active), np.nan),
                drive.distance(packet_prediction(decoded, *recipe)),
            ]
            for recipe in RECIPES
        },
    }
    scales = {}
    for name in signals:
        # All three readouts at the same delivery rate use the same fixed setup gain.
        control = name if name == "raw tape" else name.split()[0] + " ms latest"
        baseline = signals[control][early]
        scales[name] = robust_span(baseline[np.isfinite(baseline)])
    return signals, scales


def summarize(records, source):
    selected = [r for r in records if source in r]
    if not selected:
        return {}
    waveforms = {}
    for name in selected[0][source]:
        waveforms[name] = {
            "people": len(selected),
            "r_at_least_0p9": sum(
                r[source][name]["median_r"] >= 0.90 for r in selected
            ),
            **{
                key: median_or_none(
                    [
                        r[source][name][key]
                        for r in selected
                        if r[source][name][key] is not None
                    ]
                )
                for key in METRICS
            },
        }
    balances = [r["balance_" + source] for r in selected]
    return {
        "scores": waveforms,
        "reference_balance": {
            "breaths": sum(r["total"] for r in balances),
            "balanced": sum(r["balanced"] for r in balances),
            "median_fall_to_rise": median_or_none(
                [r["median_fall_to_rise"] for r in balances]
            ),
        },
    }


def compare_fixed_gain(matched):
    """Fit one positive population gain, with no reference input from test wearers."""
    donors = [row for row in matched if row["subject"] % 3 == 0]
    reserved = [row for row in matched if row["subject"] % 3 != 0]
    measured = [
        row["aeration 0"][GAIN_CONTROL][metric]
        for row in donors
        for metric in ("rise_gain", "fall_gain")
    ]
    typical = median_or_none(measured)
    if typical is None or typical <= 0 or not reserved:
        return None
    gain = 1 / typical
    by_reference = {}
    for key in ("flow", "aeration -0.25", "aeration 0", "aeration 0.25"):
        scores = [row[key][GAIN_CONTROL] for row in reserved]
        baseline = {
            m: median_or_none([r[m] for r in scores])
            for m in ("rise_gain", "fall_gain")
        }
        by_reference[key] = {
            "baseline": baseline,
            "fixed_gain": {m: v * gain for m, v in baseline.items()},
        }
    return {
        "development_people": len(donors),
        "reserved_people": len(reserved),
        "gain": gain,
        "references": by_reference,
    }


def audit(directory):
    records = []
    for subject, raw, published in source_recordings(directory):
        experiment, error = prepare_flow(raw)
        if error:
            continue
        time, tapes, breaths, scale = experiment
        signals, scales = predictions(time, tapes)
        if not signals or min(scales.values()) <= 1e-10:
            continue
        flow = signal_scores(time, signals, breaths, scale, scales)
        if any(r["median_r"] is None for r in flow.values()):
            continue
        row = {
            "subject": subject,
            "flow": flow,
            "balance_flow": reference_balance(breaths, scale),
        }
        aeration = independent_aeration(raw, published, time, start_s=SETUP_START)
        if aeration is not None:
            for shift, trace in zip((-0.25, 0, 0.25), aeration, strict=True):
                source = f"aeration {shift:g}"
                at = np.r_[np.full(np.count_nonzero(time < SETUP_START), np.nan), trace]
                cycles, span = aeration_breaths(time, at)
                if len(cycles) < 3:
                    continue
                score = signal_scores(time, signals, cycles, span, scales)
                if all(
                    r["median_r"] is not None and r["correlation_breaths"] >= 3
                    for r in score.values()
                ):
                    row[source] = score
                    row["balance_" + source] = reference_balance(cycles, span)
                    if shift == 0:
                        row["matched_cycle_ratios"] = matched_cycle_ratios(
                            breaths, cycles
                        )
        records.append(row)
    matched = [
        r for r in records if all(f"aeration {s:g}" in r for s in (-0.25, 0, 0.25))
    ]
    same = np.asarray(
        [pair for row in matched for pair in row["matched_cycle_ratios"]]
    ).reshape(-1, 2)
    results = {
        "flow": summarize(records, "flow"),
        "matched_references": {
            key: summarize(matched, key)
            for key in ("flow", "aeration -0.25", "aeration 0", "aeration 0.25")
        },
        "noise_check": simulated_holds(),
        "fixed_gain": compare_fixed_gain(matched),
        "same_breaths": {
            "people": sum(bool(row["matched_cycle_ratios"]) for row in matched),
            "cycles": len(same),
            **{
                key: {
                    "median_fall_to_rise": median_or_none(same[:, col]),
                    "balanced": int(
                        np.count_nonzero((same[:, col] >= 0.8) & (same[:, col] <= 1.2))
                    ),
                }
                for col, key in enumerate(("flow", "aeration"))
            },
        },
    }
    return {**results, "recordings": records}


def simulated_holds():
    time = np.arange(2400) / 100
    steady = np.repeat([-0.8, 1.6, 1.68, -1.2], 600)
    noisy = steady + np.random.default_rng(42).normal(0, 0.01, len(time))
    result = {}
    for recipe in RECIPES:
        trace = packet_prediction(noisy, *recipe)
        errors = [
            np.quantile(
                abs(trace[int(s * 100) : int((s + 1) * 100)] - steady[int(s * 100)]),
                0.95,
            )
            for s in (4, 10, 16, 22)
        ]
        result[label(recipe)] = {
            "max_p95_noise_in_final_second_spans": float(max(errors))
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    print(json.dumps(audit(args.directory), indent=2, allow_nan=False))
