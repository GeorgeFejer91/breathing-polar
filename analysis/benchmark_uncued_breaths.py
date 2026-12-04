# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare breath depth and independently detected turn times on the final uncued baselines."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import FAST, final_readouts, prepare_baselines
from benchmark_repeat_setup import repeat_setup_readouts
from polar_repeat_setup import HZ, MATCHED_TIMING, STRONG
from reconstruct_pilot_feedback import ROOT, read_recording
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits


def segments(time, valid):
    """Split at missing observations and missing ticks on the 10 Hz inference clock."""
    idx = np.flatnonzero(valid)
    if not len(idx):
        return []
    gaps = (np.diff(idx) != 1) | (np.diff(time[idx]) > 1.5 / HZ)
    return [
        slice(part[0], part[-1] + 1) for part in np.split(idx, np.flatnonzero(gaps) + 1)
    ]


def turns(signal, spans, threshold, smooth_s, distance_s):
    peaks, troughs, cycles = [], [], []
    for section in spans:
        raw = signal[section]
        smooth = gaussian_filter1d(raw, smooth_s * HZ) if smooth_s else raw
        hi, _ = find_peaks(smooth, prominence=threshold, distance=distance_s * HZ)
        lo, _ = find_peaks(-smooth, prominence=threshold, distance=distance_s * HZ)
        peaks.extend(hi + section.start)
        troughs.extend(lo + section.start)
        # A complete cycle has two bounding troughs and exactly one internal peak.
        # The signed observed rise must reach the same minimum as turn detection.
        for start, end in pairwise(lo):
            inside = hi[(hi > start) & (hi < end)]
            if len(inside) == 1 and raw[inside[0]] - raw[start] >= threshold:
                cycles.append(
                    (
                        start + section.start,
                        inside[0] + section.start,
                        end + section.start,
                    )
                )
    return (
        np.asarray(peaks, int),
        np.asarray(troughs, int),
        np.asarray(cycles, int).reshape(-1, 3),
    )


def ordered_pairs(reference, output, time, tolerance_s):
    """Maximize one-to-one matches then minimize their summed absolute time errors."""
    n, m = len(reference), len(output)
    count = np.zeros((n + 1, m + 1), dtype=int)
    error = np.zeros_like(count, dtype=float)
    step = np.zeros_like(count)
    for i, a in enumerate(reference, 1):
        for j, b in enumerate(output, 1):
            choices = [
                (count[i - 1, j], -error[i - 1, j], 1),
                (count[i, j - 1], -error[i, j - 1], 2),
            ]
            delta = round(abs(time[a] - time[b]), 9)
            if delta <= tolerance_s:
                choices.append(
                    (count[i - 1, j - 1] + 1, -error[i - 1, j - 1] - delta, 3)
                )
            count[i, j], neg_error, step[i, j] = max(choices)
            error[i, j] = -neg_error
    result = {}
    i, j = n, m
    while i and j:
        kind = step[i, j]
        if kind == 3:
            result[reference[i - 1]] = output[j - 1]
        i -= kind != 2
        j -= kind != 1
    return result


def event_scores(reference, output, time, common, tolerance_s):
    pairs = {}
    for section in common:
        ref = reference[(reference >= section.start) & (reference < section.stop)]
        polar = output[(output >= section.start) & (output < section.stop)]
        pairs.update(ordered_pairs(ref, polar, time, tolerance_s))
    deltas = np.round([time[polar] - time[ref] for ref, polar in pairs.items()], 9)
    n, m, matched = len(reference), len(output), len(deltas)
    return pairs, {
        "belt": n,
        "polar": m,
        "matched": matched,
        "missed_belt": n - matched,
        "extra_polar": m - matched,
        "precision": matched / m if m else None,
        "recall": matched / n if n else None,
        "f1": 2 * matched / (n + m) if n + m else None,
        "median_signed_s": float(np.median(deltas)) if matched else None,
        "median_absolute_s": float(np.median(np.abs(deltas))) if matched else None,
        "p90_absolute_s": float(np.quantile(np.abs(deltas), 0.9)) if matched else None,
    }


def amplitude_scores(belt, polar, contiguous):
    """Equal-time or independently matched signed excursions in frozen setup units."""
    n = len(belt)
    variable = n >= 3 and np.ptp(belt) > 0 and np.ptp(polar) > 0
    rb, rp = np.diff(belt)[contiguous], np.diff(polar)[contiguous]
    changing = len(rb) >= 3 and np.ptp(rb) > 0 and np.ptp(rp) > 0
    same = int(np.sum(np.sign(rb) == np.sign(rp)))
    positive = belt > 0
    quartiles = {}
    if n:
        q1, q3 = np.quantile(belt, [0.25, 0.75])
        for name, mask in (("shallow", belt <= q1), ("deep", belt >= q3)):
            quartiles[name] = {
                "n": int(mask.sum()),
                "belt": float(np.median(belt[mask])),
                "polar": float(np.median(polar[mask])),
            }
    return {
        "n": n,
        "spearman": float(spearmanr(belt, polar).statistic) if variable else None,
        "pearson": float(np.corrcoef(belt, polar)[0, 1]) if variable else None,
        "positive_belt_excursions": int(positive.sum()),
        "correct_direction": int((polar[positive] > 0).sum()),
        "median_signed_gain": float(np.median(polar[positive] / belt[positive]))
        if positive.any()
        else None,
        "successive_changes": len(rb),
        "successive_direction_agreement": same,
        "successive_change_spearman": float(spearmanr(rb, rp).statistic)
        if changing
        else None,
        "quartiles": quartiles,
    }


def cycle_scores(belt, polar, ref_cycles, output_cycles):
    a, b, c = ref_cycles.T
    x, y, z = output_cycles.T
    successive = (c[:-1] == a[1:]) & (z[:-1] == x[1:])
    return {
        "rise": amplitude_scores(belt[b] - belt[a], polar[y] - polar[x], successive),
        "fall": amplitude_scores(belt[b] - belt[c], polar[y] - polar[z], successive),
    }


def pace_changes(time, reference, matched, troughs, polar_troughs, common):
    """Compare successive cycle lengths. The denominator depends only on the belt."""
    cycles = set(map(tuple, matched))
    trough_order = {value: i for i, value in enumerate(polar_troughs)}
    changes = []
    for first, second in pairwise(reference):
        a, b = first[0], first[2]
        c = second[2]
        if b != second[0]:
            continue
        # Round to the recorded precision before applying the one-second threshold.
        delta = round(float(time[c] - 2 * time[b] + time[a]), 8)
        if abs(delta) < 1:
            continue
        output = [troughs.get(i) for i in (a, b, c)]
        polar_delta = None
        full = False
        if all(i is not None for i in output):
            i, j, k = output
            consecutive = trough_order[i] + 1 == trough_order[j] == trough_order[k] - 1
            covered = any(
                span.start <= min(a, i) and max(c, k) < span.stop for span in common
            )
            if consecutive and covered:
                polar_delta = round(float(time[k] - 2 * time[j] + time[i]), 8)
                full = tuple(first) in cycles and tuple(second) in cycles
        changes.append(
            {
                "end_s": round(float(time[c]), 4),
                "belt_period_change_s": delta,
                "polar_period_change_s": polar_delta,
                "both_peaks_matched": full,
            }
        )
    result = {"minimum_change_s": 1.0, "eligible": len(changes)}
    for name in ("full_cycles", "troughs_only"):
        rows = [
            r
            for r in changes
            if r["polar_period_change_s"] is not None
            and (name == "troughs_only" or r["both_peaks_matched"])
        ]
        result[name] = {
            "measurable": len(rows),
            "recovered": sum(
                1
                for r in rows
                if abs(r["polar_period_change_s"]) >= 1
                and r["belt_period_change_s"] * r["polar_period_change_s"] > 0
            ),
        }
    return {**result, "changes": changes}


def robust_span(x, finite):
    return float(np.ptp(np.quantile(x[finite], [0.05, 0.95]))) if finite.any() else 0.0


def score(
    time,
    belt,
    polar,
    *,
    prominence=0.10,
    smooth_s=0.15,
    distance_s=1.5,
    tolerance_s=1.0,
    shared_prominence=False,
    raw_polar=False,
    polar_smooth_s=None,
    include_cycles=False,
):
    time, belt, polar = (np.asarray(x, dtype=float) for x in (time, belt, polar))
    if (
        time.ndim != 1
        or time.shape != belt.shape
        or time.shape != polar.shape
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError(
            "Expected synchronized 10 Hz traces on an increasing finite clock"
        )
    fb, fp = np.isfinite(belt), np.isfinite(polar)
    belt_threshold = prominence * robust_span(belt, fb)
    polar_threshold = (
        belt_threshold if shared_prominence else prominence * robust_span(polar, fp)
    )
    high, low, ref = turns(
        belt, segments(time, fb), belt_threshold, smooth_s, distance_s
    )
    if polar_smooth_s is None:
        polar_smooth_s = smooth_s
    phigh, plow, out = turns(
        polar,
        segments(time, fp),
        polar_threshold,
        0 if raw_polar else polar_smooth_s,
        distance_s,
    )
    common = segments(time, fb & fp)
    peaks, peak_scores = event_scores(high, phigh, time, common, tolerance_s)
    troughs, trough_scores = event_scores(low, plow, time, common, tolerance_s)
    # Keep reference events outside overlap in event denominators. A reference
    # cycle can be scored in amplitude only when its whole interval has coverage.
    valid = np.zeros(len(ref), dtype=bool)
    for part in common:
        valid |= (ref[:, 0] >= part.start) & (ref[:, 2] < part.stop)
    supported = ref[valid]
    polar_cycles = {tuple(c) for c in out}
    matched_ref, matched_out = [], []
    for a, b, c in supported:
        candidate = (troughs.get(a), peaks.get(b), troughs.get(c))
        if candidate in polar_cycles:
            matched_ref.append((a, b, c))
            matched_out.append(candidate)
    match = np.asarray(matched_ref, int).reshape(-1, 3)
    mapped = np.asarray(matched_out, int).reshape(-1, 3)
    report = {
        "ticks": len(time),
        "belt_ticks": int(fb.sum()),
        "polar_ticks": int(fp.sum()),
        "common_ticks": int((fb & fp).sum()),
        "belt_prominence": belt_threshold,
        "polar_prominence": polar_threshold,
        "peaks": peak_scores,
        "troughs": trough_scores,
        "belt_cycles": len(ref),
        "polar_cycles": len(out),
        "covered_belt_cycles": len(supported),
        "pace_changes": pace_changes(time, ref, match, troughs, plow, common),
        "at_belt_turns": cycle_scores(belt, polar, supported, supported),
        "at_matched_turns": cycle_scores(belt, polar, match, mapped),
    }
    if include_cycles:
        report["cycles"] = [
            {
                "start_s": float(time[a]),
                "peak_s": float(time[b]),
                "end_s": float(time[c]),
                "belt_rise": float(belt[b] - belt[a]),
                "polar_rise": float(polar[b] - polar[a]),
                "belt_fall": float(belt[b] - belt[c]),
                "polar_fall": float(polar[b] - polar[c]),
            }
            for a, b, c in supported
        ]
    return report


SENSITIVITIES = {
    "prominence_5pct": {"prominence": 0.05},
    "prominence_20pct": {"prominence": 0.20},
    "smooth_100ms": {"smooth_s": 0.10},
    "smooth_300ms": {"smooth_s": 0.30},
    "separation_1s": {"distance_s": 1.0},
    "separation_2s": {"distance_s": 2.0},
    "match_500ms": {"tolerance_s": 0.5},
    "match_1500ms": {"tolerance_s": 1.5},
    "same_absolute_prominence": {"shared_prominence": True},
    "unsmoothed_polar_turns": {"raw_polar": True},
    "unsmoothed_both": {"smooth_s": 0.0},
    "polar_smooth_1s": {"polar_smooth_s": 1.0},
}


def comparison(time, belt, polar):
    result = {
        "primary": score(time, belt, polar, include_cycles=True),
        "sensitivity": {},
    }
    for label, kwargs in SENSITIVITIES.items():
        alt = score(time, belt, polar, **kwargs)
        depth = alt["at_belt_turns"]["rise"]
        row = {
            "n_cycles": depth["n"],
            "depth_spearman": depth["spearman"],
            "median_rise_gain": depth["median_signed_gain"],
            "pace_changes": {
                k: v for k, v in alt["pace_changes"].items() if k != "changes"
            },
        }
        for event in ("peaks", "troughs"):
            group = alt[event]
            row[event] = {
                k: group[k]
                for k in ("belt", "polar", "matched", "median_signed_s", "f1")
            }
        result["sensitivity"][label] = row
    return result


def analyze(streams):
    timeline, belt = prepare_baselines(streams)
    start, stop = timeline.periods["post_baseline"]
    raw = streams["Accelerometer"][1]
    fast = final_readouts(
        timeline.packet,
        timeline.xyz,
        {30: timeline.range_setup},
        timeline.windows,
        timeline.clock,
        raw,
        stop,
    )[FAST]
    two_breath, _ = repeat_setup_readouts(timeline, raw, projection_matched=True)
    waves = {
        "fast": fast,
        "gain": two_breath[STRONG + " cue anchors"],
        "matched": two_breath[MATCHED_TIMING],
    }
    selected = (timeline.clock >= start) & (timeline.clock < stop)
    time = timeline.clock[selected] - start
    return {
        "methods": {
            name: comparison(time, belt[selected], y[selected])
            for name, y in waves.items()
        }
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    args = parser.parse_args()
    files = sorted(args.data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected both original Polar pilot exports")
    with threadpool_limits(1):
        pilots = {
            str(n): analyze(read_recording(f.parent)) for n, f in enumerate(files, 1)
        }
    print(
        json.dumps(
            {
                "primary_detection": {
                    "smoothing_s": 0.15,
                    "minimum_separation_s": 1.5,
                    "prominence_fraction": 0.10,
                    "prominence_base": "Within-channel 5th to 95th percentile span",
                    "match_tolerance_s": 1.0,
                    "positive_latency": "Polar turn follows belt turn",
                    "amplitude": "Original, unsmoothed excursion on the independently fixed setup scale",
                    "cycle": "Trough to trough with exactly one peak; rise must reach the prominence threshold",
                },
                "pilots": pilots,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
