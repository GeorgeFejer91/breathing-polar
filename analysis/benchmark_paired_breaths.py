# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare observed breath depth and landmark timing on trials that repeated the same cue."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from benchmark_cue_control import (
    CYCLE_S,
    INFERENCE_TICK_S,
    METHODS,
    MIN_TICKS,
    REFERENCE_SHIFT_S,
)
from benchmark_paired_deviations import (
    DEPTH_FLOOR,
    correlation,
    released_estimates,
    repeat_pairs,
    slope,
)
from benchmark_polar_correlation import ROOT, load_trials
from benchmark_uncued_breaths import event_scores, robust_span, segments, turns
from scipy.stats import spearmanr

FEATURES = ("depth", "peak_time_s", "trough_time_s")
STAGE_COMPARISON = ("control_stage_cue", "control_stage_pause")


@dataclass(frozen=True)
class Slot:
    status: str
    peak: int = -1
    trough: int = -1


def landmarks(time, signal):
    valid = np.isfinite(signal)
    hi, lo, _ = turns(
        signal, segments(time, valid), 0.1 * robust_span(signal, valid), 0.15, 1.5
    )
    return hi, lo


def breath_slots(time, signal, hi, lo):
    """Split after detection, so smoothing and prominence use the original trial."""
    valid = np.isfinite(signal)
    slots = []
    for k in range(4):
        use = (time >= k * CYCLE_S) & (time < (k + 1) * CYCLE_S)
        p, q = hi[use[hi]], lo[use[lo]]
        if (
            use.sum() < MIN_TICKS
            or not valid[use].all()
            or np.any(np.diff(time[use]) > 0.15)
        ):
            slot = Slot("incomplete")
        elif len(p) > 1 or len(q) > 1:
            slot = Slot("multiple turns")
        elif len(p) != 1 or len(q) != 1:
            slot = Slot("missing turn")
        elif p[0] >= q[0]:
            slot = Slot("trough precedes peak")
        else:
            slot = Slot("unique", int(p[0]), int(q[0]))
        slots.append(slot)
    return slots


def measure_slot(time, signal, slot):
    return np.array(
        [signal[slot.peak] - signal[slot.trough], time[slot.peak], time[slot.trough]]
    )


def paired_observations(times, belts, outputs, *, retain_depths=False):
    """Match slot numbers only. Never use a belt event to resolve ambiguous candidate events."""
    reference, independent, assisted = [], [], []
    for t, belt, output in zip(times, belts, outputs, strict=True):
        belt_points, output_points = landmarks(t, belt), landmarks(t, output)
        reference.append(breath_slots(t, belt, *belt_points))
        independent.append(breath_slots(t, output, *output_points))
        common = segments(t, np.isfinite(belt) & np.isfinite(output))
        assisted.append(
            [
                event_scores(ref, obs, t, common, 1.0)[0]
                for ref, obs in zip(belt_points, output_points, strict=True)
            ]
        )
    rows = []
    for k in range(4):
        ref = [slots[k] for slots in reference]
        own = [slots[k] for slots in independent]
        row = {
            "belt_status": tuple(s.status for s in ref),
            "own_status": tuple(s.status for s in own),
        }
        rows.append(row)
        if any(s.status != "unique" for s in ref):
            continue
        ref5, ref6 = (
            measure_slot(t, y, s) for t, y, s in zip(times, belts, ref, strict=True)
        )
        row["reference"] = ref5 - ref6
        same5, same6 = (
            measure_slot(t, y, s) for t, y, s in zip(times, outputs, ref, strict=True)
        )
        if np.isfinite([same5[0], same6[0]]).all():
            row["at_belt_turns"] = same5[0] - same6[0]
        if retain_depths:
            row["belt_depths"] = [float(ref5[0]), float(ref6[0])]
            row["polar_depths_at_belt_turns"] = (
                [float(same5[0]), float(same6[0])] if "at_belt_turns" in row else None
            )
        # A separate retrospective comparison uses Vernier timing to resolve extra
        # Polar detections. Report its coverage explicitly; extra turns are allowed.
        mapped = []
        for t, y, slots, (peaks, troughs) in zip(
            times, outputs, ref, assisted, strict=True
        ):
            high, low = peaks.get(slots.peak), troughs.get(slots.trough)
            if (
                high is not None
                and low is not None
                and high < low
                and np.isfinite(y[high : low + 1]).all()
            ):
                mapped.append(measure_slot(t, y, Slot("matched", high, low)))
        if len(mapped) == 2:
            row["matched_using_belt"] = mapped[0] - mapped[1]
        if any(s.status != "unique" for s in own):
            continue
        pred5, pred6 = (
            measure_slot(t, y, s) for t, y, s in zip(times, outputs, own, strict=True)
        )
        row["at_own_turns"] = pred5 - pred6
        if retain_depths:
            row["polar_depths_at_own_turns"] = [float(pred5[0]), float(pred6[0])]
        # Audit the absolute matching of all four landmarks separately from their differences.
        row["near"] = (
            max(np.abs(pred5[1:] - ref5[1:]).max(), np.abs(pred6[1:] - ref6[1:]).max())
            <= 1 + 1e-9
        )
    return rows


def difference_scores(reference, predicted, reference_threshold, output_threshold):
    ref = np.asarray(reference, float)
    pred = np.asarray(predicted, float)
    finite = np.isfinite(pred)
    x, y = ref[finite], pred[finite]
    material = np.abs(ref) + 1e-9 >= reference_threshold
    observed = finite & material
    # Six-decimal archived values are sufficient to resolve a 0.05-span change.
    # Ignore floating-point cancellation around an exactly tied displayed depth.
    signed = np.sign(ref) * pred
    qualifying = finite & (signed > 1e-9)
    return {
        "reference_pairs": len(ref),
        "available_pairs": int(finite.sum()),
        "r": correlation(x, y) if len(x) >= 3 else None,
        "spearman": float(spearmanr(x, y).statistic)
        if len(x) >= 3 and np.ptp(x) > 1e-9 and np.ptp(y) > 1e-9
        else None,
        "slope": slope(x, y) if len(x) >= 3 else None,
        "median_absolute_error": float(np.median(np.abs(y - x))) if len(x) else None,
        "material_reference_pairs": int(material.sum()),
        "material_available": int(observed.sum()),
        "material_correct_sign": int((material & qualifying).sum()),
        "material_correct_and_resolved": int(
            (material & qualifying & (signed + 1e-9 >= output_threshold)).sum()
        ),
        "material_median_signed_gain": float(np.median(pred[observed] / ref[observed]))
        if observed.any()
        else None,
    }


def summary(rows):
    usable = [r for r in rows if "reference" in r]
    ref = np.array([r["reference"] for r in usable]).reshape(-1, 3)

    def marked(source):
        return np.array([r.get(source, np.full(3, np.nan)) for r in usable]).reshape(
            -1, 3
        )

    own = marked("at_own_turns")
    anchored = np.asarray([r.get("at_belt_turns", np.nan) for r in usable])
    near = np.array([r.get("near", False) for r in usable], dtype=bool)
    measured = np.isfinite(own[:, 0])
    return {
        "nominal_pairs": len(rows),
        "belt_attempt_slot_counts": dict(
            Counter(s for r in rows for s in r["belt_status"])
        ),
        "other_attempt_slot_counts": dict(
            Counter(s for r in rows for s in r["own_status"])
        ),
        "both_belt_attempts_unique": len(usable),
        "both_other_attempts_unique_on_belt_pairs": int(measured.sum()),
        "all_four_other_landmarks_within_1s": int(near.sum()),
        "at_belt_turns": difference_scores(
            ref[:, 0], anchored, DEPTH_FLOOR, DEPTH_FLOOR
        ),
        "at_belt_turns_on_own_subset": difference_scores(
            ref[measured, 0], anchored[measured], DEPTH_FLOOR, DEPTH_FLOOR
        ),
        **{
            source: {
                feature: difference_scores(
                    ref[:, j],
                    predictions[:, j],
                    DEPTH_FLOOR if j == 0 else REFERENCE_SHIFT_S,
                    DEPTH_FLOOR if j == 0 else INFERENCE_TICK_S,
                )
                for j, feature in enumerate(FEATURES)
            }
            for source, predictions in (
                ("at_own_turns", own),
                ("matched_using_belt", marked("matched_using_belt")),
            )
        },
    }


def representative_depth_pair(keys, records):
    """Choose by measured belt depth alone, before considering either Polar turn detector."""
    reference = records[STAGE_COMPARISON[0]]
    material = [
        i
        for i, row in enumerate(reference)
        if "reference" in row and abs(row["reference"][0]) + 1e-9 >= DEPTH_FLOOR
    ]
    if not material:
        return None
    sizes = np.array([abs(reference[i]["reference"][0]) for i in material])
    distances = np.abs(sizes - np.median(sizes))
    tied = [
        material[j]
        for j in np.flatnonzero(
            np.isclose(distances, distances.min(), atol=1e-12, rtol=0)
        )
    ]
    selected = min(tied, key=lambda i: (keys[i]["trial5"], keys[i]["slot"]))
    r = reference[selected]
    result = {
        **keys[selected],
        "belt_depths": r["belt_depths"],
        "belt_delta": r["reference"][0],
        "methods": {},
    }
    for method in STAGE_COMPARISON:
        row = records[method][selected]
        own = row.get("at_own_turns")
        result["methods"][method] = {
            "at_belt_depths": row["polar_depths_at_belt_turns"],
            "at_belt_delta": row.get("at_belt_turns"),
            "own_status": row["own_status"],
            "at_own_depths": row.get("polar_depths_at_own_turns"),
            "at_own_delta": own[0] if own is not None else None,
        }
    return result


def reserved_depth_by_pilot(trials, attempts, methods):
    """Compare trial-aligned estimates on the same recorded repeat-5/6 breaths."""
    rows = {(pilot, method): [] for pilot in (1, 2) for method in methods}
    for pair in repeat_pairs(trials, (5, 6)):
        times = [t.elapsed_ms[t.score_span] / 1000 for t in pair]
        belts = [t.references[t.score_span, 1] for t in pair]
        for method in methods:
            outputs = [attempts[t.pilot, t.number][method][t.score_span] for t in pair]
            rows[pair[0].pilot, method].extend(
                paired_observations(times, belts, outputs)
            )
    return {
        label: {
            m: summary([row for p in pilots for row in rows[p, m]]) for m in methods
        }
        for label, pilots in (("pilot1", (1,)), ("pilot2", (2,)), ("both", (1, 2)))
    }


def report(replay):
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    waves, labels = released_estimates(replay, trials)
    records = {name: {1: [], 2: []} for name in METHODS}
    keys = {1: [], 2: []}
    for a, b in repeat_pairs(trials, (5, 6)):
        keys[a.pilot].extend(
            {
                "condition": a.condition,
                "trial5": a.number,
                "trial6": b.number,
                "slot": k + 1,
            }
            for k in range(4)
        )
        times = [t.elapsed_ms[t.score_span] / 1000 for t in (a, b)]
        belts = [t.references[t.score_span, 1] for t in (a, b)]
        for name in METHODS:
            j = labels.index(name)
            estimates = [waves[t.pilot, t.number][t.score_span, j] for t in (a, b)]
            records[name][a.pilot].extend(
                paired_observations(
                    times, belts, estimates, retain_depths=name in STAGE_COMPARISON
                )
            )
    return {
        "subtraction": "Repeat 5 minus repeat 6 in the same wearer, condition and ten-second cue slot.",
        "depth": "Unsmoothed peak level minus following trough level in each signal's own frozen setup units.",
        "detector": "Per trial and signal, Gaussian smoothing 0.15 s for detection only, prominence 10% of P05–P95, separation 1.5 s. Require one peak followed by one trough in a complete slot of at least 90 native 10 Hz ticks.",
        "matched_using_belt": "Retrospective alternative. Match detected peaks and troughs to Vernier within 1 s, one to one and in time order; allow extra turns. Both endpoints must match in both attempts.",
        "direction_thresholds": {
            "depth_setup_spans": DEPTH_FLOOR,
            "reference_time_s": REFERENCE_SHIFT_S,
            "output_time_s": INFERENCE_TICK_S,
        },
        "aggregation": "Pool available slot differences within each reported group. Direction denominators include all material reference pairs. Slots share trials and people.",
        "example_rule": "Per wearer, take the material absolute Vernier depth difference nearest the wearer's median. Ties use the earliest repeat-5 trial, then earliest ten-second slot (numbered 1–4). Depth arrays follow repeats 5, 6.",
        "examples": {
            f"pilot{p}": representative_depth_pair(
                keys[p], {m: records[m][p] for m in STAGE_COMPARISON}
            )
            for p in (1, 2)
        },
        "groups": {
            label: {
                m: summary([row for p in pilots for row in records[m][p]])
                for m in METHODS
            }
            for label, pilots in (("pilot1", (1,)), ("pilot2", (2,)), ("both", (1, 2)))
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    print(json.dumps(report(cli.parse_args().replay), indent=2, allow_nan=False))
