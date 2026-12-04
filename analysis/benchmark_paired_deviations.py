# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Measure whether a Polar estimate follows same-cue differences between recorded breaths."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import load_trials
from reconstruct_pilot_feedback import ROOT

STEP_MS = 100
CYCLE_MS = 10000
DEPTH_FLOOR = 0.05


def matched_indices(trial_a, trial_b):
    """Match native 10 Hz ticks by elapsed time, resolving midpoint ties toward the earlier B tick."""
    a, b = trial_a.elapsed_ms, trial_b.elapsed_ms
    if (
        not len(a)
        or not len(b)
        or np.any(np.diff(a) != STEP_MS)
        or np.any(np.diff(b) != STEP_MS)
    ):
        raise ValueError(
            "Both attempts must use the recorded uniform 10 Hz inference ticks"
        )
    shift = int(np.ceil((a[0] - b[0]) / STEP_MS - 0.5))
    ia = np.arange(len(a))[trial_a.score_span]
    valid_b = np.arange(len(b))[trial_b.score_span]
    ib = ia + shift
    keep = np.isin(ib, valid_b)
    return ia[keep], ib[keep]


def correlation(a, b):
    a, b = a - np.mean(a), b - np.mean(b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 1e-12 else None


def slope(reference, estimate):
    a, b = reference - np.mean(reference), estimate - np.mean(estimate)
    denominator = a @ a
    return float(a @ b / denominator) if denominator > 1e-12 else None


def remove_cue(values, cue):
    cue = cue - np.mean(cue)
    coefficient = slope(cue, values)
    return values - coefficient * cue if coefficient is not None else values


def larger_breaths(time_a, time_b, belts, outputs):
    """Compare within-cycle robust excursion only where the reference change is substantial."""

    def depth_change(values, tail):
        low, high = np.quantile(values, (tail, 1 - tail), axis=0)
        return float((high - low)[0] - (high - low)[1])

    gains, reference_changes = [], []
    for cycle in range(4):
        # Paired observations must belong to this nominal ten-second cycle in both attempts.
        use = (time_a // CYCLE_MS == cycle) & (time_b // CYCLE_MS == cycle)
        if use.sum() < 90:
            continue

        reference = depth_change(belts[use], 0.1)
        alternate = depth_change(belts[use], 0.05)
        if abs(reference) < DEPTH_FLOOR or np.sign(reference) * alternate < DEPTH_FLOOR:
            continue
        reference_changes.append(reference)
        gains.append(depth_change(outputs[use], 0.1) / reference)
    return reference_changes, gains


def sustained_level_gains(time_a, time_b, delta_belt, delta_polar):
    """Same-time level differences persisting in both halves of a two-second window."""
    result = []
    seconds_a, seconds_b = time_a // 1000, time_b // 1000
    for start in range(0, 40, 2):
        parts = [(seconds_a == s) & (seconds_b == s) for s in (start, start + 1)]
        if min(np.sum(block) for block in parts) < 9:
            continue
        first, second = [np.mean(delta_belt[block]) for block in parts]
        if min(abs(first), np.sign(first) * second) < DEPTH_FLOOR:
            continue
        use = parts[0] | parts[1]
        result.append(float(np.mean(delta_polar[use]) / np.mean(delta_belt[use])))
    return result


def released_estimates(directory, trials, *, control_projection=None):
    groups = []
    methods = []
    for filename, keep in (
        ("pilot-winners-control.json", None),
        ("pilot-winners-harmonic.json", ["harmonic_guarded"]),
    ):
        payload = (
            control_projection
            if filename == "pilot-winners-control.json"
            and control_projection is not None
            else json.loads((directory / filename).read_bytes())
        )
        columns = payload["columns"] if keep is None else keep
        indices = [1 + payload["columns"].index(name) for name in columns]
        groups.append(
            (
                {
                    (row["condition"], row["repeat"]): row["tracks"]
                    for row in payload["trials"]
                },
                indices,
            )
        )
        methods.extend(columns)
    estimates = {}
    for trial in trials:
        values = []
        for slots, indices in groups:
            rows = np.asarray(
                slots[trial.condition, trial.repeat][trial.pilot - 1], dtype=float
            )
            if not np.array_equal(rows[:, 0], trial.elapsed_ms):
                raise ValueError(
                    "Released estimate has changed its native replay ticks"
                )
            values.append(rows[:, indices])
        estimates[trial.pilot, trial.number] = np.column_stack(
            (*values, trial.references[:, 0])
        )
    return estimates, [*methods, "recorded_cue"]


def pair_scores(time_a, time_b, cues, belts, attempts):
    db = belts[:, 0] - belts[:, 1]
    dp = attempts[:, 0] - attempts[:, 1]
    dc = cues[:, 0] - cues[:, 1]
    own = float(np.sqrt(np.mean((attempts - belts) ** 2)))
    swapped = float(np.sqrt(np.mean((attempts - belts[:, ::-1]) ** 2)))
    own_r = [correlation(belts[:, i], attempts[:, i]) for i in range(2)]
    swapped_r = [correlation(belts[:, 1 - i], attempts[:, i]) for i in range(2)]
    centered_b, centered_p = remove_cue(db, dc), remove_cue(dp, dc)
    depth_change, depth_gain = larger_breaths(time_a, time_b, belts, attempts)
    return {
        "delta_r": correlation(db, dp),
        "delta_slope": slope(db, dp),
        "cue_adjusted_delta_r": correlation(centered_b, centered_p),
        "cue_adjusted_delta_slope": slope(centered_b, centered_p),
        "signed_mean_level_difference_error": float(np.mean(dp - db)),
        "absolute_mean_level_difference_error": float(abs(np.mean(dp - db))),
        "own_level_rmse": own,
        "swapped_level_rmse": swapped,
        "swap_rmse_advantage": swapped - own,
        "own_r": float(np.mean(own_r)) if None not in own_r else None,
        "swapped_r": float(np.mean(swapped_r)) if None not in swapped_r else None,
        "swap_delta_r": float(np.mean(own_r) - np.mean(swapped_r))
        if None not in own_r + swapped_r
        else None,
        "depth_reference_changes": depth_change,
        "depth_gains": depth_gain,
        "sustained_level_gains": sustained_level_gains(time_a, time_b, db, dp),
    }


def pair_record(a, b, estimates, methods):
    ia, ib = matched_indices(a, b)
    am = np.asarray(estimates[a.pilot, a.number], dtype=float)
    bm = np.asarray(estimates[b.pilot, b.number], dtype=float)
    if am.shape != (len(a.elapsed_ms), len(methods)) or bm.shape != (
        len(b.elapsed_ms),
        len(methods),
    ):
        raise ValueError("Provide full native tick by method matrices for each attempt")
    shared = np.isfinite(
        np.column_stack((am[ia], bm[ib], a.references[ia], b.references[ib]))
    ).all(axis=1)
    ticks = len(ia)
    ia, ib = ia[shared], ib[shared]
    if len(ia) < 300:
        raise ValueError(f"Under 30 shared seconds for {a.pilot} {a.condition}")
    cues, belts = [
        np.column_stack((a.references[ia, i], b.references[ib, i])) for i in (0, 1)
    ]
    ta, tb = a.elapsed_ms[ia], b.elapsed_ms[ib]
    dc = cues[:, 0] - cues[:, 1]
    db = belts[:, 0] - belts[:, 1]
    return {
        "pilot": a.pilot,
        "condition": a.condition,
        "numbers": [a.number, b.number],
        "native_matched_ticks": ticks,
        "scored_ticks": len(ia),
        "offset_a_minus_b_ms": float(ta[0] - tb[0]),
        "cue_absolute_peak_difference": float(np.max(np.abs(dc))),
        "cue_difference_rms": float(np.sqrt(np.mean(dc**2))),
        "belt_difference_rms": float(np.sqrt(np.mean(db**2))),
        "cue_agreement_r": correlation(cues[:, 0], cues[:, 1]),
        "methods": {
            name: pair_scores(
                ta, tb, cues, belts, np.column_stack((am[ia, i], bm[ib, i]))
            )
            for i, name in enumerate(methods)
        },
    }


def summarize(records, methods):
    report = {}
    for method in methods:
        scores = [p["methods"][method] for p in records]
        # One condition per pair. Require equal numbers of conditions across pilots.
        scalar = {}
        for key in scores[0]:
            if key in (
                "depth_reference_changes",
                "depth_gains",
                "sustained_level_gains",
            ):
                continue
            values = [s[key] for s in scores]
            scalar[key] = float(np.mean(values)) if None not in values else None
        gains = [np.asarray(s["depth_gains"]) for s in scores]
        available = [v for v in gains if len(v)]
        all_gains = np.concatenate(available) if available else np.array([])
        level_gains = [g for s in scores for g in s["sustained_level_gains"]]
        report[method] = {
            **scalar,
            "lower_own_rmse_pairs": sum(
                s["swap_rmse_advantage"] > 1e-12 for s in scores
            ),
            "positive_delta_r_pairs": sum(
                s["delta_r"] is not None and s["delta_r"] > 0 for s in scores
            ),
            "qualifying_depth_cycles": len(all_gains),
            "pairs_with_depth_cycles": len(available),
            "correct_depth_order_cycles": int((all_gains > 0).sum()),
            "qualifying_sustained_level_windows": len(level_gains),
            "correct_sustained_level_order": sum(g > 0 for g in level_gains),
            "median_sustained_level_gain": float(np.median(level_gains))
            if level_gains
            else None,
            "median_depth_difference_gain_over_cycles": float(np.median(all_gains))
            if len(all_gains)
            else None,
        }
    return {
        "pairs": len(records),
        "native_matched_ticks": sum(row["native_matched_ticks"] for row in records),
        "scored_ticks": sum(row["scored_ticks"] for row in records),
        "max_native_mismatch_ms": max(
            abs(row["offset_a_minus_b_ms"]) for row in records
        ),
        "max_cue_difference": max(
            row["cue_absolute_peak_difference"] for row in records
        ),
        "minimum_cue_agreement_r": min(
            (
                row["cue_agreement_r"]
                for row in records
                if row["cue_agreement_r"] is not None
            ),
            default=None,
        ),
        "mean_within_pair_cue_difference_rms": float(
            np.mean([row["cue_difference_rms"] for row in records])
        ),
        "mean_within_pair_belt_difference_rms": float(
            np.mean([row["belt_difference_rms"] for row in records])
        ),
        "methods": report,
    }


def evaluate(trials, estimates, methods, repeats=(5, 6)):
    """Score paired attempts from one or both pilots. Estimate rows follow each full Trial.elapsed_ms."""
    if len(set(repeats)) != 2 or len(repeats) != 2 or len(set(methods)) != len(methods):
        raise ValueError("Provide two distinct repeats and unique method names")
    pairs = {}
    for trial in trials:
        if trial.repeat in repeats:
            group = pairs.setdefault((trial.pilot, trial.condition), {})
            if trial.repeat in group:
                raise ValueError("Duplicate attempt")
            group[trial.repeat] = trial
    if not pairs or any(len(group) != 2 for group in pairs.values()):
        raise ValueError("Each selected pilot and condition requires both repeats")
    pilots = sorted({key[0] for key in pairs})
    conditions = {key[1] for key in pairs}
    if set(pairs) != {(p, c) for p in pilots for c in conditions}:
        raise ValueError("Expected the same conditions in each pilot")
    records = [
        pair_record(group[repeats[0]], group[repeats[1]], estimates, methods)
        for _, group in sorted(pairs.items())
    ]
    return {
        "balanced": summarize(records, methods),
        "pilots": {
            str(p): summarize([row for row in records if row["pilot"] == p], methods)
            for p in pilots
        },
        "pairs": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    directory = parser.parse_args().replay
    trials = [t for t in load_trials(directory) if t.repeat in (5, 6)]
    estimates, methods = released_estimates(directory, trials)
    print(json.dumps(evaluate(trials, estimates, methods), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
