# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare chest-tilt histories from separate intervals in each pilot; Vernier is used only for scoring."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from benchmark_depth_sensor_range import angular_range_degrees
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import packet_grid, unit
from benchmark_repeat_setup import repeat_setup_readouts
from benchmark_rest_breaks import rest_breaks
from polar_repeat_setup import HZ, MATCHED_TIMING
from reconstruct_pilot_feedback import ROOT, previous_indices, read_recording
from threadpoolctl import threadpool_limits

BLOCK = 4 * HZ
HISTORY = 2 * HZ
EDGE = HZ // 2
FRESH = 0.50

METHOD = (
    "Within each wearer, partition the 12 reserved trial score spans and all three breaks and final rest "
    "into disjoint 40-tick blocks, anchored at each interval's first scored 10 Hz tick; discard end remainders. "
    "Within trials, published spans already enforce common recorded channel availability. A tick uses the latest "
    "completed native packet's final 120 ms XYZ mean, normalized to unit length in device coordinates. "
    "All 40 ticks must have packet age <=0.50 s with contributing raw samples inside the original interval. "
    "The initial 0.30 s freshness rule produced zero blocks before Vernier scoring (packet spacing around 0.36 s). "
    "Minimize RMS of absolute angles at corresponding lags over the final 20 ticks; 1 and 40 ticks are "
    "sensitivities. No recentering, sign flip, rotation, cue, or time shift. The search is retrospective "
    "and allows earlier or later neighbors. Exclude every block from the query interval. Select before "
    "using the belt or readout. Closest-quarter ties included. Directed queries can reuse the same neighbor. "
    "Level is the final five-tick median; signed change subtracts the first five-tick median of the final "
    "20 ticks. Vernier uses the original calibration scale. The frozen matched-timing readout uses its own "
    "Polar-only setup. Missing scoring values never trigger a replacement neighbor. Typical-other-context "
    "comparisons take the median across all eligible candidates for each query, then quantiles across the "
    "same queries as the closest quarter. Examples use sensor distance only. The exported closest pair has "
    "20 actual plotted samples; start/end seconds are relative to each context marker. Secondary within-group "
    "sensitivity repeats the search among only paced or only uncued intervals after examining the primary results. "
    "Small distances depend on sample density. This is a comparison of recorded examples, not an error bound."
)


def covered_blocks(ix, fresh, first_raw, marker):
    """Keep disjoint complete blocks with no stale tick or pre-marker raw sample."""
    if not np.all(np.diff(ix) == 1):
        raise ValueError("Discontinuous scored clock")
    count = len(ix) // BLOCK
    windows = ix[: count * BLOCK].reshape(count, BLOCK)
    eligible = fresh[windows].all(axis=1) & (first_raw[windows[:, 0]] >= marker)
    return windows[eligible], count


def blocks(streams, trials):
    t, belt = prepare_baselines(streams)
    xyz, fresh, _ = packet_grid(t.packet, t.xyz, t.clock, max_age=FRESH)
    fresh &= np.linalg.norm(xyz, axis=1) > 0
    direction = unit(xyz)
    rate = streams["Accelerometer"][2]
    packet_first = (
        t.packet[previous_indices(t.packet, t.clock)] - (round(0.12 * rate) - 1) / rate
    )
    readouts, _ = repeat_setup_readouts(t, None, projection_matched=True)
    polar = readouts[MATCHED_TIMING]
    starts = {n: start for n, _, _, start, _ in t.windows}
    tick_indices = t.trial_indices(trials)
    intervals = [
        (
            starts[s.number],
            f"trial_{s.number}",
            "paced",
            tick_indices[s.number][s.score_span],
        )
        for s in trials
    ]
    rests = [
        (f"break_after_{n}", start, stop)
        for n, start, stop, _ in rest_breaks(
            *streams["markers"][:2], t.windows, streams["stim"][0]
        )
    ]
    for name, start, stop in [*rests, ("final", *t.periods["post_baseline"])]:
        intervals.append(
            (
                start,
                name,
                "uncued",
                np.flatnonzero((t.clock >= start) & (t.clock < stop)),
            )
        )
    ids, groups, selected, markers, counts = [], [], [], [], {}
    for start, label, group, ix in sorted(intervals, key=lambda row: row[0]):
        windows, count = covered_blocks(ix, fresh, packet_first, start)
        ids.extend([label] * len(windows))
        groups.extend([group] * len(windows))
        selected.extend(windows)
        markers.extend([start] * len(windows))
        counts[label] = {
            "eligible": len(windows),
            "complete_blocks_before_polar_qc": count,
        }
    if len(set(ids)) < 2:
        raise ValueError(
            "Insufficient independent intervals after Polar coverage screening"
        )
    ticks = np.asarray(selected)
    times = t.clock[ticks] - np.asarray(markers)[:, None]
    return (
        np.asarray(ids),
        np.asarray(groups),
        times,
        direction[ticks],
        belt[ticks],
        polar[ticks],
        counts,
        angular_range_degrees(t.range_setup),
    )


def nearest_histories(tilts, labels, ticks):
    """Rank by absolute orientation at corresponding lags; ties use chronological index."""
    if not 1 <= ticks <= tilts.shape[1]:
        raise ValueError("History extends outside a block")
    history = tilts[:, -ticks:]
    angles = np.arccos(np.clip(np.einsum("itd,jtd->ijt", history, history), -1, 1))
    distance = np.rad2deg(np.sqrt(np.mean(angles**2, axis=2)))
    distance[labels[:, None] == labels[None, :]] = np.inf
    if not np.isfinite(distance).any(axis=1).all():
        raise ValueError("Every query requires a distinct eligible context")
    other = distance.argmin(axis=1)
    return other, distance[np.arange(len(other)), other]


def level_change(values):
    last = np.median(values[:, -EDGE:], axis=1)
    first = np.median(values[:, -HISTORY : -HISTORY + EDGE], axis=1)
    continuous = np.isfinite(values[:, -HISTORY:]).all(axis=1)
    return last, np.where(continuous, last - first, np.nan)


def quantiles(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return dict(
        zip(
            ("p10", "p50", "p90"),
            map(float, np.quantile(x, (0.1, 0.5, 0.9))),
            strict=True,
        )
    )


def summary(sel, other, distance, labels, groups, level, move, polar_level):
    q = np.flatnonzero(sel)
    c = other[q]
    delta = abs(level[q] - level[c])
    motion = abs(move[q] - move[c])
    estimate = abs(polar_level[q] - polar_level[c])
    scored = np.isfinite(delta)
    valid_motion = np.isfinite(motion)
    both_active = (abs(move[q]) >= 0.1) & (abs(move[c]) >= 0.1)
    mismatch = delta >= 0.25
    unique = {tuple(sorted((a, b))) for a, b in zip(q, c, strict=True)}
    return {
        "queries": len(q),
        "unique_pairs": len(unique),
        "query_contexts": len(set(labels[q])),
        "neighbor_contexts": len(set(labels[c])),
        "distinct_neighbors": len(set(c)),
        "query_to_neighbor_group": dict(
            Counter(f"{a}_to_{b}" for a, b in zip(groups[q], groups[c], strict=True))
        ),
        "rms_angle_deg": quantiles(distance[q]),
        "scored_level_pairs": int(scored.sum()),
        "abs_belt_level_difference": quantiles(delta),
        "level_difference_ge_0.25": int(mismatch.sum()),
        "scored_movement_pairs": int(valid_motion.sum()),
        "abs_belt_move_difference": quantiles(motion),
        "both_belt_moves_ge_0.10_abs": int(both_active.sum()),
        "opposite_when_both_active": int(
            np.count_nonzero(both_active & (move[q] * move[c] < 0))
        ),
        "abs_matched_output_level_difference": quantiles(estimate),
        "scored_joint_levels": int((scored & np.isfinite(estimate)).sum()),
        "belt_diff_ge_0.25_and_output_diff_lt_0.10": int(
            np.count_nonzero(mismatch & (estimate < 0.1))
        ),
    }


def all_candidates(q, labels, values):
    """For each same query, compare with every eligible other-context level."""
    inner = []
    for i in np.flatnonzero(q):
        diff = abs(values[labels != labels[i]] - values[i])
        diff = diff[np.isfinite(diff)]
        if len(diff):
            inner.append(np.median(diff))
    return quantiles(np.asarray(inner))


def closest_trajectory(data, i, j):
    labels, groups, times, tilts, ref, estimate, _, _ = data
    relative = times[:, -HISTORY:] - times[:, -1:]
    if not np.allclose(relative[i], relative[j], rtol=0, atol=1e-8):
        raise ValueError("The chosen histories use different lags")
    lag_angles = np.rad2deg(
        np.arccos(
            np.clip(np.sum(tilts[i, -HISTORY:] * tilts[j, -HISTORY:], axis=1), -1, 1)
        )
    )
    pair = []
    for k in sorted((i, j)):
        pair.append(
            {
                "context": labels[k],
                "group": groups[k],
                "start_s": float(times[k, -HISTORY]),
                "end_s": float(times[k, -1]),
                "vernier": nullable(ref[k, -HISTORY:]),
                "matched": nullable(estimate[k, -HISTORY:]),
            }
        )
    return {
        "relative_s": relative[i].tolist(),
        "angle_deg": lag_angles.tolist(),
        "rms_deg": float(np.sqrt(np.mean(lag_angles**2))),
        "pair": pair,
    }


def nullable(values):
    return [float(v) if np.isfinite(v) else None for v in values]


def analyze(data):
    labels, groups, times, tilts, ref, estimate, counts, setup_angle = data
    level, move = level_change(ref)
    predicted, _ = level_change(estimate)
    report = {
        "contexts": counts,
        "setup_pairwise_angle_p90_deg": setup_angle,
        "matches": {},
    }
    for ticks in (HISTORY, 1, BLOCK):
        other, dist = nearest_histories(tilts, labels, ticks)
        limit = np.quantile(dist, 0.25)
        narrow = dist <= limit
        use = {"all": np.ones(len(other), bool), "closest_quarter": narrow}
        if ticks == HISTORY:
            use.update(
                {"within_half_degree": dist <= 0.5, "within_one_degree": dist <= 1}
            )
        rows = {
            name: summary(sel, other, dist, labels, groups, level, move, predicted)
            for name, sel in use.items()
        }
        rows["closest_quarter_threshold_deg"] = float(limit)
        rows["closest_quarter"]["typical_other_context_abs_belt_level_diff"] = (
            all_candidates(narrow, labels, level)
        )
        rows["closest_quarter"]["typical_other_context_abs_belt_move_diff"] = (
            all_candidates(narrow, labels, move)
        )
        if ticks == HISTORY:
            i = np.argmin(dist)
            report["closest_trajectory"] = closest_trajectory(data, i, other[i])
            examples = []
            seen = set()
            for i in np.argsort(dist, kind="stable"):
                j = other[i]
                pair = tuple(sorted((i, j)))
                if pair in seen:
                    continue
                seen.add(pair)
                if len(examples) == 3:
                    break
                example = {"rms_deg": float(dist[i]), "pair": []}
                for k in (i, j):
                    observed, change, output = nullable(
                        (level[k], move[k], predicted[k])
                    )
                    example["pair"].append(
                        {
                            "context": labels[k],
                            "end_s": float(times[k, -1]),
                            "vernier_level": observed,
                            "vernier_change": change,
                            "matched_level": output,
                        }
                    )
                examples.append(example)
            rows["three_closest_distinct_pairs"] = examples
        report["matches"][str(ticks)] = rows
    report["secondary_within_group"] = {}
    for group in np.unique(groups):
        keep = groups == group
        other, dist = nearest_histories(tilts[keep], labels[keep], HISTORY)
        limit = float(np.quantile(dist, 0.25))
        within = summary(
            dist <= limit,
            other,
            dist,
            labels[keep],
            groups[keep],
            level[keep],
            move[keep],
            predicted[keep],
        )
        report["secondary_within_group"][group] = {
            "closest_quarter_threshold_deg": limit,
            **within,
        }
    return report


def report(data, replay):
    folders = sorted(data.glob("*/metadata.json"))
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    if len(folders) != 2 or len(trials) != 24:
        raise ValueError("Expected two original pilots and 24 reserved trials")
    return {
        "method": METHOD,
        "pilots": {
            p: analyze(
                blocks(read_recording(f.parent), [t for t in trials if t.pilot == p])
            )
            for p, f in enumerate(folders, 1)
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
