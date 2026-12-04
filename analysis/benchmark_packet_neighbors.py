# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test whether native H10 packet detail distinguishes earlier matched tilt histories."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import unit
from benchmark_rest_breaks import rest_breaks
from benchmark_tilt_neighbors import (
    HISTORY,
    blocks,
    level_change,
    nearest_histories,
    quantiles,
)
from polar_repeat_setup import HZ
from reconstruct_pilot_feedback import (
    PACKET_SAMPLES,
    ROOT,
    parse_markers,
    previous_indices,
    read_recording,
)
from scipy.spatial.distance import pdist, squareform
from threadpoolctl import threadpool_limits

K = 5
METHOD = (
    "Retrospective information diagnostic within each of two wearers. Reuse disjoint four-second blocks from "
    "the 12 reserved trials, three uncued breaks and final rest, including the original within-trial "
    "availability restrictions. Every method sees the same blocks and the same original nearest-tilt quartile. "
    "The 10 Hz histories repeat the latest completed packet until another arrives; packet age is at most "
    "0.50 s throughout every block. The two-second tilt distance is the RMS angle in degrees between "
    "last-120-ms mean acceleration directions at corresponding ticks. The radius is that mean vector's "
    "length in mg. Detail comprises all 36 original 100 Hz XYZ samples per packet in their measured order, "
    "minus the packet's own mean vector; its distance is the RMS Euclidean difference in mg over "
    "corresponding tick, native sample and three-dimensional vector. Coarse detail averages each six "
    "successive centered vectors first. No time warping or alignment to the cue, heart or belt. Scale each "
    "component by the 90th percentile distance over distinct pairs of complete native packets inside the "
    "earlier centered 30 s Polar range setup; a combined distance sums squared scaled components. "
    "Select the five nearest two-second tilt histories from other original intervals, then re-rank them "
    "using the listed components. The diagnostic also scores unrestricted four-second tilt and unrestricted "
    "combined search. Equal distances choose the earliest block. The within-interval baseline restricts "
    "donors to the same context at least eight seconds away. Earlier and later donors are both permitted. "
    "No method uses the belt to select donors or to redefine the evaluated queries. Score Vernier level in "
    "original setup spans as the median of the final five ticks, and movement as its difference from the "
    "first five-tick median of the final two seconds. Report same-sign donor movement for every active query "
    "(absolute Vernier movement at least 0.10), plus opposite signs when both query and donor exceed that "
    "threshold. Scoring gaps never trigger a replacement donor. These repeated directed matches describe "
    "these recordings and representations, not an estimator or theoretical information bound."
)


def squared_rms(values):
    """Mean squared Euclidean difference of corresponding feature vectors."""
    flattened = values.reshape(len(values), -1)
    return squareform(pdist(flattened, "sqeuclidean")) / np.prod(values.shape[1:-1])


def squared_angle(direction):
    cosine = np.einsum("itd,jtd->ijt", direction, direction)
    return np.mean(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))) ** 2, axis=2)


def features(rows, rate):
    """Separate the radius of the 120 ms mean from zero-mean XYZ detail at 100 Hz."""
    if rows.shape[1:] != (PACKET_SAMPLES, 3) or rate != 100:
        raise ValueError(
            "This benchmark requires 36 native XYZ samples per packet at 100 Hz"
        )
    vector = rows[:, -round(0.12 * rate) :].mean(axis=1)
    detail = rows - rows.mean(axis=1, keepdims=True)
    return {
        "angle": unit(vector),
        "radius": np.linalg.norm(vector, axis=1, keepdims=True),
        "detail": detail,
        "coarse": detail.reshape(len(rows), 6, 6, 3).mean(axis=2),
    }


def distances(bank, index):
    result = {}
    for key, values in bank.items():
        history = values[index]
        result[key] = squared_angle(history) if key == "angle" else squared_rms(history)
    return result


def assemble(streams, trials):
    archive = blocks(streams, trials)
    labels, _, times, tilts, ref, _, counts, _ = archive
    t, _ = prepare_baselines(streams)
    _, cal_start, cal_end, _, _, _ = parse_markers(*streams["markers"][:2])
    start = {f"trial_{n}": s for n, _, _, s, _ in t.windows}
    start.update(
        {
            f"break_after_{n}": s
            for n, s, _, _ in rest_breaks(
                *streams["markers"][:2], t.windows, streams["stim"][0]
            )
        }
    )
    start["final"] = t.periods["post_baseline"][0]
    origins = np.array([start[label] for label in labels])[:, None]
    ix = np.rint(((origins + times) - t.clock[0]) * HZ).astype(int)
    np.testing.assert_allclose(t.clock[ix] - origins, times, rtol=0, atol=1e-8)
    stamps, acceleration, rate = streams["Accelerometer"]
    stamps = stamps.reshape(-1, PACKET_SAMPLES)
    latest = previous_indices(stamps[:, -1], t.clock[ix[:, -HISTORY:]])
    if (
        (latest < 0).any()
        or np.any(stamps[latest, 0] < origins)
        or np.any(stamps[latest, -1] > t.clock[ix[:, -HISTORY:]])
    ):
        raise ValueError(
            "Incomplete native packet histories in the original comparison windows"
        )
    bank = features(acceleration.reshape(-1, PACKET_SAMPLES, 3), rate)
    np.testing.assert_allclose(
        bank["angle"][latest], tilts[:, -HISTORY:], rtol=0, atol=1e-12
    )
    left = (cal_start + cal_end - 30) / 2
    setup = np.flatnonzero((stamps[:, 0] >= left) & (stamps[:, -1] < left + 30))
    if len(setup) < 2:
        raise ValueError(
            "At least two complete packets in the earlier 30 s Polar range setup are required"
        )
    setup_d = distances(bank, setup[:, None])
    upper = np.triu_indices(len(setup), 1)
    scales = {
        key: float(np.quantile(np.sqrt(d[upper]), 0.90)) for key, d in setup_d.items()
    }
    if any(not np.isfinite(v) or v <= 0 for v in scales.values()):
        raise ValueError("The setup distance scale is unresolved")
    d = distances(bank, latest)
    d["longer"] = squared_angle(tilts)
    # Exactly reproduce the existing sensor-only queries before any Vernier scoring.
    original, near = nearest_histories(tilts, labels, HISTORY)
    fixed = near <= np.quantile(near, 0.25)
    return (labels, times, ref, counts, len(setup), scales, d, original, fixed)


def choose(d, allowed, scales):
    """Use only the candidate mask, Polar distances and earlier Polar scales."""
    if not allowed.any(axis=1).all():
        raise ValueError("Each query needs an eligible comparison")
    tilt = np.where(allowed, d["angle"], np.inf)
    rank = np.argsort(tilt, axis=1, kind="stable")[:, :K]
    shortlist = np.zeros_like(allowed)
    np.put_along_axis(shortlist, rank, True, axis=1)
    shortlist &= allowed
    scaled = {key: d[key] / scales[key] ** 2 for key in scales}
    tilt_radius = scaled["angle"] + scaled["radius"]
    full = tilt_radius + scaled["detail"]

    def pick(values, mask=shortlist):
        return np.argmin(np.where(mask, values, np.inf), axis=1)

    return {
        "tilt": pick(d["angle"]),
        "four_second_tilt": pick(d["longer"], allowed),
        "radius_among_five": pick(scaled["radius"]),
        "tilt_radius_among_five": pick(tilt_radius),
        "tilt_radius_native_among_five": pick(full),
        "tilt_radius_coarse_among_five": pick(tilt_radius + scaled["coarse"]),
        "tilt_radius_native_unrestricted": pick(full, allowed),
    }


def error_comparison(actual, baseline):
    paired = np.isfinite(actual) & np.isfinite(baseline)
    return {
        "paired": int(paired.sum()),
        "lower": int(np.count_nonzero(paired & (actual < baseline))),
        "equal": int(np.count_nonzero(paired & (actual == baseline))),
        "higher": int(np.count_nonzero(paired & (actual > baseline))),
    }


def score(q, neighbor, ordinary, labels, d, level, move):
    i = np.flatnonzero(q)
    j = neighbor[i]
    delta = abs(level[i] - level[j])
    delta0 = abs(level[i] - level[ordinary[i]])
    finite_move = np.isfinite(move[i]) & np.isfinite(move[j])
    active = abs(move[i]) >= 0.1
    same = move[i] * move[j] > 0
    both = active & (abs(move[j]) >= 0.1)
    return {
        "queries": len(i),
        "level_pairs": int(np.isfinite(delta).sum()),
        "movement_pairs": int(finite_move.sum()),
        "unique_pairs": len({tuple(sorted((a, b))) for a, b in zip(i, j, strict=True)}),
        "distinct_neighbors": len(set(j)),
        "query_contexts": len(set(labels[i])),
        "neighbor_contexts": len(set(labels[j])),
        "same_neighbor_as_tilt": int((j == ordinary[i]).sum()),
        "belt_level_abs_diff": quantiles(delta),
        "level_diff_ge_0.25": int((delta >= 0.25).sum()),
        "belt_move_abs_diff": quantiles(abs(move[i] - move[j])),
        "query_move_ge_0.10_abs": int(active.sum()),
        "with_measured_donor_move": int((active & finite_move).sum()),
        "same_sign_for_active_query": int((active & same).sum()),
        "both_moves_ge_0.10_abs": int(both.sum()),
        "opposite_when_both_active": int((both & ~same).sum()),
        "level_error_vs_tilt": error_comparison(delta, delta0),
        "input_distances": {
            key: quantiles(np.sqrt(d[key][i, j]))
            for key in ("angle", "radius", "detail")
        },
    }


def analyze(data):
    labels, times, ref, counts, n_setup, scales, d, original, fixed = data
    level, move = level_change(ref)
    separate = labels[:, None] != labels[None, :]
    gap = abs(
        times[:, -1, None] - times[:, -1]
    )  # same-context seconds relative to the same marker
    result = {
        "contexts": counts,
        "setup_packets": n_setup,
        "setup_pairwise_p90_scales": scales,
    }
    for key, mask in (
        ("different_interval", separate),
        ("same_interval_at_least_8s", ~separate & (gap >= 8 - 1e-8)),
    ):
        neighbors = choose(d, mask, scales)
        if key == "different_interval":
            np.testing.assert_array_equal(neighbors["tilt"], original)
        result[key] = {}
        for batch, selected in (
            ("all", np.ones(len(labels), bool)),
            ("original_tilt_closest_quarter", fixed),
        ):
            results = {
                m: score(selected, n, neighbors["tilt"], labels, d, level, move)
                for m, n in neighbors.items()
            }
            native = neighbors["tilt_radius_native_among_five"][selected]
            radius = neighbors["tilt_radius_among_five"][selected]
            results["tilt_radius_native_among_five"]["level_error_vs_tilt_radius"] = (
                error_comparison(
                    abs(level[selected] - level[native]),
                    abs(level[selected] - level[radius]),
                )
            )
            result[key][batch] = results
    return result


def report(data, replay):
    files = sorted(data.glob("*/metadata.json"))
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    if len(files) != 2 or len(trials) != 24:
        raise ValueError(
            "Both original recordings and the 24 reserved trials are required"
        )
    return {
        "method": METHOD,
        "pilots": {
            p: analyze(
                assemble(read_recording(f.parent), [t for t in trials if t.pilot == p])
            )
            for p, f in enumerate(files, 1)
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
