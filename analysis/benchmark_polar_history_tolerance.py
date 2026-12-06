# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Bound the sensitivity needed to match Vernier using recent Polar history."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import marked_rest_anchors, recorded_rest_blocks
from benchmark_breath_error_components import readout
from benchmark_marked_rest_offset import anchor_level, interval
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_quiet_levels import PRIMARY, source_coverage
from polar_repeat_setup import HZ
from reconstruct_pilot_feedback import (
    PACKET_SAMPLES,
    ROOT,
    previous_indices,
    read_recording,
)
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import pdist, squareform
from score_wearer_control import REFERENCE_GAP_S
from threadpoolctl import threadpool_limits
from verify_rest_gain_live import incremental_parent

HISTORY_S = (0.5, 2, 4, 8)
EDGE = HZ // 2
MAX_AGE = 0.50
SENSITIVITIES = (0.01, 0.02, 0.04)


def pair_distance(samples):
    """RMS of Euclidean vector differences at matched lags, in mg."""
    count = np.prod(samples.shape[1:-1])
    return squareform(pdist(samples.reshape(len(samples), -1))) / np.sqrt(count)


def mismatch(reference, distance, sensitivity, anchor_distance=0):
    """Exact best worst error under the specified pairwise output differences."""
    budget = sensitivity * distance + anchor_distance
    error = abs(reference[:, None] - reference) - budget
    i, j = np.unravel_index(error.argmax(), error.shape)
    # Both envelopes are Lipschitz because the budget is a pseudometric.
    lower = np.max(reference - budget, axis=1)
    upper = np.min(reference + budget, axis=1)
    witness = (lower + upper) / 2
    floor = float(error[i, j] / 2)
    np.testing.assert_allclose(np.max(abs(witness - reference)), floor, atol=1e-12)
    if np.any(abs(witness[:, None] - witness) > budget + 1e-10):
        raise ValueError("Two envelopes failed to reproduce the constraint")
    return {"minimum_max_error": floor, "pair": (int(i), int(j)), "witness": witness}


def required_sensitivity(reference, distance, tolerance, anchor_distance=0):
    extra = abs(reference[:, None] - reference) - anchor_distance - 2 * tolerance
    exceeds = extra > 1e-12
    if np.any(exceeds & (distance == 0)):
        return None
    return float(np.max(extra[exceeds] / distance[exceeds], initial=0))


def disjoint_failures(reference, budget, tolerance):
    """Find disjoint incompatible pairs across the median reference level."""
    low = reference <= np.median(reference)
    gap = abs(reference[low, None] - reference[None, ~low])
    conflicts = csr_matrix(gap > budget[np.ix_(low, ~low)] + 2 * tolerance + 1e-12)
    return int(np.count_nonzero(maximum_bipartite_matching(conflicts) >= 0))


def describe(features, reference, anchors, contexts):
    distance = pair_distance(features)
    anchor_distance = abs(anchors[:, None] - anchors)
    results = {}
    for mode, a in (
        ("history", np.zeros_like(distance)),
        ("with marked rest", anchor_distance),
    ):
        scores = {}
        for sensitivity in SENSITIVITIES:
            fit = mismatch(reference, distance, sensitivity, a)
            i, j = fit["pair"]
            scores[f"{10 * sensitivity:g}"] = {
                "minimum_max_error": fit["minimum_max_error"],
                "minimum_number_outside_0.10": disjoint_failures(
                    reference, sensitivity * distance + a, PRIMARY
                ),
                "extreme_pair": {
                    "blocks": [contexts[i], contexts[j]],
                    "reference_gap": float(abs(reference[i] - reference[j])),
                    "xyz_rms_mg": float(distance[i, j]),
                    "anchor_gap": float(a[i, j]),
                },
            }
        needed = required_sensitivity(reference, distance, PRIMARY, a)
        results[mode] = {
            "required_sensitivity_per_10_mg_for_0.10": None
            if needed is None
            else 10 * needed,
            "scores_per_10_mg": scores,
        }
    return results


def observed_windows(streams, trials, settings):
    timeline, belt = prepare_baselines(streams)
    parent, tracker = incremental_parent(timeline)
    clock = timeline.clock
    gain_end = timeline.windows[settings["gain_setup_trial"] - 1][-1]
    anchors = marked_rest_anchors(streams, timeline, parent, gain_end)
    indexes = timeline.trial_indices(trials)
    contexts = []
    starts = {n: start for n, _, _, start, _ in timeline.windows}
    for trial in trials:
        if trial.number not in anchors:
            raise ValueError("Reserved trial is missing its Polar rest mark")
        take = indexes[trial.number][trial.score_span]
        contexts.append(
            (f"trial {trial.number}", starts[trial.number], take, anchors[trial.number])
        )
    for name, start, stop in recorded_rest_blocks(streams, timeline):
        if name != "9":
            take = np.arange(len(clock))[interval(clock, start + 10, stop)]
            anchor = anchor_level(parent, clock, start, start + 10, start + 10)
            contexts.append((f"rest {name}", start, take, anchor))

    stamps, acceleration, rate = streams["Accelerometer"]
    latest = previous_indices(timeline.packet, clock)
    packet_stamps = stamps.reshape(-1, PACKET_SAMPLES)
    np.testing.assert_array_equal(packet_stamps[:, -1], timeline.packet)
    if rate != 100:
        raise ValueError("Expected the two pilot 100 Hz native packet recordings")
    packet_xyz = acceleration.reshape(-1, PACKET_SAMPLES, 3)
    available = (latest >= 0) & (clock - timeline.packet[latest] <= MAX_AGE)
    vibration = readout(streams, timeline, parent, tracker, settings)[:, 1]
    output = []
    width = int(HISTORY_S[-1] * HZ)
    reference_stamps = streams["Respiration"][0]
    for name, start, take, anchor in contexts:
        count = len(take) // width
        ticks = take[: count * width].reshape(-1, width)
        native = latest[ticks]
        keep = (
            available[ticks].all(axis=1)
            & (packet_stamps[native[:, 0], 0] >= start)
            & (np.diff(ticks, axis=1) == 1).all(axis=1)
            & np.isfinite(belt[ticks]).all(axis=1)
            & np.isfinite(vibration[ticks]).all(axis=1)
            & source_coverage(
                reference_stamps,
                clock[ticks[:, 0]],
                clock[ticks[:, -1]],
                REFERENCE_GAP_S,
            )
        )
        for block, samples in zip(ticks[keep], native[keep], strict=True):
            calibrated_anchor = settings["gain"] * anchor
            feedback = vibration[block] + settings["first_rest"] - calibrated_anchor
            output.append(
                (
                    name,
                    float(clock[block[-1]] - start),
                    samples,
                    calibrated_anchor,
                    belt[block],
                    feedback,
                )
            )
    if not output:
        raise ValueError("Missing fully covered eight-second periods")
    names, ends, packets, marks, reference, feedback = zip(*output, strict=True)
    reference, feedback = map(np.asarray, (reference, feedback))
    packs = np.asarray(packets)
    assert np.all(timeline.packet[packs[:, :-1]] <= timeline.packet[packs[:, 1:]])
    raw_means = 1000 * timeline.xyz[packs]
    native = packet_xyz[packs].reshape(len(packs), width * PACKET_SAMPLES, 3)
    return names, ends, raw_means, native, np.asarray(marks), reference, feedback


def pilot_report(streams, trials, settings):
    names, ends, means, native, marks, reference, feedback = observed_windows(
        streams, trials, settings
    )
    contexts = [f"{name} at {end:.2f} s" for name, end in zip(names, ends, strict=True)]
    history = {f"{s:g} s means": means[:, -int(s * HZ) :] for s in HISTORY_S}
    history["8 s native"] = native
    results = {}
    for target, score_slice in (
        ("level", lambda v: v[:, -EDGE:].mean(axis=1)),
        (
            "two-second change",
            lambda v: (
                v[:, -EDGE:].mean(axis=1) - v[:, -2 * HZ : -2 * HZ + EDGE].mean(axis=1)
            ),
        ),
    ):
        levels = score_slice(reference)
        errors = abs(score_slice(feedback) - levels)
        results[target] = {
            "comparator": {
                "max_error": float(errors.max()),
                "outside_0.10": int((errors > PRIMARY).sum()),
            },
            "sensitivities": {
                k: describe(x, levels, marks, contexts) for k, x in history.items()
            },
        }
    primary_levels = reference[:, -EDGE:].mean(axis=1)
    checks = {
        "paced only": np.array([name.startswith("trial") for name in names]),
        "last two seconds within -0.5 to 1.5 spans": (
            (reference[:, -2 * HZ :] >= -0.5) & (reference[:, -2 * HZ :] <= 1.5)
        ).all(axis=1),
    }
    results["level_sensitivity_checks"] = {
        label: {
            "intervals": int(keep.sum()),
            "sensitivities": {
                k: describe(
                    x[keep],
                    primary_levels[keep],
                    marks[keep],
                    np.asarray(contexts)[keep],
                )
                for k, x in history.items()
            },
        }
        for label, keep in checks.items()
    }
    return {
        "covered_intervals": len(contexts),
        "paced": sum(name.startswith("trial") for name in names),
        "rest": sum(name.startswith("rest") for name in names),
        **results,
    }


def report(data, replay):
    calibration = json.loads((replay / "pilot-rest-gain.json").read_bytes())["pilots"]
    folders = sorted(data.glob("*/metadata.json"))
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    if len(folders) != 2 or len(trials) != 24:
        raise ValueError("Expected both pilot recordings and the 24 reserved trials")
    return {
        str(p): pilot_report(
            read_recording(folder.parent),
            [t for t in trials if t.pilot == p],
            calibration[str(p)],
        )
        for p, folder in enumerate(folders, 1)
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
