# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Train finite motion corrections on differences between a donor's paced repeats."""

import argparse
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import balanced, load_trials
from benchmark_polar_only import packet_grid, spans, unit
from benchmark_volitional_feedback import OUTCOMES, ROOT, pilot_inputs, vernier_scores
from benchmark_volitional_gravity import calibrate, corrected_inputs
from benchmark_volitional_posture import (
    SCALE_PADDING,
    lag_deltas,
    posture_weight,
    setup_tangent,
)
from threadpoolctl import threadpool_limits

GAINS = (1.0, 1.4)
PENALTIES = (0.01, 0.1, 1.0, 10.0)
DELAYS = (3, 8, 15)  # 10 Hz inference ticks
MOTION_LIMIT = 0.25
METHODS = (
    "Direct gain 1",
    "Direct gain 1.4",
    "Paired timing at gain 1",
    "Paired timing at gain 1.4",
    "Paired timing and selected gain",
    "Absolute labels, matched settings",
    "Shuffled pair labels, matched settings",
)


def trailing_orientation(rows):
    indices = np.maximum(0, np.arange(len(rows))[:, None] - np.arange(3))
    return unit(rows[indices].mean(axis=1))


def features(inputs):
    packet, xyz, setup, windows, clock, _, (_, raw, _) = inputs
    start = windows[0][-2]
    radius, _, nuisance = calibrate(packet, xyz, raw, start)
    xyz, setup = corrected_inputs(xyz, setup, nuisance["between packets"], radius, 1.0)
    grid, fresh, _ = packet_grid(packet, xyz, clock)
    segments = tuple(spans(fresh))
    orient = np.full_like(grid, np.nan)
    for part in segments:
        orient[part] = trailing_orientation(grid[part])
    setup_xyz = trailing_orientation(setup[30])
    gravity = unit(setup_xyz.mean(axis=0))
    cued = (clock >= start) & (clock < start + 20) & fresh
    phase = np.sin(2 * np.pi * 0.1 * (clock[cued] - start))
    tangent = setup_tangent(setup_xyz, orient[cued], phase)

    def angles(vectors):
        return np.arctan2(vectors @ tangent, (vectors @ gravity)[:, None])

    anchors = angles(setup_xyz)
    span = max(0.002, SCALE_PADDING * np.ptp(np.quantile(anchors[:, 0], [0.05, 0.95])))
    center = np.median(anchors, axis=0)
    pose = posture_weight(np.median(anchors.reshape(-1, 50, 2), axis=1), 0.03)
    points = (angles(orient) - center) / span
    # Angle and scale are frozen, with positive unit response along the setup axis.
    base = points @ pose
    design = np.full((len(base), 2 * len(DELAYS)), np.nan)
    for part in segments:
        design[part] = lag_deltas(points[part], DELAYS)
    usable = fresh & (clock >= start + 20)
    return np.where(usable, base, np.nan), np.where(usable[:, None], design, np.nan)


def participant_data(inputs, scored):
    base, motion = features(inputs)
    starts = {n: begin for n, _, _, begin, _ in inputs[3]}
    clock = inputs[4]
    data = {}
    for trial, _ in scored:
        begin = starts[trial.number]
        ix = np.rint((begin + trial.elapsed_ms / 1000 - clock[0]) * 10).astype(int)
        if not np.allclose(
            clock[ix] - begin, trial.elapsed_ms / 1000, atol=0.00051, rtol=0
        ):
            raise ValueError(
                "A trial no longer matches the original Polar inference ticks"
            )
        data[trial.number] = base[ix], motion[ix], trial.references[:, 1]
    return data


def condition_pairs(trials, include):
    from benchmark_paired_deviations import matched_indices

    groups = {}
    for left, right in combinations(sorted(trials, key=lambda t: t.repeat), 2):
        if left.condition == right.condition and include(left.repeat, right.repeat):
            i, j = matched_indices(left, right)
            groups.setdefault(left.condition, []).append(
                (left.number, right.number, i, j)
            )
    return groups


def fit_motion(groups, data, gain, penalty, labels):
    """Equal condition, pair and within-pair sample weights, with no intercept."""
    width = next(iter(data.values()))[1].shape[1]
    covariance = np.zeros((width, width))
    cross = np.zeros(width)
    for pairs in groups.values():
        for a, b, i, j in pairs:
            xa, ma, ya = (v[i] for v in data[a])
            xb, mb, yb = (v[j] for v in data[b])
            if labels == "absolute":
                design = np.vstack((ma, mb))
                residual = np.r_[ya - 0.5 - gain * xa, yb - 0.5 - gain * xb]
            else:
                design = mb - ma
                if labels == "paired":
                    target = yb - ya
                elif labels == "shuffled":
                    # The expected squared loss over both possible assignments of
                    # entire belt traces to this pair has target difference zero.
                    target = 0
                else:
                    raise ValueError("Unknown training labels")
                residual = target - gain * (xb - xa)
            count = len(pairs) * len(design)
            covariance += design.T @ design / count
            cross += design.T @ residual / count
    ridge = max(1e-10, penalty * np.trace(covariance) / width)
    return np.linalg.solve(covariance + ridge * np.eye(width), cross)


def estimate(base, motion, gain, fit):
    return 0.5 + gain * base + np.clip(motion @ fit, -MOTION_LIMIT, MOTION_LIMIT)


def tuning_loss(trials, groups, data, gain, fit):
    waves = {
        n: estimate(base, motion, gain, fit) for n, (base, motion, _) in data.items()
    }
    absolute, deviation = [], []
    for trial in trials:
        if trial.repeat == 4:
            use = trial.score_span
            belt = trial.references[use, 1]
            error = waves[trial.number][use] - belt
            absolute.append(np.mean(error**2) / max(np.var(belt), 1e-8))
    for pairs in groups.values():
        losses = []
        for a, b, i, j in pairs:
            belt = data[b][2][j] - data[a][2][i]
            error = (waves[b][j] - waves[a][i]) - belt
            losses.append(np.mean(error**2) / max(np.mean(belt**2), 1e-8))
        deviation.append(np.mean(losses))
    return float((np.mean(absolute) + np.mean(deviation)) / 2)


def select(donor_trials, donor_data):
    train = condition_pairs(donor_trials, lambda a, b: b <= 3)
    tune = condition_pairs(donor_trials, lambda a, b: a <= 3 and b == 4)
    losses = {}
    for gain, penalty in product(GAINS, PENALTIES):
        fit = fit_motion(train, donor_data, gain, penalty, "paired")
        losses[gain, penalty] = tuning_loss(donor_trials, tune, donor_data, gain, fit)
    choices = [
        min(((g, p) for g, p in losses if g == gain), key=losses.get) for gain in GAINS
    ]
    winner = min(choices, key=losses.get)
    return choices, winner, losses[winner]


def report(data_path, replay):
    from benchmark_paired_deviations import evaluate

    trials = load_trials(replay)
    people = {
        scored[0][0].pilot: ([t for t, _ in scored], participant_data(inputs, scored))
        for inputs, scored in pilot_inputs(data_path, trials, with_raw=True)
    }
    estimates, selections = {}, {}
    for receiver in (1, 2):
        donor_trials, donor = people[3 - receiver]
        # Donor test repetitions are withheld even from helper functions.
        donor_trials = [t for t in donor_trials if t.repeat <= 4]
        donor = {t.number: donor[t.number] for t in donor_trials}
        choices, winner, loss = select(donor_trials, donor)
        groups = condition_pairs(donor_trials, lambda a, b: b <= 4)
        zeros = np.zeros(next(iter(donor.values()))[1].shape[1])
        models = [(g, zeros) for g in GAINS]
        for (gain, penalty), labels in zip(
            [*choices, winner, winner, winner],
            ["paired", "paired", "paired", "absolute", "shuffled"],
            strict=True,
        ):
            models.append((gain, fit_motion(groups, donor, gain, penalty, labels)))
        selections[receiver] = {
            "donor": 3 - receiver,
            "matched_gain_penalties": choices,
            "donor_selected_gain_penalty": winner,
            "donor_repeat4_loss": loss,
        }
        receiver_trials, receiver_data = people[receiver]
        for trial in receiver_trials:
            if trial.repeat >= 5:
                base, motion, _ = receiver_data[trial.number]
                estimates[receiver, trial.number] = np.column_stack(
                    [estimate(base, motion, gain, fit) for gain, fit in models]
                )
    held = [t for t in trials if t.repeat >= 5]
    absolute = np.asarray(
        [
            vernier_scores(
                t.references[t.score_span, 1],
                estimates[t.pilot, t.number][t.score_span],
            )
            for t in held
        ]
    )
    whole = {}
    for label, ix in (
        ("balanced", range(len(held))),
        *(
            (f"pilot {p}", [i for i, t in enumerate(held) if t.pilot == p])
            for p in (1, 2)
        ),
    ):
        scores = balanced(absolute, held, ix)
        whole[label] = {
            m: dict(zip(OUTCOMES, row.tolist(), strict=True))
            for m, row in zip(METHODS, scores, strict=True)
        }
    return {
        "selection": selections,
        "whole_waveform": whole,
        "paired": evaluate(held, estimates, METHODS, repeats=(5, 6)),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
