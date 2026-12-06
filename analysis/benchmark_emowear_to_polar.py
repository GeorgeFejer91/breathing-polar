# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Train a fixed, hold-preserving estimator on EmoWear and transfer it to H10."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots, replay_with_marked_rest, summarize
from benchmark_breath_error_components import readout
from benchmark_emowear_transfer import (
    GROUPS,
    MAX_TRAINING_ID,
    choose_population_axis,
    load_records,
    scale_levels,
    smooth_direction,
)
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_history_forecast import causal_history
from benchmark_polar_only import packet_grid
from benchmark_quiet_levels import PRIMARY
from benchmark_stillness_transfer import score_window
from benchmark_tilt_axis import calibration_axis
from benchmark_volitional_feedback import belt_extrema, belt_turn_indices
from polar_repeat_setup import HZ, MAX_AGE, unit
from polar_stage_centers import packet_static_level
from reconstruct_pilot_feedback import ROOT
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits

STATIC_COLUMNS = 4
HISTORIES = (2, 8)
REGIMES = (
    *product(("relative", "combined"), ("unit", "monotone")),
    ("depth", "guarded"),
)
LABELS = tuple(f"{loss} · {gain} gain" for loss, gain in REGIMES)
BASELINES = ("vibration-corrected tilt", "latest packet tilt")
CONTROLS = ("fixed half gain", "relative fit with restored gain")
H10_NAMES = (
    *BASELINES,
    *LABELS,
    *(f"packet tilt · {label}" for label in LABELS),
    *CONTROLS,
)


def design_history(signals, seconds):
    primary = signals[:, 0] - 0.5
    side = np.nan_to_num(signals[:, 1], nan=0.0)
    static = np.column_stack(
        (
            np.ones(len(primary)),
            np.minimum(primary, 0),
            np.maximum(primary, 0),
            np.tanh(side),
        )
    )
    history, allowance = causal_history(signals, seconds)
    motion = (allowance / 0.45)[:, None] * np.tanh(history[:, 3:])
    return np.column_stack((static, motion)), allowance


def emit(base, design, weights):
    fields, allowance = design
    static = fields[:, :STATIC_COLUMNS] @ weights[:STATIC_COLUMNS]
    moving = fields[:, STATIC_COLUMNS:] @ weights[STATIC_COLUMNS:]
    return base + static + np.clip(moving, -allowance, allowance)


def period_moments(design, error, objective, reference=None):
    """Condense each interval's absolute and relative losses for a pooled fit."""
    centered = design - np.mean(design, axis=0)
    relative = error - np.mean(error)
    lag = 2 * HZ
    movement = design[lag:] - design[:-lag]
    changes = error[lag:] - error[:-lag]
    groups = ((centered, relative, 0.5), (movement, changes, 0.5))
    if objective == "combined":
        groups = (
            (design, error, 0.40),
            (centered, relative, 0.30),
            (movement, changes, 0.30),
        )
    elif objective == "depth":
        peak, trough = belt_extrema(reference, 1.0)
        turns = [
            belt_turn_indices(reference, start, end, 0.10, sign)
            for start, end, sign in ((trough, peak, 1), (peak, trough, -1))
        ]
        first, last = map(np.concatenate, zip(*turns, strict=True))
        if len(first):
            span = abs(reference[last] - reference[first])
            swing = (design[last] - design[first]) / span[:, None]
            swing_error = (error[last] - error[first]) / span
            groups = (
                (design, error, 0.15),
                (centered, relative, 0.25),
                (swing, swing_error, 0.60),
            )
    gram = sum(fraction * (x.T @ x) / len(x) for x, _, fraction in groups)
    rhs = sum(fraction * (x.T @ y) / len(x) for x, y, fraction in groups)
    return gram, rhs


def fit_weights(people, seconds, objective, gain, penalty):
    by_person = [[], []]
    for base, reference, designs, blocks in people:
        x, _ = designs[seconds]
        moments = [
            period_moments(
                x[part], reference[part] - base[part], objective, reference[part]
            )
            for part in blocks
        ]
        for i, chunks in enumerate(zip(*moments, strict=True)):
            by_person[i].append(np.mean(chunks, axis=0))
    gram, rhs = [np.mean(rows, axis=0) for rows in by_person]
    active = np.ones(len(rhs), dtype=bool)
    if gain == "unit":
        active[1:3] = False
    gram = gram[np.ix_(active, active)]
    factor = np.linalg.cholesky(gram + penalty * np.eye(len(gram)))
    bounds = np.ones(len(rhs)) * 2
    lower, upper = -bounds.copy(), bounds.copy()
    lower[:STATIC_COLUMNS] = [-0.25, -0.5, -0.5, -0.35]
    upper[:STATIC_COLUMNS] = [0.25, 0.75, 0.75, 0.35]
    if gain == "guarded":
        lower[1:3], upper[1:3] = -0.20, 0.40
    solution = lsq_linear(
        factor.T,
        np.linalg.solve(factor, rhs[active]),
        bounds=(lower[active], upper[active]),
    )
    if not solution.success:
        raise ValueError(f"Transfer fit failed: {solution.message}")
    weights = np.zeros(len(rhs))
    weights[active] = solution.x
    return weights


def pose_signals(packet, axis, gravity, setup, base):
    side = unit(np.cross(gravity, axis))
    extra = packet @ np.column_stack((side, gravity))
    return np.column_stack((base, scale_levels(extra, extra[setup]) - 0.5))


def archive_signals(records, shared):
    for _, clock, setup, reference, fast, packet, periods in records:
        axis = calibration_axis(fast[setup], None)
        axis *= -1 if axis @ shared < 0 else 1
        gravity = unit(np.mean(fast[setup], axis=0))
        raw = packet @ axis
        base = scale_levels(raw, raw[setup])
        belt = scale_levels(reference, reference[setup])
        canonical = pose_signals(packet, axis, gravity, setup, base)
        blocks = []
        for start, end in (*periods[GROUPS[0]], *periods[GROUPS[1]]):
            i, j = np.searchsorted(clock, (start, end))
            part = slice(i, j)
            if (
                j - i >= 12 * HZ
                and np.isfinite(np.column_stack((canonical[part], belt[part]))).all()
            ):
                blocks.append(part)
        if blocks:
            yield base, belt, canonical, setup, blocks


def archive_design(records, shared):
    return [
        (base, truth, {n: design_history(signals, n) for n in HISTORIES}, blocks)
        for base, truth, signals, _, blocks in archive_signals(records, shared)
    ]


def selection_loss(people, seconds, weights):
    result = []
    for base, reference, designs, blocks in people:
        estimate = emit(base, designs[seconds], weights)
        losses = []
        for part in blocks:
            pred, truth = estimate[part], reference[part]
            error = pred - truth
            signed_r = (
                np.corrcoef(pred, truth)[0, 1] if np.ptp(pred) and np.ptp(truth) else 0
            )
            change_error = np.diff(error[::HZ])
            losses.append(
                np.std(error)
                + 0.15 * min(abs(np.mean(error)), 2.0)
                + 0.5 * np.sqrt(np.mean(change_error**2))
                + 0.20 * (1 - signed_r)
            )
        result.append(np.median(losses))
    return float(np.mean(result))


def learn(development):
    split = len(development) - 4
    if split < 4:
        raise ValueError("External training needs at least eight development wearers")
    sign = choose_population_axis(development[:split])
    train = archive_design(development[:split], sign)
    validate = archive_design(development[split:], sign)
    complete = archive_design(development, choose_population_axis(development))
    frozen, selection = [], {}
    for (objective, gain), label in zip(REGIMES, LABELS, strict=True):
        choices = []
        for seconds, penalty in product(HISTORIES, (0.01, 0.10)):
            weights = fit_weights(train, seconds, objective, gain, penalty)
            choices.append(
                (selection_loss(validate, seconds, weights), seconds, penalty)
            )
        loss, seconds, penalty = min(choices)
        weights = fit_weights(complete, seconds, objective, gain, penalty)
        frozen.append((seconds, weights))
        selection[label] = {
            "seconds": seconds,
            "penalty": penalty,
            "validation_loss": loss,
            "steady_gains": [float(1 + weights[1]), float(1 + weights[2])],
            "steady_offset": float(weights[0]),
            "sideways_weight": float(weights[3]),
        }
    return frozen, selection, complete


def archive_scores(people, models):
    by_person = []
    for base, truth, fields, periods in people:
        bank = np.column_stack(
            (
                base,
                *(emit(base, fields[n], w) for n, w in models),
                0.5 + 0.5 * (base - 0.5),
            )
        )
        periods_scores = []
        for part in periods:
            scores = score_window(truth[part], bank[part])
            for row, y in zip(scores, bank[part].T, strict=True):
                row["rmse"] = float(np.sqrt(np.mean((y - truth[part]) ** 2)))
            periods_scores.append(scores)
        by_person.append(periods_scores)
    keys = (
        "r",
        "phase_locking",
        "rise_gain",
        "fall_gain",
        "peak_mae",
        "trough_mae",
        "rmse",
    )
    result = {}
    for i, label in enumerate(("simulated H10 packets", *LABELS, CONTROLS[0])):
        out = {}
        for key in keys:
            per_wearer = []
            for person in by_person:
                series = np.array([period[i][key] for period in person], dtype=float)
                if np.isfinite(series).any():
                    per_wearer.append(np.nanmedian(series))
            out[key] = float(np.median(per_wearer)) if per_wearer else None
        result[label] = out
    return result


def h10_signals(streams, timeline, parent, tracker, settings):
    clock = timeline.clock
    normal = timeline.windows[settings["gain_setup_trial"] - 1][-2]
    setup = interval(clock, normal, normal + 20)
    xyz, fresh, _ = packet_grid(timeline.packet, timeline.xyz, clock, max_age=MAX_AGE)
    measured = smooth_direction(np.where(fresh[:, None], xyz, np.nan))
    gravity = unit(np.mean(measured[setup], axis=0))
    axis = unit(tracker.tangent @ tracker.direction)
    direct = np.where(
        fresh, settings["gain"] * packet_static_level(tracker, xyz), np.nan
    )
    vibration = readout(streams, timeline, parent, tracker, settings)[:, 1]
    raw = (vibration, np.where(np.isfinite(direct), direct, vibration))
    signals = [
        pose_signals(
            measured,
            axis,
            gravity,
            setup,
            replay_with_marked_rest(streams, timeline, parent, origin, settings),
        )
        for origin in raw
    ]
    return signals, setup, raw


def transfer_to_h10(data, replay, models):
    recorded_errors = []
    seconds, original_weights = models[LABELS.index("relative · monotone gain")]
    restored = original_weights.copy()
    restored[1:3] = 0.0

    def build(streams, timeline, parent, tracker, settings):
        signals, _, _ = h10_signals(streams, timeline, parent, tracker, settings)
        base = [row[:, 0] for row in signals]
        options = [*base]
        for i, (read, values) in enumerate(zip(base, signals, strict=True)):
            designs = {n: design_history(values, n) for n in HISTORIES}
            options.extend(emit(read, designs[n], weights) for n, weights in models)
            if i == 0:
                full_gain = emit(read, designs[seconds], restored)
        # Isolate a gain change from the other components learned on the archive.
        options.extend((0.5 + 0.5 * (base[0] - 0.5), full_gain))
        return np.column_stack(options)

    def observe(trial, _ticks, reference, wave):
        if trial.repeat >= 5:
            count = len(wave) // HZ * HZ
            differences = (wave[:count] - reference[:count, None]).reshape(
                -1, HZ, len(H10_NAMES)
            )
            recorded_errors.append(
                (trial.pilot, np.mean(differences.mean(axis=1) ** 2, axis=0))
            )

    pilots = read_pilots(
        data,
        replay,
        build,
        chronological=True,
        observe_trial=observe,
        fixed_columns=range(len(H10_NAMES)),
    )
    reserved, rests = summarize(pilots, False, names=H10_NAMES)
    motion = np.concatenate([r["motion"] for r in rests])
    height = np.concatenate([r["errors"] for r in rests])
    mse = np.mean(
        [
            np.mean([m for p, m in recorded_errors if p == pilot], axis=0)
            for pilot in (1, 2)
        ],
        axis=0,
    )
    for i, name in enumerate(H10_NAMES):
        reserved[name]["quiet_joint_pass"] = int(
            ((motion[:, i] <= PRIMARY) & (height[:, i] <= PRIMARY)).sum()
        )
        reserved[name]["pace"] = pace_in_pilot_rests(rests, i)
        reserved[name]["one_second_level_rmse"] = float(np.sqrt(mse[i]))
    return len(recorded_errors), reserved


def simulate(models):
    levels = np.array([-0.45, -0.39, 1.45, 1.39])
    base = np.repeat(levels, 4 * HZ)
    signal = np.column_stack(
        (base, np.full(len(base), 0.2), np.linspace(0.1, -0.1, len(base)))
    )
    summary = {}
    for label, (seconds, weights) in zip(LABELS, models, strict=True):
        flat = emit(base, design_history(signal, seconds), weights).reshape(
            len(levels), 4 * HZ
        )[:, 5:]
        summary[label] = {
            "max_drift_after_0.5_s": float(np.max(np.ptp(flat, axis=1))),
            "held_levels": flat[:, 0].tolist(),
            "adjustment_gains": [
                (flat[j, 0] - flat[i, 0]) / (levels[j] - levels[i])
                for i, j in ((0, 1), (2, 3))
            ],
        }
    return summary


def report(emowear, data, replay):
    records, _ = load_records(emowear)
    development = [record for record in records if record[0] <= MAX_TRAINING_ID]
    reserved = [record for record in records if record[0] > MAX_TRAINING_ID]
    models, selection, training = learn(development)
    external = archive_design(reserved, choose_population_axis(development))
    count, results = transfer_to_h10(data, replay, models)
    all_people = training + external
    larger = []
    for (objective, gain), label in zip(REGIMES, LABELS, strict=True):
        candidate = selection[label]
        seconds = candidate["seconds"]
        larger.append(
            (
                seconds,
                fit_weights(all_people, seconds, objective, gain, candidate["penalty"]),
            )
        )
    _, larger_results = transfer_to_h10(data, replay, larger)
    return {
        "development_wearers": len(development),
        "external_reserved_wearers": len(external),
        "external_periods": sum(len(row[-1]) for row in external),
        "selected": selection,
        "external_scores": archive_scores(external, models),
        "reserved_h10_trials": count,
        "h10_scores": results,
        "expanded_donors": {
            "wearers": len(all_people),
            "h10_scores": larger_results,
            "steady_gains": {
                label: [float(1 + w[1]), float(1 + w[2])]
                for label, (_, w) in zip(LABELS, larger, strict=True)
            },
        },
        "simulation": simulate(models),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "emowear", type=Path, help="EmoWear csv directory plus the released meta.csv"
    )
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(args.emowear, args.data, args.replay), indent=2, allow_nan=False
            )
        )
