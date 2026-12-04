# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Retrospective linear predictability of belt waveforms and same-cue repeat differences."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from benchmark_paired_deviations import correlation, matched_indices, slope
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import packet_grid, unit
from benchmark_volitional_feedback import OUTCOMES, ROOT, vernier_scores
from reconstruct_pilot_feedback import read_recording
from threadpoolctl import threadpool_limits

DELAYS = (0, 4, 8, 12, 16, 20)
RIDGE = 0.01
SURROGATES = 64


def lagged(x, fresh):
    """Keep actual acquisition history across trial edges and clear it at any outage."""
    i = np.arange(len(x))
    enough = i - np.maximum.accumulate(np.where(fresh, -1, i)) > max(DELAYS)
    history = np.column_stack([x[np.maximum(0, i - lag)] for lag in DELAYS])
    return np.where(enough[:, None], history, np.nan)


def bases(packet, xyz, setup_xyz, clock):
    raw, fresh, _ = packet_grid(packet, xyz, clock)
    orient = unit(raw)
    gravity = unit(unit(setup_xyz).mean(axis=0))
    seed = np.eye(3)[np.argmin(np.abs(gravity))]
    axis = unit(np.cross(gravity, seed))
    tangent = orient @ np.column_stack((axis, np.cross(gravity, axis)))
    magnitude = np.linalg.norm(raw, axis=1, keepdims=True)
    joined = np.column_stack((tangent, magnitude))
    result = {
        "raw XYZ": raw,
        "unit XYZ": orient,
        "tangent": tangent,
        "magnitude": magnitude,
        "tangent + magnitude": joined,
        "raw XYZ history": lagged(raw, fresh),
        "tangent + magnitude history": lagged(joined, fresh),
    }
    return {
        name: np.where(fresh[:, None], rows, np.nan) for name, rows in result.items()
    }


def phase_controls(y, seed):
    """Stationary, randomized Fourier phases retaining the real series' amplitude spectrum."""
    spectrum = np.fft.rfft(y - y.mean())
    angles = np.random.default_rng(seed).uniform(
        0, 2 * np.pi, (len(spectrum), SURROGATES)
    )
    angles[0] = 0
    if len(y) % 2 == 0:
        angles[-1] = 0
    return np.fft.irfft(spectrum[:, None] * np.exp(1j * angles), n=len(y), axis=0)


def linear_ceiling(x, y, seed):
    """Maximum same-window Pearson r of an affine combination of these exact columns."""
    centered = x - x[0]
    centered -= centered.mean(axis=0)
    u, singular, _ = np.linalg.svd(centered, full_matrices=False)
    rank = int(
        np.sum(singular > max(centered.shape) * np.finfo(float).eps * singular[0])
    )
    q = u[:, :rank]
    target = y - y.mean()
    norm = np.linalg.norm(target)
    if norm <= 1e-12:
        raise ValueError("A constant scoring reference has no correlation")
    surrogates = phase_controls(y, seed)
    null = np.linalg.norm(q.T @ surrogates, axis=0) / np.linalg.norm(surrogates, axis=0)
    return {
        "r": float(np.linalg.norm(q.T @ target) / norm),
        "phase_randomized_median_r": float(np.median(null)),
        "phase_randomized_p95_r": float(np.quantile(null, 0.95)),
        "design_rank": rank,
        "ticks": len(x),
    }


def ridge(groups, *, within=False, difference=False):
    """Weight each condition, each window within condition, and its own ticks equally."""
    xrows, yrows, weights = [], [], []
    for blocks in groups.values():
        for x, y in blocks:
            xrows.append(x - x.mean(axis=0) if within else x)
            yrows.append(y - y.mean() if within else y)
            weights.append(np.full(len(y), 1 / (len(groups) * len(blocks) * len(y))))
    x, y, w = np.vstack(xrows), np.concatenate(yrows), np.concatenate(weights)
    if not difference and not within:
        x, y = x - w @ x, y - w @ y
    scale = np.sqrt(np.maximum(1e-20, w @ (x * x)))
    z = x / scale
    return (
        np.linalg.solve(
            z.T @ (w[:, None] * z) + RIDGE * np.eye(z.shape[1]), z.T @ (w * y)
        )
        / scale
    )


def intercept(groups, coef):
    return float(
        np.mean(
            [
                np.mean([np.mean(y - x @ coef) for x, y in blocks])
                for blocks in groups.values()
            ]
        )
    )


def fit_models(whole, paired):
    result = {}
    for name, groups, within, diff in (
        ("whole", whole, False, False),
        ("within-trial shape", whole, True, False),
        ("repeat differences", paired, False, True),
    ):
        coef = ridge(groups, within=within, difference=diff)
        result[name] = (coef, intercept(whole, coef))
    return result


def measures(y, predicted):
    return {
        "r": correlation(y, predicted),
        "gain": slope(y, predicted),
        "level_rmse": float(np.sqrt(np.mean((predicted - y) ** 2))),
    }


def projection_scores(model, x, y, *, difference=False):
    coef, offset = model
    return measures(y, x @ coef + (0 if difference else offset))


def waveform_scores(x, y, models):
    predictions = np.column_stack(
        [x @ coef + offset for coef, offset in models.values()]
    )
    scored = vernier_scores(y, predictions)
    return {
        name: {
            **measures(y, predictions[:, i]),
            **{
                metric: float(scored[i, OUTCOMES.index(metric)])
                for metric in (
                    "plv",
                    "depth_ratio_at_vernier_turns",
                    "return_ratio_at_vernier_turns",
                )
            },
        }
        for i, name in enumerate(models)
    }


def paired_windows(trials):
    for a, b in combinations(sorted(trials, key=lambda t: t.repeat), 2):
        if a.condition == b.condition:
            i, j = matched_indices(a, b)
            yield a, b, i, j


def groups(trials, arrays):
    whole, paired = {}, {}
    for t in trials:
        x, y = arrays[t.number]
        whole.setdefault(t.condition, []).append((x[t.score_span], y[t.score_span]))
    for a, b, i, j in paired_windows(trials):
        xa, ya = arrays[a.number]
        xb, yb = arrays[b.number]
        paired.setdefault(a.condition, []).append((xb[j] - xa[i], yb[j] - ya[i]))
    return whole, paired


def mean_scores(rows):
    return {
        k: float(np.mean([r[k] for r in rows]))
        if all(r[k] is not None for r in rows)
        else None
        for k in rows[0]
    }


def training_split(trials):
    by_repeat = [t for t in trials if t.repeat <= 4]
    reserved = [t for t in trials if t.repeat >= 5]
    # Early repetitions of other conditions can occur after reserved trials.
    # Keep a separate chronological fit that never sees those late labels.
    chronological = [t for t in by_repeat if t.number < min(t.number for t in reserved)]
    return by_repeat, chronological, reserved


def score_trials(trials, arrays):
    prior, early, reserved = training_split(trials)
    nominal = fit_models(*groups(prior, arrays))
    whole, paired = groups(early, arrays)
    later, deltas = groups(reserved, arrays)
    if any(len(v) != 2 for v in later.values()) or any(
        len(v) != 1 for v in deltas.values()
    ):
        raise ValueError(
            "Expected two reserved repeats and one difference per condition"
        )
    frozen = fit_models(whole, paired)
    records = {}
    for cid, condition in enumerate(sorted(later)):
        conditions = [c for c in whole if c != condition]
        withheld = fit_models(
            {c: whole[c] for c in conditions}, {c: paired[c] for c in conditions}
        )
        models = {
            horizon + " / " + label: model
            for horizon, system in (
                ("reps 1–4", nominal),
                ("chronological", frozen),
                ("chronological other conditions", withheld),
            )
            for label, model in system.items()
        }
        ctx = {}
        for kind, blocks in (
            ("waveform", later[condition]),
            ("difference", deltas[condition]),
        ):
            if kind == "waveform":
                rows = [waveform_scores(x, y, models) for x, y in blocks]
                ctx[kind] = {
                    name: mean_scores([row[name] for row in rows]) for name in models
                }
            else:
                x, y = blocks[0]
                ctx[kind] = {
                    name: projection_scores(fit, x, y, difference=True)
                    for name, fit in models.items()
                }
            ctx[kind]["same-window linear ceiling"] = mean_scores(
                [
                    linear_ceiling(x, y, 100 * cid + idx)
                    for idx, (x, y) in enumerate(blocks)
                ]
            )
        records[condition] = ctx
    summary = {
        kind: {
            name: mean_scores([v[kind][name] for v in records.values()])
            for name in next(iter(records.values()))[kind]
        }
        for kind in ("waveform", "difference")
    }
    return {"conditions": records, "equal_condition_mean": summary}


def baseline_transfer(x, belt, pre, post):
    xp, yp = x[pre], belt[pre]
    xt, yt = x[post], belt[post]
    groups = {"pre": [(xp, yp)]}
    coef = ridge(groups)
    return {
        **waveform_scores(
            xt, yt, {"earlier baseline": (coef, intercept(groups, coef))}
        ),
        "same-window linear ceiling": linear_ceiling(xt, yt, 17),
        "pre_ticks": int(sum(pre)),
        "post_ticks": int(sum(post)),
    }


def pilot_report(streams, trials):
    timeline, belt = prepare_baselines(streams)
    clock = timeline.clock
    bank = bases(timeline.packet, timeline.xyz, timeline.range_setup, clock)
    indices = timeline.trial_indices(trials)
    baseline = [(clock >= a) & (clock < b) for a, b in timeline.periods.values()]
    result = {}
    for name, x in bank.items():
        arrays = {t.number: (x[indices[t.number]], t.references[:, 1]) for t in trials}
        if any(
            not np.isfinite(
                np.c_[
                    arrays[t.number][0][t.score_span], arrays[t.number][1][t.score_span]
                ]
            ).all()
            for t in trials
        ):
            raise ValueError("Expected full common coverage across all candidate bases")
        if any(not np.isfinite(np.c_[x[mask], belt[mask]]).all() for mask in baseline):
            raise ValueError("Expected continuous baseline coverage")
        result[name] = {
            **score_trials(trials, arrays),
            "rest": baseline_transfer(x, belt, *baseline),
        }
    prior, early, later = training_split(trials)

    def counts(selected):
        return {
            "trials": len(selected),
            "pairs": sum(1 for _ in paired_windows(selected)),
            "last_trial": max(t.number for t in selected),
        }

    return {
        "per_condition_training": counts(prior),
        "chronological_training": counts(early),
        "first_reserved_trial": min(t.number for t in later),
        "reserved_trials": len(later),
        "reserved_pairs": sum(1 for _ in paired_windows(later)),
        "reserved_matched_ticks": sum(len(i) for _, _, i, _ in paired_windows(later)),
        "bases": result,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    trials = load_trials(args.replay)
    folders = sorted(args.data.glob("*/metadata.json"))
    if len(folders) != 2:
        raise ValueError("Expected the two pilot exports")
    with threadpool_limits(1):
        report = {
            p: pilot_report(
                read_recording(f.parent), [t for t in trials if t.pilot == p]
            )
            for p, f in enumerate(folders, 1)
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
