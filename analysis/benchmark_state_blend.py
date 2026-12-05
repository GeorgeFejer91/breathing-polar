# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Can Polar-only measurements select useful blends of two complementary readouts?"""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, read_pilots, summarize, uncued_pace
from benchmark_packet_band import band_fit
from benchmark_packet_kalman import STATE_NAMES, emitted_levels, packet_levels
from benchmark_polar_only import packet_grid, spans
from benchmark_quiet_packet_band import minimum_width_trace, quantile_width
from benchmark_rest_breaks import rest_breaks
from benchmark_volitional_feedback import belt_extrema
from reconstruct_pilot_feedback import ROOT
from scipy.optimize import brentq
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

STATE = "fixed q=3, lead 0.25 s"
STATE_COL = STATE_NAMES.index(STATE) + 1
NAMES = (
    BASE,
    "pace-tracking packet state",
    "equal mix",
    "linear donor gate",
    "tree donor gate",
)


def features(level, base, state, age, noise):
    """Use only the current and prior two seconds of uninterrupted Polar readout."""
    valid = np.isfinite(base)
    result = np.full((len(level), 11), np.nan)
    for section in spans(valid):
        x, a, b = level[section], base[section], state[section]
        i = np.arange(len(x))
        difference = b - a
        travel = np.r_[0.0, np.cumsum(np.abs(np.diff(x)))]
        past_1, past_2 = np.maximum(0, i - 10), np.maximum(0, i - 20)
        change = x - x[past_2]
        distance = travel - travel[past_2]
        result[section] = np.column_stack(
            (
                age[section],
                noise[section],
                x,
                difference,
                abs(difference),
                x - x[past_1],
                change,
                distance,
                change / np.maximum(0.01, distance),
                a - a[past_1],
                b - b[past_1],
            )
        )
    return result


def apply_gate(base, state, context, model):
    """Blend current estimates and reset the short weight average after any gap."""
    output = np.full(len(base), np.nan)
    for section in spans(np.isfinite(base)):
        w = np.clip(model.predict(context[section]), 0, 1)
        previous = np.maximum(0, np.arange(len(w)) - 1)
        older = np.maximum(0, np.arange(len(w)) - 2)
        output[section] = (
            base[section]
            + (state[section] - base[section]) * (w + w[previous] + w[older]) / 3
        )
    return output


def fit_gates(paced, rest):
    """Fit earlier donor labels, balancing their paced and uncued samples."""
    xs, ys, weights = [], [], []
    for context, vernier, estimates in (paced, rest):
        base, state = estimates.T
        d = state - base
        valid = (
            (abs(d) >= 0.02) & np.isfinite(vernier) & np.isfinite(context).all(axis=1)
        )
        xs.append(context[valid])
        ys.append(np.clip((vernier[valid] - base[valid]) / d[valid], 0, 1))
        impact = d[valid] ** 2
        impact = np.minimum(impact, np.quantile(impact, 0.95))
        weights.append(impact / impact.sum() * len(impact))
    count = sum(map(len, ys))
    w = np.concatenate([weight * (count / (2 * len(weight))) for weight in weights])
    x, y = np.vstack(xs), np.concatenate(ys)
    linear = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(
        x, y, ridge__sample_weight=w
    )
    tree = HistGradientBoostingRegressor(
        max_iter=80,
        max_leaf_nodes=7,
        min_samples_leaf=100,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=27,
    ).fit(x, y, sample_weight=w)
    return linear, tree


def bounds(waves):
    return np.min(waves, axis=-1), np.max(waves, axis=-1)


def steady_at_reference(lo, hi, reference, tolerance):
    """Check whether one trace can meet both steadiness and pointwise height tolerances."""
    low = np.maximum(lo, reference - tolerance)
    high = np.minimum(hi, reference + tolerance)
    return bool(
        np.all(low <= high)
        and quantile_width(minimum_width_trace(low, high)[0]) <= 0.10
    )


def oracle(reference, waves):
    lo, hi = bounds(waves)
    r, witness, _ = band_fit((lo + hi) / 2, reference, (hi - lo) / 2)
    if r is None or np.any((witness < lo - 1e-10) | (witness > hi + 1e-10)):
        raise ValueError("No verified positive correlation witness")
    np.testing.assert_allclose(np.corrcoef(witness, reference)[0, 1], r, atol=1e-10)
    error = abs(np.clip(reference, lo, hi) - reference)
    peaks, troughs = belt_extrema(
        reference, np.ptp(np.quantile(reference, (0.05, 0.95)))
    )
    return r, float(error[peaks].mean()), float(error[troughs].mean())


def expansion_for_target(cases, target=0.90):
    """Find the smallest uniform widening that permits the target mean correlation."""
    intervals = []
    for reference, waves in cases:
        lo, hi = bounds(waves)
        intervals.append(((lo + hi) / 2, reference, (hi - lo) / 2))

    def miss(widening):
        reached = [
            band_fit(center, reference, radius + widening)[0] or 0
            for center, reference, radius in intervals
        ]
        return float(np.mean(reached) - target)

    if miss(0) >= 0:
        return 0.0
    bracket = max(np.ptp(center) for center, _, _ in intervals) + 1e-6
    return float(brentq(miss, 0, bracket, xtol=1e-9))


def report(data, replay):
    roles = []
    training = [[], []]
    later_oracles = []

    def prepare(streams, timeline, parent, tracker, settings):
        t = timeline
        gain = settings["gain"]
        xyz, noise = packet_levels(streams, t, tracker, gain)
        state = emitted_levels(t.packet, xyz, noise, t.clock)
        base = gain * parent
        bank = np.column_stack(
            (base, np.where(np.isfinite(base[:, None]), state, np.nan))
        )
        return bank, xyz, noise

    def context(t, xyz, noise, bank):
        age = (
            t.clock
            - t.packet[
                np.maximum(0, np.searchsorted(t.packet, t.clock, side="right") - 1)
            ]
        )
        latest, _, _ = packet_grid(t.packet, np.column_stack((xyz, noise)), t.clock)
        return features(latest[:, 0], bank[:, 0], bank[:, STATE_COL], age, latest[:, 1])

    def collect(streams, t, parent, tracker, settings):
        bank, xyz, noise = prepare(streams, t, parent, tracker, settings)
        rest = rest_breaks(*streams["markers"][:2], t.windows, streams["stim"][0])
        start = next(a for n, a, _, _ in rest if n == 9)
        roles.append((t.clock, start, context(t, xyz, noise, bank)))
        return bank

    def observe(trial, take, vernier, bank):
        pair = bank[:, [0, STATE_COL]]
        if trial.repeat >= 5:
            later_oracles.append(
                (
                    trial.pilot,
                    oracle(vernier, pair),
                    oracle(vernier, bank),
                    vernier,
                    bank,
                )
            )
        else:
            training[trial.pilot - 1].append(
                (roles[trial.pilot - 1][2][take], vernier, pair)
            )

    pilots = read_pilots(
        data, replay, collect, chronological=True, observe_trial=observe
    )
    if len(later_oracles) != 24:
        raise ValueError("Expected 24 reserved comparisons")
    fits = []
    for (clock, start, c), paced, (_, rests) in zip(
        roles, training, pilots, strict=True
    ):
        rest = next(r for r in rests if r["name"] == "9")
        absolute = start + rest["time"]
        ticks = np.rint((absolute - clock[0]) * 10).astype(int)
        np.testing.assert_allclose(clock[ticks], absolute, atol=1e-6, rtol=0)
        fits.append(
            fit_gates(
                tuple(np.concatenate(field) for field in zip(*paced, strict=True)),
                (c[ticks], rest["belt"], rest["wave"][:, [0, STATE_COL]]),
            )
        )

    receiver = 0

    def transfer(streams, t, parent, tracker, settings):
        nonlocal receiver
        bank, xyz, noise = prepare(streams, t, parent, tracker, settings)
        c = context(t, xyz, noise, bank)
        base, state = bank[:, 0], bank[:, STATE_COL]
        candidates = [apply_gate(base, state, c, model) for model in fits[1 - receiver]]
        receiver += 1
        return np.column_stack((base, state, (base + state) / 2, *candidates))

    scores = read_pilots(data, replay, transfer, chronological=True)
    later, rests = summarize(scores, development=False, names=NAMES)
    for i, name in enumerate(NAMES):
        later[name]["uncued_pace"] = uncued_pace(rests, i)

    report_bounds = {}
    quiet_sections = [r for _, sections in pilots for r in sections if r["name"] != "9"]
    quiet_reference = np.concatenate([r["quiet_reference"] for r in quiet_sections])
    for j, (name, cols) in enumerate(
        (
            ("pace state and live readout", [0, STATE_COL]),
            ("all states and live readout", slice(None)),
        ),
        1,
    ):
        results = np.array([r[j] for r in later_oracles])
        held = np.concatenate([r["quiet_samples"][:, :, cols] for r in quiet_sections])
        lo, hi = bounds(held)
        widths = np.array(
            [
                quantile_width(minimum_width_trace(a, b)[0])
                for a, b in zip(lo, hi, strict=True)
            ]
        )
        report_bounds[name] = {
            "best_mean_r": float(results[:, 0].mean()),
            "trials_at_090": int((results[:, 0] >= 0.9).sum()),
            "best_mean_r_by_pilot": [
                float(np.mean([r[j][0] for r in later_oracles if r[0] == p]))
                for p in (1, 2)
            ],
            "minimum_mean_peak_mae": float(results[:, 1].mean()),
            "minimum_mean_trough_mae": float(results[:, 2].mean()),
            "quiet_windows": len(widths),
            "quiet_windows_possible": int((widths <= 0.10).sum()),
            "quiet_windows_possible_with_pointwise_height_match": {
                f"within_{tolerance:g}_spans": sum(
                    steady_at_reference(a, b, y, tolerance)
                    for a, b, y in zip(lo, hi, quiet_reference, strict=True)
                )
                for tolerance in (0.10, 0.25)
            },
            "median_minimum_quiet_width": float(np.median(widths)),
            "common_expansion_for_mean_r_090": expansion_for_target(
                [(r[3], r[4][:, cols]) for r in later_oracles]
            ),
        }
    return {"held_out": later, "pointwise_hindsight_limits": report_bounds}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
