# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Learn bounded causal Polar corrections with two to eight seconds of history."""

import argparse
import json
from itertools import pairwise, product
from pathlib import Path
from typing import NamedTuple

import numpy as np
from benchmark_adaptive_feedback import read_pilots, summarize
from benchmark_breath_error_components import readout
from benchmark_marked_rest_offset import interval
from benchmark_packet_band import band_fit
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_only import packet_grid
from benchmark_quiet_discrimination import normalized_axes
from benchmark_quiet_levels import PRIMARY
from numpy.lib.stride_tricks import sliding_window_view
from polar_repeat_setup import HZ, MAX_AGE
from polar_stage_centers import packet_static_level
from reconstruct_pilot_feedback import ROOT
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

HORIZONS = (2, 4, 8)
BINS = (0, 2, 5, 10, 15, 20, 30, 40, 60, 80)
RECENT = 6
LEADS = (3, 6)
MAX_CORRECTION = 0.45
MOTION_LIMITS = ("spread", "net change")
SOURCES = ("Polar forecast", "Polar lead on vibration", "donor Vernier")
COMPARATOR = "vibration-corrected tilt"
DIRECT = "latest packet tilt"
NAMES = (
    COMPARATOR,
    DIRECT,
    *(f"{name} · {seconds} s" for name, seconds in product(SOURCES, HORIZONS)),
)


class Fit(NamedTuple):
    center: np.ndarray
    scale: np.ndarray
    basis: RBFSampler | None
    regression: Ridge


def causal_history(signals, seconds, motion_limit="spread"):
    """Use trailing means relative to the latest packet and keep a short motion limit."""
    ticks = seconds * HZ
    edges = [n for n in BINS if n <= ticks]
    windows = sliding_window_view(signals, ticks, axis=0).swapaxes(1, 2)
    use = np.isfinite(windows).all(axis=(1, 2))
    valid = windows[use]
    latest = valid[:, -1]
    averages = np.concatenate(
        [
            valid[:, ticks - end : ticks - start].mean(axis=1) - latest
            for start, end in pairwise(edges)
        ],
        axis=1,
    )
    design = np.zeros((len(signals), latest.shape[1] + averages.shape[1]))
    bound = np.zeros(len(signals))
    design[ticks - 1 :][use] = np.column_stack((latest, averages))
    recent = valid[:, -RECENT:, 0]
    movement = np.ptp(recent, axis=1)
    if motion_limit == "net change":
        earlier, later = np.split(recent, 2, axis=1)
        movement = abs((later - earlier).mean(axis=1))
    bound[ticks - 1 :][use] = np.minimum(MAX_CORRECTION, 0.75 * movement)
    return design, bound


def apply_correction(base, correction, bound):
    """Limit the adjustment. The absolute level retains its original range."""
    return base + np.clip(correction, -bound, bound)


def columns(raw, center, scale, basis):
    x = (raw - center) / scale
    if basis is not None:
        x = np.column_stack((x, 3 * basis.transform(x)))
    return np.column_stack((np.ones(len(raw)), x))


def block_means(rows):
    count = len(rows) // HZ
    return rows[: count * HZ].reshape(count, HZ, *rows.shape[1:]).mean(axis=1)


def fit(design, groups, recipe):
    nonlinear, penalty, means = recipe
    raw, bound = design
    inputs = np.concatenate([raw[ticks][bound[ticks] > 0] for ticks, _ in groups])
    if not len(inputs):
        raise ValueError("Training needs observed Polar movement")
    center, scale = np.mean(inputs, axis=0), np.maximum(0.06, np.std(inputs, axis=0))
    basis = (
        RBFSampler(gamma=1 / raw.shape[1], n_components=96, random_state=17).fit(inputs)
        if nonlinear
        else None
    )
    design_blocks, targets = [], []
    for ticks, target in groups:
        x = bound[ticks, None] * columns(raw[ticks], center, scale, basis)
        design_blocks.append(x)
        targets.append(target)
        if means:
            # One-second errors receive equal aggregate weight with pointwise errors.
            design_blocks.append(np.sqrt(HZ) * block_means(x))
            targets.append(np.sqrt(HZ) * block_means(target))
    train_x, train_y = np.concatenate(design_blocks), np.concatenate(targets)
    model = Ridge(alpha=penalty * len(train_x), fit_intercept=False).fit(
        train_x, train_y
    )
    return Fit(center, scale, basis, model)


def adjust(base, design, model):
    raw, bound = design
    correction = np.zeros_like(base)
    running = bound > 0
    if running.any():
        x = columns(raw[running], model.center, model.scale, model.basis)
        correction[running] = bound[running] * model.regression.predict(x)
    return apply_correction(base, correction, bound)


def validation_loss(design, groups, model):
    errors = []
    for ticks, target in groups:
        predicted = adjust(
            np.zeros(len(ticks)), (design[0][ticks], design[1][ticks]), model
        )
        diff = predicted - target
        squared_error = np.mean(diff**2) + np.mean(block_means(diff) ** 2)
        baseline = np.mean(target**2) + np.mean(block_means(target) ** 2)
        errors.append(squared_error / max(baseline, 1e-12))
    return float(np.mean(errors))


def select(designs, choices):
    winner = None
    for lead, train, validate in choices:
        for gate, nonlinear, penalty, means in product(
            designs, (False, True), (0.003, 0.03), (False, True)
        ):
            recipe = nonlinear, penalty, means
            model = fit(designs[gate], train, recipe)
            result = (
                validation_loss(designs[gate], validate, model),
                lead,
                recipe,
                gate,
                train + validate,
            )
            if winner is None or result[0] < winner[0]:
                winner = result
    loss, lead, recipe, gate, groups = winner
    return fit(designs[gate], groups, recipe), {
        "lead_ticks": lead,
        "recipe": recipe,
        "motion_limit": gate,
        "validation_loss": loss,
    }


def collect(data, replay):
    pilots = []

    def build(streams, timeline, parent, tracker, settings):
        base = readout(streams, timeline, parent, tracker, settings)[:, 1]
        xyz, fresh, _ = packet_grid(
            timeline.packet, timeline.xyz, timeline.clock, max_age=MAX_AGE
        )
        direct = np.where(
            fresh, settings["gain"] * packet_static_level(tracker, xyz), np.nan
        )
        normal = timeline.windows[settings["gain_setup_trial"] - 1][-2]
        setup = interval(timeline.clock, normal, normal + 20)
        rest = interval(timeline.clock, *timeline.periods["pre_baseline"])
        other = normalized_axes(timeline, tracker, settings)[:, 1:]
        other -= np.median(other[setup], axis=0)
        signals = np.column_stack((direct, other))
        pilots.append(
            {
                "base": base,
                "direct": direct,
                "setup": setup,
                "rest": rest,
                "trials": [],
                "designs": {
                    n: {
                        gate: causal_history(signals, n, gate) for gate in MOTION_LIMITS
                    }
                    for n in HORIZONS
                },
            }
        )
        # Preserve the baseline's coverage in the archive comparison.
        return np.column_stack((base, np.where(np.isfinite(direct), direct, base)))

    def observe(trial, ticks, reference, waves):
        if trial.repeat < 5:
            pilots[-1]["trials"].append((ticks, reference - waves[:, 0]))

    read_pilots(data, replay, build, chronological=True, observe_trial=observe)
    return pilots


def polar_forecast_targets(part, direct, seconds, lead):
    """Future Polar labels are confined to one completed setup interval."""
    picks = np.arange(part.start + seconds * HZ - 1, part.stop - lead)
    future = direct[picks + lead]
    current = direct[picks]
    if not np.isfinite(future).all() or not np.isfinite(current).all():
        raise ValueError("The completed Polar setup interval has missing levels")
    return [(picks, future - current)]


def simulate(seconds, model, gate, fraction):
    levels = np.array([0.25, -0.40, -0.34, 1.40, 1.34, 0.45])
    measured = np.repeat(levels, 4 * HZ)
    t = np.arange(len(measured)) / HZ
    values = np.column_stack((measured, 0.1 * np.sin(t * 3.3), 0.05 * np.cos(t * 5.2)))
    adjusted = adjust(measured, causal_history(values, seconds, gate), model)
    output = (measured + fraction * (adjusted - measured)).reshape(len(levels), 4 * HZ)
    settled = output[:, RECENT - 1 :]
    return {
        "maximum_settled_error": float(np.max(abs(settled - levels[:, None]))),
        "maximum_hold_drift": float(np.ptp(settled, axis=1).max()),
        "maximum_transition_adjustment": float(np.max(abs(output - levels[:, None]))),
        "settled_levels": settled[:, 0].tolist(),
    }


def build_estimates(pilots):
    results, parameters = [], []
    for receiver, donor in (pilots, pilots[::-1]):
        local = receiver["direct"]
        bank = [receiver["base"], np.where(np.isfinite(local), local, receiver["base"])]
        choices = {}
        by_source = {name: [] for name in SOURCES}
        trials = donor["trials"]
        split = len(trials) - 3
        for seconds in HORIZONS:
            recipient_designs = receiver["designs"][seconds]
            summaries = (
                (
                    lead,
                    polar_forecast_targets(receiver["rest"], local, seconds, lead),
                    polar_forecast_targets(receiver["setup"], local, seconds, lead),
                )
                for lead in LEADS
            )
            local_model, local_fit = select(recipient_designs, summaries)
            donor_model, donor_fit = select(
                donor["designs"][seconds], [(None, trials[:split], trials[split:])]
            )
            methods = (
                (local_model, local_fit, bank[1], 1.0),
                (local_model, local_fit, bank[0], 0.25),
                (donor_model, donor_fit, bank[0], 1.0),
            )
            for source, (model, selected, base, fraction) in zip(
                SOURCES, methods, strict=True
            ):
                gate = selected["motion_limit"]
                adjustment = adjust(np.zeros_like(base), recipient_designs[gate], model)
                adjustment[: receiver["setup"].stop] = 0
                by_source[source].append(base + fraction * adjustment)
                choices[f"{source} · {seconds} s"] = {
                    **selected,
                    "correction_fraction": fraction,
                    "simulation": simulate(seconds, model, gate, fraction),
                }
        bank.extend(level for name in SOURCES for level in by_source[name])
        results.append(np.column_stack(bank))
        parameters.append(choices)
    return iter(results), parameters


def report(data, replay):
    pilots = collect(data, replay)
    emissions, parameters = build_estimates(pilots)
    coverage, errors, ceilings = [], [], []

    def observe(trial, ticks, reference, waves):
        if trial.repeat >= 5:
            p = trial.pilot - 1
            pilot = pilots[p]
            coverage.append(
                [
                    np.count_nonzero(
                        pilots[trial.pilot - 1]["designs"][n][gate][1][ticks]
                    )
                    for n, gate in product(HORIZONS, MOTION_LIMITS)
                ]
            )
            errors.append(
                (
                    trial.pilot,
                    np.mean(block_means(waves - reference[:, None]) ** 2, axis=0),
                )
            )
            limits = []
            for name, (source, seconds) in zip(
                NAMES[2:], product(SOURCES, HORIZONS), strict=True
            ):
                settings = parameters[p][name]
                scope = pilot["designs"][seconds][settings["motion_limit"]][1][ticks]
                base_index = int(source == SOURCES[0])
                radius = scope * settings["correction_fraction"]
                limits.append(band_fit(waves[:, base_index], reference, radius)[0])
            ceilings.append((trial.pilot, limits))

    archive = read_pilots(
        data,
        replay,
        lambda *_: next(emissions),
        chronological=True,
        observe_trial=observe,
    )
    reserved, rests = summarize(archive, False, names=NAMES)
    motion = np.concatenate([r["motion"] for r in rests])
    height = np.concatenate([r["errors"] for r in rests])
    mse = np.mean(
        [np.mean([ms for p, ms in errors if p == pilot], axis=0) for pilot in (1, 2)],
        axis=0,
    )
    for i, method in enumerate(NAMES):
        reserved[method]["pace"] = pace_in_pilot_rests(rests, i)
        reserved[method]["quiet_joint_pass"] = int(
            ((motion[:, i] <= PRIMARY) & (height[:, i] <= PRIMARY)).sum()
        )
        reserved[method]["one_second_level_rmse"] = float(np.sqrt(mse[i]))
        if i >= 2:
            reserved[method]["mean_r_bound_with_hindsight"] = float(
                np.mean(
                    [
                        np.mean([values[i - 2] for p, values in ceilings if p == pilot])
                        for pilot in (1, 2)
                    ]
                )
            )
    return {
        "reserved_trials": len(errors),
        "earlier_donor_trials": [len(x["trials"]) for x in pilots],
        "ticks_allowing_nonzero_correction": dict(
            zip(
                (f"{n} s · {gate}" for n, gate in product(HORIZONS, MOTION_LIMITS)),
                np.sum(coverage, axis=0).tolist(),
                strict=True,
            )
        ),
        "reserved": reserved,
        "choices_by_receiver": parameters,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
