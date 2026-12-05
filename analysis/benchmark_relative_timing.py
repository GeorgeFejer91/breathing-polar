# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare different relative delays with unchanged per-axis magnitude responses."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, choose, read_pilots, summarize
from benchmark_packet_coupling import levels, pace_in_pilot_rests
from benchmark_paired_deviations import evaluate
from benchmark_polar_only import spans
from benchmark_quiet_levels import PRIMARY
from polar_repeat_setup import DELAYS, HZ
from polar_stage_centers import components
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

PARENT = "vibration-corrected tilt"
PARALLEL_LAGS = (0, 1, 2, 4)
SIDEWAYS_LAGS = (0, 1, 2, 4, 8)
SETTINGS = tuple(product(PARALLEL_LAGS, SIDEWAYS_LAGS))
DELAY_NAMES = (
    PARENT,
    *(f"breathing {a / HZ:g} s · sideways {b / HZ:g} s" for a, b in SETTINGS[1:]),
)
REFLECTION_NAMES = (
    "sideways one root group reflected",
    "sideways all nonunit roots reflected",
)
NAMES = (*DELAY_NAMES, *REFLECTION_NAMES)


def timing_branches(points, history, direction, taps):
    """Split the existing filter along the measured height and its perpendicular."""
    length = np.linalg.norm(direction)
    basis = np.column_stack((direction, [-direction[1], direction[0]])) / length
    projected_taps = taps.reshape(-1, 2) @ basis
    deltas = history.reshape(-1, len(projected_taps), 2) @ basis
    waves = (deltas * projected_taps).sum(axis=1)
    waves[:, 0] += points @ direction
    direct = np.array([length, 0.0]) - projected_taps.sum(axis=0)
    return waves, np.vstack((direct, projected_taps))


def delayed_branch(values, lag):
    """Use past samples within the current contiguous block only."""
    result = np.full_like(values, np.nan)
    for section in spans(np.isfinite(values)):
        indexes = np.arange(section.start, section.stop)
        result[section] = values[np.maximum(section.start, indexes - lag)]
    return result


def filter_audit(impulse):
    times = np.r_[0, DELAYS] / HZ
    if not np.allclose(np.diff(times), times[1]):
        raise ValueError("The compact polynomials require equally spaced taps")
    frequencies = np.array([0.065, 0.1, 0.22])
    response = np.exp(-2j * np.pi * frequencies[:, None] * times) * impulse
    magnitude = response.sum(axis=1)
    delay = np.divide(
        response @ times,
        magnitude,
        out=np.full(len(frequencies), np.nan + 0j),
        where=abs(magnitude) > 1e-12,
    ).real
    roots = np.abs(np.roots(impulse))
    return {
        "dc_gain": float(impulse.sum()),
        "max_zero_radius": float(roots.max(initial=0.0)),
        "nonunit_max_zero_radius": float(roots[abs(roots - 1) > 1e-8].max(initial=0.0)),
        "group_delay_by_frequency_s": dict(
            zip(
                frequencies.astype(str),
                (float(value) if np.isfinite(value) else None for value in delay),
                strict=True,
            )
        ),
    }


def reflected_filters(impulse):
    """Reflect one root group or every non-unit root, keeping the near-DC sign."""
    roots = np.roots(impulse)
    radius = abs(roots)
    eligible = (radius > 1e-8) & (radius < 1 - 1e-8)
    if not eligible.any():
        return impulse, impulse
    leading = len(impulse) - len(roots) - 1
    index = np.arange(len(impulse))
    sign = impulse @ index

    def reflect(mask):
        changed = roots.copy()
        changed[mask] = 1 / changed[mask].conj()
        candidate = np.pad(np.poly(changed).real, (leading, 0))
        candidate *= impulse[leading] * np.prod(radius[mask])
        candidate[leading] -= candidate.sum()  # Remove roundoff at DC.
        return -candidate if (candidate @ index) * sign < 0 else candidate

    phase = np.exp(-2j * np.pi * 0.1 * index * DELAYS[0] / HZ)

    def delay(weights):
        response = phase * weights
        total = response.sum()
        return (response @ index / total).real if abs(total) > 1e-12 else np.inf

    groups = [
        eligible & (np.isclose(roots, root) | np.isclose(roots, root.conj()))
        for root in roots[eligible & (roots.imag >= 0)]
    ]
    return min(map(reflect, groups), key=delay), reflect(eligible)


def simulation():
    time = np.arange(330) / HZ
    truth = np.interp(
        time,
        [0, 4, 8, 12, 16, 20, 24, 28, 33],
        [-0.5, 1.4, 1.4, -0.5, -0.5, 0.7, 0.7, -0.1, -0.1],
    )
    nuisance = np.interp(
        time,
        [0, 5, 5.3, 10, 10.3, 14, 14.3, 22, 22.3, 33],
        [0, 0, 0.21, 0.21, 0, 0, -0.26, -0.26, 0, 0],
    )
    measured = truth + delayed_branch(nuisance, 4)
    holds = (
        (time >= 4) & (time < 8)
        | (time >= 12) & (time < 16)
        | (time >= 20) & (time < 24)
    )
    result = {}
    for lag in SIDEWAYS_LAGS:
        recovered = measured + delayed_branch(-nuisance, lag)
        result[str(lag / HZ)] = {
            "max_hold_error": float(np.max(abs(recovered[holds] - truth[holds]))),
            "r": float(np.corrcoef(recovered, truth)[0, 1]),
        }
    return result


def report(data, replay):
    audits, trials, estimates = [], [], {}

    def build(streams, timeline, parent, tracker, settings):
        _, baseline = levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        ).T
        points, history = components(
            tracker, timeline.packet, timeline.xyz, timeline.clock
        )
        branches, impulse = timing_branches(
            points, history, tracker.direction, tracker.pause_taps
        )
        reflected = reflected_filters(impulse[:, 1])
        kernels = dict(
            zip(
                ("breathing", "sideways", *REFLECTION_NAMES),
                (*impulse.T, *reflected),
                strict=True,
            )
        )
        audits.append({name: filter_audit(kernel) for name, kernel in kernels.items()})
        along, side = branches.T
        scale = settings["gain"] * tracker.pause_gain
        parallel_change = {
            lag: delayed_branch(along, lag) - along for lag in PARALLEL_LAGS
        }
        sideways_change = {
            lag: delayed_branch(side, lag) - side for lag in SIDEWAYS_LAGS
        }
        direction = tracker.direction / np.linalg.norm(tracker.direction)
        side_history = history.reshape(len(history), len(DELAYS), 2) @ [
            -direction[1],
            direction[0],
        ]
        replacements = [
            baseline + scale * (side_history @ (kernel[1:] - impulse[1:, 1]))
            for kernel in reflected
        ]
        return np.column_stack(
            (
                baseline,
                *(
                    baseline + scale * (parallel_change[a] + sideways_change[b])
                    for a, b in SETTINGS[1:]
                ),
                *replacements,
            )
        )

    def observe(trial, _indices, _reference, wave):
        if trial.repeat >= 5:
            full = np.full((len(trial.elapsed_ms), len(NAMES)), np.nan)
            full[trial.score_span] = wave
            trials.append(trial)
            estimates[trial.pilot, trial.number] = full

    pilots = read_pilots(data, replay, build, chronological=True, observe_trial=observe)
    development, _ = summarize(pilots, True, names=NAMES)
    reserved, rests = summarize(pilots, False, names=NAMES)
    comparison = {
        BASE if name == PARENT else name: row for name, row in development.items()
    }
    selected, eligible = choose(comparison, names=tuple(comparison)[: len(DELAY_NAMES)])
    repeats = evaluate(trials, estimates, NAMES)["balanced"]["methods"]
    width = np.concatenate([r["motion"] for r in rests])
    error = np.concatenate([r["errors"] for r in rests])
    for i, method in enumerate(NAMES):
        reserved[method]["quiet_joint_pass"] = int(
            ((width[:, i] <= PRIMARY) & (error[:, i] <= PRIMARY)).sum()
        )
        reserved[method]["pace"] = pace_in_pilot_rests(rests, i)
        reserved[method]["repeat_difference_r"] = repeats[method]["delta_r"]
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": len(trials),
        "selected": PARENT if selected == BASE else selected,
        "eligible": [PARENT if name == BASE else name for name in eligible],
        "filters": audits,
        "reserved": reserved,
        "simulation": simulation(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
