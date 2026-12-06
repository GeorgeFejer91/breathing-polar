# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test frozen, Polar-only source separation of breathing and incidental motion."""

import argparse
import json
import warnings
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    choose,
    read_pilots,
    replay_with_marked_rest,
    summarize,
)
from benchmark_blind_axes import joint_rotation
from benchmark_breath_error_components import readout
from benchmark_joint_correction import turn_limits
from benchmark_marked_rest_offset import interval
from benchmark_packet_coupling import pace_in_pilot_rests
from benchmark_polar_error_timescales import block_selection
from benchmark_polar_height_correction import path_residual, trailing_features
from benchmark_quiet_discrimination import normalized_axes
from benchmark_quiet_levels import PRIMARY
from benchmark_volitional_feedback import belt_extrema
from polar_repeat_setup import HZ
from polar_stage_centers import components
from reconstruct_pilot_feedback import ROOT
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

METHODS = ("FastICA", "Changing variance")
RECIPES = tuple(product(METHODS, (2, 3)))
NAMES = (
    BASE,
    *(
        f"{method} · {axes} channels · {window}"
        for method, axes in RECIPES
        for window in ("current", "trailing 1 s")
    ),
)
FIRST_RECENTERED = len(NAMES)
NAMES += tuple(f"{name} · corrected rest mark" for name in NAMES[1:])


def covariance_axes(groups):
    """Find axes whose same-time covariance is small across multiple setup blocks."""
    covariance = np.array([g.T @ g / len(g) for g in groups])
    values, vectors = np.linalg.eigh(covariance.mean(axis=0))
    retained = values > max(1e-12, values[-1] * 1e-8)
    if not retained.any():
        return np.empty((len(values), 0))
    whiten = vectors[:, retained] / np.sqrt(values[retained])
    return whiten @ joint_rotation(whiten.T @ covariance @ whiten)


def candidate_axes(groups, method):
    centered = [g - g.mean(axis=0) for g in groups]
    if method == "Changing variance":
        return covariance_axes(centered)
    rows = np.concatenate(centered)
    singular = np.linalg.svd(rows, compute_uv=False)
    rank = np.count_nonzero(singular > max(1e-10, singular[0] * 1e-4))
    if not rank:
        return np.empty((rows.shape[1], 0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = FastICA(n_components=rank, random_state=7, max_iter=1000).fit(rows)
    return model.components_.T


def guarded_axis(axis, path):
    """Keep unit response on the setup path and positive response at fixed auxiliary input."""
    signed_gain = np.dot(axis, path)
    if abs(signed_gain) <= 0.05 * np.linalg.norm(axis):
        return None
    primary = np.eye(len(path))[0]
    adjustment = np.asarray(axis) / signed_gain - primary
    shrink = max(1.0, abs(adjustment[0]) / 0.75, np.linalg.norm(adjustment[1:]) / 1.5)
    return primary + adjustment / shrink


def choose_axis(groups, setup, cue, slope, method):
    path = np.r_[1.0, slope]
    primary = np.eye(len(path))[0]
    try:
        axes = candidate_axes(groups, method)
    except ConvergenceWarning:
        return primary, "ICA did not converge"

    source = setup @ axes
    source = source.reshape(2, 10 * HZ, -1)
    source -= source.mean(axis=1, keepdims=True)
    expected = cue.reshape(2, 10 * HZ)
    expected = expected - expected.mean(axis=1, keepdims=True)
    denominator = (
        np.linalg.norm(source, axis=1) * np.linalg.norm(expected, axis=1)[:, None]
    )
    correlation = (source * expected[:, :, None]).sum(axis=1) / np.maximum(
        denominator, 1e-12
    )
    # Normalize polarity to the measured setup path before requiring agreement on both breaths.
    agreement = (correlation * np.sign(path @ axes)).min(axis=0)
    for i in np.argsort(-agreement):
        if agreement[i] < 0.10:
            break
        axis = guarded_axis(axes[:, i], path)
        if axis is not None:
            return axis, float(agreement[i])
    return primary, "No source had consistent setup gain and polarity"


def simulate():
    rng = np.random.default_rng(16)
    cue = np.sin(2 * np.pi * np.arange(20 * HZ) / (10 * HZ))
    mixing = np.array([[1.0, 0.20, -0.15], [0.65, 1.0, 0.2], [-0.40, 0.10, 1.0]])
    setup = np.column_stack((cue, np.zeros((len(cue), 2)))) @ mixing
    groups = [
        np.column_stack((np.sin(np.arange(300) * 0.11), rng.laplace(size=(300, 2))))
        * scale
        @ mixing
        for scale in ([0.7, 0.25, 1.0], [1.0, 0.8, 0.3], [0.7, 1.2, 1.5])
    ] + [setup]
    commands = np.array([-0.40, -0.34, 1.40, 1.46, 0.20])
    posture = [0.4, 0.4, -0.4, -0.4, 0.3]
    radial = [0.2, 0.2, -0.24, -0.24, 0.2]
    measured = np.repeat(
        np.column_stack((commands, posture, radial)) @ mixing, 4 * HZ, axis=0
    )
    residual, slope = path_residual(setup, measured)
    results = {}
    for name in ("Direct", *METHODS):
        axis = (
            np.array([1.0, 0.0, 0.0])
            if name == "Direct"
            else choose_axis(groups, setup, cue, slope, name)[0]
        )
        levels = (measured[:, 0] + residual @ axis[1:]).reshape(-1, 4 * HZ)
        settled = levels[:, -1]
        results[name] = {
            "hold_mae": float(np.mean(abs(settled - commands))),
            "max_plateau_width": float(np.ptp(levels, axis=1).max()),
            "low_step": float(settled[1] - settled[0]),
            "high_step": float(settled[3] - settled[2]),
        }
    return results


def report(data, replay):
    settings_used, observations = [], []

    def build(streams, timeline, parent, tracker, settings):
        baseline = readout(streams, timeline, parent, tracker, settings)[:, 1]
        axes = normalized_axes(timeline, tracker, settings)
        points, _ = components(tracker, timeline.packet, timeline.xyz, timeline.clock)
        axes[:, 0] = (points @ tracker.direction) * (
            tracker.pause_gain * settings["gain"]
        )
        clock = timeline.clock
        start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
        setup = axes[interval(clock, start, start + 20)]
        rest_start, rest_end = timeline.periods["pre_baseline"]
        rest = axes[interval(clock, rest_start, min(rest_end, rest_start + 180))]
        if (
            len(setup) != 20 * HZ
            or not np.isfinite(setup).all()
            or len(rest) != 180 * HZ
        ):
            raise ValueError(
                "Expected the early 180 seconds and two completed Polar setup breaths"
            )
        groups = [g[np.isfinite(g).all(axis=1)] for g in np.split(rest, 6)]
        groups = [g for g in groups if len(g) >= 20 * HZ] + list(np.split(setup, 2))
        residual, slope = path_residual(setup, axes)
        cue = np.sin(2 * np.pi * np.arange(len(setup)) / (10 * HZ))
        direct, recentered, diagnostics = [baseline], [], {}
        smooth_residual = trailing_features(residual, HZ)
        for method, count in RECIPES:
            weights, agreement = choose_axis(
                [g[:, :count] for g in groups],
                setup[:, :count],
                cue,
                slope[: count - 1],
                method,
            )
            for samples in (residual, smooth_residual):
                delta = samples[:, : count - 1] @ weights[1:]
                delta = np.where((clock >= start + 20) & np.isfinite(delta), delta, 0.0)
                direct.append(baseline + delta)
                recentered.append(
                    replay_with_marked_rest(
                        streams,
                        timeline,
                        parent + delta / settings["gain"],
                        baseline + delta,
                        settings,
                    )
                )
            diagnostics[f"{method} · {count} channels"] = {
                "weights": weights.tolist(),
                "worst_setup_cycle_agreement": agreement,
            }
        settings_used.append(diagnostics)
        return np.column_stack((*direct, *recentered))

    def observe(trial, _ticks, reference, wave):
        if trial.repeat < 5:
            return
        time = trial.elapsed_ms[trial.score_span] / 1000
        selected = block_selection(time, reference, wave[:, 0], 0).ravel()
        error = (
            (wave[selected] - reference[selected, None])
            .reshape(-1, HZ, len(NAMES))
            .mean(axis=1)
        )
        span = np.ptp(np.percentile(reference, (5, 95)))
        matrix, limits = turn_limits(
            reference, reference, belt_extrema(reference, span)
        )
        rows_pass = matrix @ (wave - reference[:, None]) <= limits[:, None] + 1e-8
        observations.append(
            (trial.pilot, np.mean(error**2, axis=0), rows_pass.all(axis=0))
        )

    pilots = read_pilots(
        data,
        replay,
        build,
        chronological=True,
        observe_trial=observe,
        fixed_columns=range(FIRST_RECENTERED, len(NAMES)),
    )
    development, _ = summarize(pilots, True, names=NAMES)
    reserved, rests = summarize(pilots, False, names=NAMES)
    selected, _ = choose(development, names=NAMES)
    selected_by_method = {
        method: choose(
            development,
            names=(BASE, *(name for name in NAMES if name.startswith(method))),
        )[0]
        for method in METHODS
    }
    widths = np.concatenate([r["motion"] for r in rests])
    errors = np.concatenate([r["errors"] for r in rests])
    slow_mse = np.mean(
        [
            np.mean([m for p, m, _ in observations if p == wearer], axis=0)
            for wearer in (1, 2)
        ],
        axis=0,
    )
    turns = np.sum([row for _, _, row in observations], axis=0)
    for i, method in enumerate(NAMES):
        reserved[method].update(
            quiet_joint_pass=int(
                ((widths[:, i] <= PRIMARY) & (errors[:, i] <= PRIMARY)).sum()
            ),
            one_second_level_rmse=float(np.sqrt(slow_mse[i])),
            joint_turn_trials=int(turns[i]),
            pace=pace_in_pilot_rests(rests, i),
        )
    return {
        "baseline": "vibration-corrected tilt with live rest and gain",
        "earlier_selection": selected,
        "earlier_selection_by_method": selected_by_method,
        "reserved_trials": len(observations),
        "setup": settings_used,
        "reserved": reserved,
        "simulation": simulate(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
