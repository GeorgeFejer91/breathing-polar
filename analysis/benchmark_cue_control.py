# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare the pacing cue and Polar readouts with measured Vernier movement and timing."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_paired_deviations import (
    CYCLE_MS,
    correlation,
    released_estimates,
    repeat_pairs,
)
from benchmark_pilot_baselines import score_reserved
from benchmark_polar_correlation import ROOT, balanced, load_trials

METHODS = (
    "recorded_cue",
    "harmonic_guarded",
    "control_gravity_fast",
    "control_repeat_setup",
    "control_repeat_setup_gain",
    "control_projection_matched",
    "control_packet_history",
    "control_local_motion",
    "control_repeated_axis",
    "control_stage_range",
    "control_stage_cue",
    "control_stage_pause",
    "control_stage_normal_center",
)
CYCLE_S = CYCLE_MS / 1000
MIN_TICKS = 90
REFERENCE_SHIFT_S = 0.30
INFERENCE_TICK_S = 0.10
ZERO_S = 1e-9
RESIDUAL_CHANNELS = (
    "vernier",
    "recorded_cue",
    "control_projection_matched",
    "control_packet_history",
    "control_stage_cue",
    "control_stage_pause",
    "control_stage_normal_center",
)
RESIDUAL_METRICS = (
    "whole_r",
    "residual_r",
    "residual_rms",
    "remaining_variance_fraction",
)


def pace_basis(seconds):
    phase = seconds * (2 * np.pi / CYCLE_S)
    return np.column_stack((np.ones(len(seconds)), np.sin(phase), np.cos(phase)))


def trial_residual_scores(seconds, signals):
    """Remove each column's own fixed-paced fundamental. Column zero is the measured belt."""
    design = pace_basis(seconds)
    residual = signals - design @ np.linalg.lstsq(design, signals, rcond=None)[0]
    rms = np.sqrt(np.mean(residual**2, axis=0))
    spread = np.std(signals, axis=0)
    # An exactly harmonic or constant channel can leave floating-point fit noise.
    tolerance = (
        100 * np.finfo(float).eps * np.maximum(1, np.max(np.abs(signals), axis=0))
    )
    raw_r = [correlation(signals[:, 0], column) for column in signals.T]
    residual_r = [
        correlation(residual[:, 0], column)
        if rms[0] > tolerance[0] and rms[i] > tolerance[i]
        else None
        for i, column in enumerate(residual.T)
    ]
    fraction = np.divide(
        rms**2, spread**2, where=spread > tolerance, out=np.full_like(rms, np.nan)
    )
    return np.asarray([raw_r, residual_r, rms, fraction], dtype=float).T


def residual_report(trials, estimates):
    indices = [METHODS.index(name) for name in RESIDUAL_CHANNELS[1:]]
    scores = []
    per_trial = []

    def named(rows):
        return {
            channel: {
                metric: float(v) if np.isfinite(v) else None
                for metric, v in zip(RESIDUAL_METRICS, row, strict=True)
            }
            for channel, row in zip(RESIDUAL_CHANNELS, rows, strict=True)
        }

    for trial in trials:
        span = trial.score_span
        waves = estimates[trial.pilot, trial.number][span][:, indices]
        signals = np.column_stack((trial.references[span, 1], waves))
        seconds = trial.elapsed_ms[span] / 1000
        scores.append(trial_residual_scores(seconds, signals))
        per_trial.append(
            {
                "pilot": trial.pilot,
                "trial": trial.number,
                "condition": trial.condition,
                "repeat": trial.repeat,
                "ticks": len(seconds),
                "channels": named(scores[-1]),
            }
        )
    return {
        "measure": "Each channel has its own least-squares offset, sine and cosine at the ten-second pace on the entire original trial score window. Correlations use measured Vernier on the same ticks. Remaining variance is residual mean square divided by original centered variance. Fitting is for retrospective scoring only.",
        "balanced": named(balanced(np.asarray(scores), trials, range(len(trials)))),
        "trials": per_trial,
    }


def cycle_delays(seconds, signals):
    """Peak delay of each signal's 0.1 Hz fundamental on its native ticks, relative to the cue schedule."""
    if len(seconds) < MIN_TICKS:
        return np.full(signals.shape[1], np.nan)
    valid = np.isfinite(signals).all(axis=0)
    delays = np.full(signals.shape[1], np.nan)
    if valid.any():
        design = pace_basis(seconds)
        _, sine, cosine = np.linalg.lstsq(design, signals[:, valid], rcond=None)[0]
        amplitude = np.hypot(sine, cosine)
        # A constant level has no phase, including roundoff from the least-squares fit.
        resolved = amplitude > 1e-10 * np.maximum(
            1, np.max(np.abs(signals[:, valid]), axis=0)
        )
        delays[valid] = np.where(
            resolved, -np.arctan2(cosine, sine) * CYCLE_S / (2 * np.pi), np.nan
        )
    return delays


def cycle_difference(first, second):
    """Return first minus second on the shorter arc of the ten-second cycle."""
    delta = (first - second + CYCLE_S / 2) % CYCLE_S - CYCLE_S / 2
    return np.where(np.abs(delta) <= ZERO_S, 0.0, delta)


def timing_records(trials, estimates):
    """Score only; the phase fit never changes the estimate or shifts an input waveform."""
    records = []
    for a, b in repeat_pairs(trials, (5, 6)):
        per_trial = []
        for trial in (a, b):
            elapsed = trial.elapsed_ms[trial.score_span]
            measured = trial.references[trial.score_span, 1]
            estimates_here = estimates[trial.pilot, trial.number][trial.score_span]
            waves = np.column_stack((measured, estimates_here))
            cycles = []
            for cycle in range(4):
                use = elapsed // CYCLE_MS == cycle
                cycles.append(cycle_delays(elapsed[use] / 1000, waves[use]))
            per_trial.append(np.stack(cycles))
        records.append((a.pilot, a.condition, cycle_difference(*per_trial)))
    return records


def timing_summary(data):
    reference, prediction = data.T
    valid = np.isfinite(reference) & np.isfinite(prediction)
    belt = reference[valid]
    wave = prediction[valid]
    usable_reference = np.isfinite(reference) & (np.abs(reference) >= REFERENCE_SHIFT_S)
    qualifying = np.abs(belt) >= REFERENCE_SHIFT_S
    moves = np.abs(wave[qualifying])
    correct = np.sign(wave[qualifying]) == np.sign(belt[qualifying])
    # Keep ties and unavailable predictions in the reference-opportunity denominator.
    direction = {
        "reference_cycles": int(usable_reference.sum()),
        "available": int(qualifying.sum()),
        "correct_any_resolved_sign": int(correct.sum()),
        "correct_at_least_one_tick": int((correct & (moves >= INFERENCE_TICK_S)).sum()),
        "predicted_less_than_one_tick": int((moves < INFERENCE_TICK_S).sum()),
    }
    summary = {
        "cycles": len(reference),
        "reference_phase_available": int(np.isfinite(reference).sum()),
        "both_phases_available": len(belt),
        "direction_for_reference_shift": direction,
        "first_earlier_or_later": {
            label: {
                "reference_cycles": int(
                    np.count_nonzero(sign * reference >= REFERENCE_SHIFT_S)
                ),
                "correct_at_least_one_tick": int(
                    np.count_nonzero(
                        (sign * belt >= REFERENCE_SHIFT_S)
                        & (sign * wave >= INFERENCE_TICK_S)
                    )
                ),
            }
            for label, sign in (("earlier", -1), ("later", 1))
        },
        "mean_absolute_timing_error_s": None,
        "r": None,
        "gain": None,
        "predicted_difference_rms_s": None,
    }
    if len(belt):
        error = cycle_difference(wave, belt)
        summary["mean_absolute_timing_error_s"] = float(np.mean(np.abs(error)))
        summary["predicted_difference_rms_s"] = float(np.sqrt(np.mean(wave**2)))
        summary["r"] = correlation(belt, wave)
        centered = belt - belt.mean()
        if centered @ centered > ZERO_S**2:
            summary["gain"] = float(
                centered @ (wave - wave.mean()) / (centered @ centered)
            )
    return summary


def report(replay):
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    source, labels = released_estimates(replay, trials)
    indices = [labels.index(m) for m in METHODS]
    estimates = {key: values[:, indices] for key, values in source.items()}
    absolute, paired = score_reserved(trials, estimates, METHODS)
    records = timing_records(trials, estimates)
    outputs = {}
    for pilot, group in [(None, "both"), (1, "pilot1"), (2, "pilot2")]:
        wave = absolute["balanced" if pilot is None else group]
        repeat = paired["balanced"] if pilot is None else paired["pilots"][str(pilot)]
        selected = [rows for p, _, rows in records if pilot is None or pilot == p]
        differences = np.concatenate(selected)
        outputs[group] = {
            "trials": wave["trials"],
            "pairs": repeat["pairs"],
            "paired_ticks": repeat["scored_ticks"],
            "methods": {
                name: {
                    "whole": {
                        k: wave["methods"][name][k]
                        for k in (
                            "r",
                            "plv",
                            "depth_ratio_at_vernier_turns",
                            "return_ratio_at_vernier_turns",
                            "level_rmse",
                        )
                    },
                    "between_attempts": {
                        k: repeat["methods"][name][k]
                        for k in ("delta_r", "delta_slope")
                    },
                    "cycle_timing": timing_summary(differences[:, [0, i + 1]]),
                }
                for i, name in enumerate(METHODS)
            },
        }
    return {
        "cycle_seconds": CYCLE_S,
        "minimum_ticks_per_cycle": MIN_TICKS,
        "reference_timing_threshold_s": REFERENCE_SHIFT_S,
        "inference_tick_s": INFERENCE_TICK_S,
        "subtraction": "repetition 5 minus repetition 6; positive timing difference means the first attempt peaked later",
        "aggregation": "Whole waveform and between-attempt scores weight wearers and conditions equally. Timing statistics pool corresponding cycles within each group.",
        "timing_measure": "Delay of the fitted ten-second fundamental relative to the cue schedule. This scoring-only fit uses one complete eligible cycle at a time.",
        "after_removing_paced_fundamental": residual_report(trials, estimates),
        "groups": outputs,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    print(json.dumps(report(cli.parse_args().replay), indent=2, allow_nan=False))
