# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare causal local trends on a modeled back strap and the measured H10 pilots."""

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import read_pilots, summarize, uncued_pace
from benchmark_packet_coupling import levels
from benchmark_quiet_levels import PRIMARY
from benchmark_standing_chest_depth import DT, clean, summarize as summarize_standing
from benchmark_standing_strap import (
    MECHANICAL,
    PACKET_TICKS,
    PLAY_MM,
    participant,
    simulate_rotor,
    summarize_transport,
)
from polar_repeat_setup import HZ
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

PACKET_S = PACKET_TICKS * DT
BASELINES = ("rotor_reduced_mean", "rotor_reduced_mean_lead")
PUBLISHED = "published vibration correction"


@dataclass(frozen=True)
class Recipe:
    method: str
    packets: int
    advance_s: float
    pass_hz: float = 0
    penalty: float = 0

    @property
    def name(self):
        label = f"{self.method}/{self.packets}/{self.advance_s:g}s"
        if self.pass_hz:
            label += f"/{self.pass_hz:g}Hz/{self.penalty:g}"
        return label


RECIPES = (
    *(Recipe("linear", n, h) for n, h in product((3, 4, 5, 7), (0.09, 0.18, 0.27))),
    *(Recipe("quadratic", n, h) for n, h in product((4, 5, 7), (0.09, 0.18))),
    *(
        Recipe(kind, n, h)
        for n, h, kind in product(
            (3, 5, 7),
            (0.09, 0.18, 0.27),
            ("median", "median line", "agreement", "limited slope"),
        )
    ),
    *(
        Recipe("frequency", n, h, low, alpha)
        for n, h, low, alpha in product(
            (7, 11), (0.09, 0.18, 0.27), (0.50, 0.65), (0.03, 0.10)
        )
    ),
)
RECIPE_BY_NAME = {recipe.name: recipe for recipe in RECIPES}
SHORT_MEDIAN = Recipe("median", 5, 0.09).name
OPTICAL_OUTPUTS = ("back_chest", "shape", *BASELINES, *RECIPE_BY_NAME)


def frequency_weights(count, interval_s, recipe):
    passband = np.linspace(0, recipe.pass_hz, 96)
    frequencies = np.r_[passband, np.linspace(1.2, 0.5 / interval_s, 96)]
    desired = np.r_[np.exp(2j * np.pi * passband * recipe.advance_s), np.zeros(96)]
    design = np.exp(-2j * np.pi * frequencies[:, None] * interval_s * np.arange(count))
    gram = (design.conj().T @ design).real / len(frequencies) + recipe.penalty * np.eye(
        count
    )
    rhs = (design.conj().T @ desired).real / len(frequencies)
    fit = np.linalg.solve(gram, rhs)
    constant = np.linalg.solve(gram, np.ones(count))
    return (fit + constant * ((1 - fit.sum()) / constant.sum()))[::-1]


def median_motion(delta, time, advance, method):
    first, last = np.triu_indices(len(time), 1)
    slope = np.median((delta[:, last] - delta[:, first]) / (last - first), axis=1)
    correction = slope * advance
    changes = np.diff(delta[:, -3:], axis=1)
    if method == "median line":
        correction += np.median(delta - slope[:, None] * time, axis=1)
    elif method == "agreement":
        correction = np.where(
            np.all(changes * slope[:, None] > 0, axis=1), correction, 0
        )
    elif method == "limited slope":
        last_step = changes[:, -1]
        limit = np.minimum(abs(slope), abs(last_step)) * advance
        correction = np.where(last_step * slope > 0, np.sign(slope) * limit, 0)
    return correction


def predict(samples, recipe, span, *, interval_s=PACKET_S):
    """Use a fixed recent history to adjust timing while retaining the latest measured level."""
    samples = np.asarray(samples, dtype=float)
    count = max(3, round((recipe.packets - 1) * PACKET_S / interval_s) + 1)
    if len(samples) < count:
        return samples.copy()
    time = np.arange(1 - count, 1, dtype=float)
    advance = recipe.advance_s / interval_s
    windows = np.lib.stride_tricks.sliding_window_view(samples, count)
    current = windows[:, -1]
    delta = windows - current[:, None]
    if recipe.method in ("linear", "quadratic"):
        degree = 1 if recipe.method == "linear" else 2
        design = np.vander(time, degree + 1, increasing=True)
        weights = (advance ** np.arange(degree + 1)) @ np.linalg.pinv(design)
        correction = delta @ weights
    elif recipe.method == "frequency":
        correction = delta @ frequency_weights(count, interval_s, recipe)
    else:
        correction = median_motion(delta, time, advance, recipe.method)
    moving = (abs(delta[:, -2]) > 0.01 * span) & np.isfinite(delta).all(axis=1)
    correction = np.where(moving, correction, 0)
    output = samples.copy()
    output[count - 1 :] += np.clip(correction, -span / 4, span / 4)
    return output


def completed_packet_outputs(held, recipes, span):
    complete = held[PACKET_TICKS::PACKET_TICKS]
    available = np.arange(len(held)) // PACKET_TICKS - 1
    return {
        recipe.name: np.where(
            available >= 0, predict(complete, recipe, span)[available], np.nan
        )
        if len(complete)
        else held.copy()
        for recipe in recipes
    }


def back_waveforms(waves, contact, roll, neutral, span):
    no_roll = np.zeros_like(roll)
    mean = simulate_rotor(contact - neutral, no_roll, 0.5, average_packet=True)
    lead = simulate_rotor(
        contact - neutral, no_roll, 0.5, lead_span=span, average_packet=True
    )
    return {
        "back_chest": waves["back_chest"],
        "shape": waves["shape"],
        BASELINES[0]: mean + neutral,
        BASELINES[1]: lead + neutral,
        **{
            k: v + neutral
            for k, v in completed_packet_outputs(mean, RECIPES, span).items()
        },
    }


def back_scores(people):
    summaries = summarize_standing(
        people, required=OPTICAL_OUTPUTS, outputs=OPTICAL_OUTPUTS, oriented_sites=()
    )
    return {
        key: {
            "expirations": result["covered_expirations"],
            "waveform_r": result["median_trial_waveform_r"]["median"],
            "depth_r": result["depth_r"]["median"],
            **summarize_transport(people, key, outputs=OPTICAL_OUTPUTS),
        }
        for key, result in summaries.items()
    }


def score_control(row):
    return np.mean(
        [
            row["waveform_r"],
            row["depth_r"],
            row["phase_locking"],
            max(0, 1 - abs(row["fall_gain"] - 1)),
        ]
    )


def optical_report(data):
    mechanics = {k: MECHANICAL[k] for k in BASELINES}
    mechanics.update(dict.fromkeys(RECIPE_BY_NAME, (0.5, 0, "mean")))
    folders = sorted(
        (p for p in data.glob("Spiro*") if p.is_dir() and p.name[5:].isdigit()),
        key=lambda p: int(p.name[5:]),
    )
    people = {
        p.name: participant(p, mechanical=mechanics, build_waves=back_waveforms)
        for p in folders
    }
    eligible = [(key, value) for key, value in people.items() if value is not None]
    earlier = dict(eligible[:8])
    later = dict(eligible[8:])
    if not earlier or not later:
        raise ValueError("Expected development and reserved optical participants")
    development, reserved = back_scores(earlier), back_scores(later)
    primary = max(RECIPE_BY_NAME, key=lambda k: score_control(development[k]))
    waveform = max(RECIPE_BY_NAME, key=lambda k: development[k]["waveform_r"])
    descriptive = max(RECIPE_BY_NAME, key=lambda k: reserved[k]["waveform_r"])
    return {
        "development_participants": list(earlier),
        "reserved_participants": list(later),
        "selected_on_control": primary,
        "selected_on_waveform": waveform,
        "highest_reserved_waveform_descriptive": descriptive,
        "short_median": SHORT_MEDIAN,
        "development": development,
        "reserved": reserved,
    }


def polar_report(data, replay, recipes):
    def build(streams, timeline, parent, _tracker, settings):
        _, corrected = levels(
            timeline,
            streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        ).T
        return np.column_stack(
            (
                corrected,
                *(predict(corrected, item, 1.0, interval_s=1 / HZ) for item in recipes),
            )
        )

    names = (PUBLISHED, *(r.name for r in recipes))
    pilots = read_pilots(data, replay, build, chronological=True)
    results, rests = summarize(pilots, False, names=names)
    for j, scores in enumerate(results.values()):
        error = np.concatenate([r["errors"][:, j] for r in rests])
        width = np.concatenate([r["motion"][:, j] for r in rests])
        scores["joint_quiet_pass"] = int(
            ((error <= PRIMARY) & (width <= PRIMARY)).sum()
        )
        scores["uncued_pace"] = uncued_pace(rests, j)
    return {
        "trials": sum(repeat >= 5 for paced, _ in pilots for repeat, _ in paced),
        "scores": results,
    }


def hold_simulation(recipes, *, play_mm=PLAY_MM):
    levels = (-0.50, 1.45, 0.10, 0.22, -0.50)
    positions = [np.full(round(4 / DT), levels[0])]
    holds = [slice(0, len(positions[0]))]
    for previous, level, seconds in zip(
        levels[:-1], levels[1:], (4, 2.5, 1.3, 5.2), strict=True
    ):
        ramp = np.linspace(previous, level, round(seconds / DT), endpoint=False)
        start = sum(map(len, positions)) + len(ramp)
        length = round(4 / DT)
        positions.extend((ramp, np.full(length, level)))
        holds.append(slice(start, start + length))
    wanted = np.concatenate(positions)
    span_mm = 4.0
    held = (
        simulate_rotor(
            wanted * span_mm,
            np.zeros_like(wanted),
            0.5,
            average_packet=True,
            play_mm=play_mm,
        )
        / span_mm
    )
    estimated = {BASELINES[0]: held, **completed_packet_outputs(held, recipes, 1.0)}
    result = {}
    second = round(1 / DT)
    for name, wave in estimated.items():
        last = np.asarray([wave[s][-second:] for s in holds])
        first = np.asarray([wave[s][:second] for s in holds[1:]])
        settled = np.median(last, axis=1)
        result[name] = {
            "max_first_second_error": float(
                np.max(abs(first - np.asarray(levels[1:])[:, None]))
            ),
            "max_last_second_error": float(
                np.max(abs(last - np.asarray(levels)[:, None]))
            ),
            "max_last_second_drift": float(np.ptp(last, axis=1).max()),
            "shallow_rise": float(settled[3] - settled[2]),
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--standing", type=Path, required=True)
    cli.add_argument("--pilots", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        optical = optical_report(args.standing)
        names = dict.fromkeys(
            optical[key]
            for key in (
                "selected_on_control",
                "selected_on_waveform",
                "highest_reserved_waveform_descriptive",
                "short_median",
            )
        )
        recipes = [RECIPE_BY_NAME[k] for k in names]
        summary = {
            "optical": optical,
            "native": polar_report(args.pilots, args.replay, recipes),
            "simulation": hold_simulation(recipes),
            "play_sensitivity": {
                str(play): hold_simulation((), play_mm=play)[BASELINES[0]]
                for play in (0, 0.025, 0.05, 0.10, 0.20)
            },
        }
        payload = json.dumps(clean(summary), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
