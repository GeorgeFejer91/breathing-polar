# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "openpyxl==3.1.5"]
# ///
"""Test fixed causal mixtures of upper- and mid-chest belts against Vernier."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from benchmark_feedback_agreement import score_block
from benchmark_quiet_levels import HIGH, LOW, PRIMARY, TICKS
from benchmark_reference_belts import (
    CONTROL_SKIP,
    HZ,
    LENGTH,
    SETUP,
    distribution,
    read_archive,
)
from benchmark_uncued_breaths import turns
from numpy.lib.stride_tricks import sliding_window_view
from threadpoolctl import threadpool_limits

WEIGHTS = tuple(i / 20 for i in range(21))
DELAYS = tuple(range(HZ + 1))
HISTORY = max(DELAYS)


def split_people(names):
    cohorts = defaultdict(list)
    for name in names:
        cohorts[name.split("_", 1)[0]].append(name)
    development, reserve = [], []
    for _, cohort in sorted(cohorts.items()):
        for i, name in enumerate(
            sorted(cohort, key=lambda x: int(x.rsplit("_", 1)[1])), 1
        ):
            (reserve if i % 3 else development).append(name)
    return development, reserve


def scaled_windows(blocks):
    setup = blocks["natural"][:SETUP]
    if len(setup) != SETUP or not np.isfinite(setup).all():
        return None
    low, high = np.quantile(setup, [0.05, 0.95], axis=0)
    if np.any(high <= low):
        return None
    windows = {
        phase: blocks[phase][start - HISTORY : start + LENGTH]
        for phase, start in (("natural", SETUP), ("controlled", CONTROL_SKIP))
    }
    if any(
        len(x) != HISTORY + LENGTH or not np.isfinite(x).all() for x in windows.values()
    ):
        return None
    return {phase: (raw - low) / (high - low) for phase, raw in windows.items()}


def fuse(sensors, recipe):
    weight, rip_delay, pzt_delay = recipe
    now = np.arange(HISTORY, len(sensors))
    return (
        weight * sensors[now - rip_delay, 0]
        + (1 - weight) * sensors[now - pzt_delay, 1]
    )


def correlation_grid(reference, sensors):
    """Use centered products to score the grid without storing each waveform."""
    idx = np.arange(HISTORY, len(sensors)) - np.asarray(DELAYS)[:, None]
    rip, pzt = sensors[idx, 0], sensors[idx, 1]
    rip, pzt = (
        rip - rip.mean(axis=1, keepdims=True),
        pzt - pzt.mean(axis=1, keepdims=True),
    )
    y = reference - reference.mean()
    a = np.asarray(WEIGHTS)[:, None, None]
    b = 1 - a
    numerator = a * (rip @ y)[:, None] + b * (pzt @ y)[None, :]
    power = (
        a**2 * np.sum(rip**2, axis=1)[:, None]
        + b**2 * np.sum(pzt**2, axis=1)[None, :]
        + 2 * a * b * (rip @ pzt.T)
    )
    denominator = np.linalg.norm(y) * np.sqrt(np.maximum(power, 0))
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > 1e-10,
    )


def choose_recipe(grid):
    best = np.unravel_index(np.nanargmax(grid), grid.shape)
    return WEIGHTS[best[0]], DELAYS[best[1]], DELAYS[best[2]]


def quiet_sections(reference):
    windows = sliding_window_view(reference, TICKS)
    lo, mid, hi = np.quantile(windows, [0.05, 0.5, 0.95], axis=1)
    quiet = hi - lo <= PRIMARY
    sections = {}
    for name, level in (("high", mid >= HIGH), ("low", mid <= LOW)):
        selected = []
        end = 0
        for start in np.flatnonzero(quiet & level):
            if start >= end:
                end = int(start) + TICKS
                selected.append(slice(int(start), end))
        sections[name] = selected
    return sections


def score_window(window, recipes):
    reference = window[HISTORY:, 0]
    sensors = window[:, 1:]
    outputs = np.column_stack([fuse(sensors, recipe) for recipe in recipes.values()])
    # Repeat the Vernier column to use the established phase scorer's reference output.
    _, _, _, corr, plv, _ = score_block(
        np.column_stack((reference, reference, outputs)), 12
    )
    threshold = 0.10 * np.ptp(np.quantile(reference, [0.05, 0.95]))
    peaks, troughs, cycles = turns(reference, [slice(0, LENGTH)], threshold, 0.15, 1.5)
    start, peak, end = cycles.T
    rise = reference[peak] - reference[start]
    fall = reference[peak] - reference[end]
    rise_ok, fall_ok = rise > 0, fall > 0
    quiet = quiet_sections(reference)
    scored = {}
    for i, (name, output) in enumerate(zip(recipes, outputs.T, strict=True), 1):
        quiet_scores = {}
        for level, sections in quiet.items():
            rows = []
            for section in sections:
                values = output[section]
                error = float(np.mean(np.abs(values - reference[section])))
                excursion = np.ptp(np.quantile(values, [0.05, 0.95]))
                rows.append(
                    {"steady": bool(excursion <= PRIMARY), "height": error <= PRIMARY}
                )
            quiet_scores[level] = rows
        scored[name] = {
            "r": float(corr[i]) if np.isfinite(corr[i]) else None,
            "plv": float(plv[i]) if np.isfinite(plv[i]) else None,
            "peak_mae": float(np.mean(np.abs(output[peaks] - reference[peaks])))
            if len(peaks)
            else None,
            "trough_mae": float(np.mean(np.abs(output[troughs] - reference[troughs])))
            if len(troughs)
            else None,
            "rise_gain": float(
                np.median(
                    (output[peak[rise_ok]] - output[start[rise_ok]]) / rise[rise_ok]
                )
            )
            if rise_ok.any()
            else None,
            "fall_gain": float(
                np.median(
                    (output[peak[fall_ok]] - output[end[fall_ok]]) / fall[fall_ok]
                )
            )
            if fall_ok.any()
            else None,
            "quiet": quiet_scores,
        }
    return scored


def summarize(windows):
    names = next(iter(windows)).keys()
    summary = {}
    for name in names:
        rows = [x[name] for x in windows]
        entry = {
            key: distribution(r[key] for r in rows)
            for key in ("r", "plv", "peak_mae", "trough_mae", "rise_gain", "fall_gain")
        }
        entry["r_ge_0.90_count"] = sum(
            r["r"] is not None and r["r"] >= 0.90 for r in rows
        )
        entry["quiet"] = {}
        for level in ("high", "low"):
            all_windows = [q for r in rows for q in r["quiet"][level]]
            entry["quiet"][level] = {
                "windows": len(all_windows),
                "people": sum(bool(r["quiet"][level]) for r in rows),
                "steady": sum(q["steady"] for q in all_windows),
                "height": sum(q["height"] for q in all_windows),
                "joint_pass": sum(q["steady"] and q["height"] for q in all_windows),
            }
        summary[name] = entry
    return summary


def run(path):
    digest, blocks = read_archive(path)
    development, reserve = split_people(blocks)
    windows = {name: scaled_windows(stages) for name, stages in blocks.items()}
    excluded = {
        "development": sum(windows[n] is None for n in development),
        "reserve": sum(windows[n] is None for n in reserve),
    }
    development = [name for name in development if windows[name] is not None]
    reserve = [name for name in reserve if windows[name] is not None]
    phases = ("natural", "controlled")
    development_grids = [
        np.nanmedian(
            [
                correlation_grid(windows[n][p][HISTORY:, 0], windows[n][p][:, 1:])
                for n in development
            ],
            axis=0,
        )
        for p in phases
    ]
    criterion = np.mean(development_grids, axis=0)
    recipes = {
        "rip": (1.0, 0, 0),
        "pzt": (0.0, 0, 0),
        "25_rip_75_pzt": (0.25, 0, 0),
        "chosen_no_delay": choose_recipe(criterion[:, :1, :1]),
        "chosen_with_delay": choose_recipe(criterion),
    }
    result = {}
    for phase in phases:
        result[phase] = {}
        for group, people in (("development", development), ("reserve", reserve)):
            scored = [score_window(windows[n][phase], recipes) for n in people]
            result[phase][group] = summarize(scored)
        best = [
            float(
                np.nanmax(
                    correlation_grid(
                        windows[n][phase][HISTORY:, 0], windows[n][phase][:, 1:]
                    )
                )
            )
            for n in reserve
        ]
        result[phase]["reserve_hindsight"] = {
            "r": distribution(best),
            "r_ge_0.90_count": sum(r >= 0.90 for r in best),
        }
    return {
        "archive_md5": digest,
        "people": {"development": len(development), "reserve": len(reserve)},
        "excluded": excluded,
        "recipes_rip_weight_and_delays_in_ticks": recipes,
        "summary": result,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "archive", type=Path, help="published ZIP from doi:10.5281/zenodo.22101287"
    )
    with threadpool_limits(limits=1):
        print(json.dumps(run(cli.parse_args().archive), indent=2, allow_nan=False))
