# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pandas==3.0.1"]
# ///
"""Locate amplitude loss and test a fixed, breath-relative setup scale."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import (
    MIN_SPAN_FRACTION,
    SETUP_S,
    load_trials,
    median_or_none,
    robust_span,
    rotor_readout,
    rotor_samples,
    score_breaths,
)
from benchmark_circumference_timing import packet_prediction
from benchmark_linkage_headroom import (
    CHEST_WEIGHT,
    motion_limits,
    range_result,
    setup_drive,
)
from benchmark_optical_linkage import transmitted_travel
from score_wearer_control import cycle_intervals

STAGES = (
    "tape",
    "transmitted",
    "10 ms",
    "180 ms",
    "180 ms half lead",
    "180 ms linear lead",
)
PACKET_ROWS = 18
GAIN_BOUNDS = (0.8, 1.2)
MIN_SETUP_CYCLES = 3


def cycle_setup_scale(time, levels):
    """Center each completed setup breath on its own trough to estimate range."""
    span = robust_span(levels[np.isfinite(levels)])
    cycles = cycle_intervals(time, levels, 0.15 * span, 0.015)
    if len(cycles) < MIN_SETUP_CYCLES:
        return span, len(cycles)
    centered = [levels[left:right] - levels[left] for left, _, right in cycles]
    return robust_span(np.concatenate(centered)), len(cycles)


def shared_multiplier_possible(gains):
    """Check whether even hindsight can scale every supplied gain into tolerance."""
    gains = np.asarray(gains)
    if np.min(gains) <= 0:
        return False
    low, high = GAIN_BOUNDS
    return bool(low / np.min(gains) <= high / np.max(gains))


def readouts(drive, tape):
    travel = transmitted_travel(drive.position(tape), 0.10, relaxation=0)
    held = drive.distance(rotor_readout(travel, 0, PACKET_ROWS, 0))
    lead = drive.distance(
        packet_prediction(rotor_samples(travel, 0), PACKET_ROWS, "linear")
    )
    return dict(
        zip(
            STAGES,
            (
                tape,
                drive.distance(travel),
                drive.distance(rotor_readout(travel, 0, 1, 0)),
                held,
                (held + lead) / 2,
                lead,
            ),
            strict=True,
        )
    )


def excursion_limits(signal, breaths, setup_span, reference_span):
    """Find the largest possible rises and falls within the same reference cycles."""
    rises, falls = [], []
    for start, stop, volume in breaths:
        rise, fall = (np.max(volume) - volume[[0, -1]]) / reference_span
        if min(rise, fall) < MIN_SPAN_FRACTION:
            continue
        available = np.ptp(signal[start:stop]) / setup_span
        rises.append(available / rise)
        falls.append(available / fall)
    return median_or_none(rises), median_or_none(falls)


def score_wearer(trials):
    paths = {
        style: CHEST_WEIGHT * chest + (1 - CHEST_WEIGHT) * waist
        for style, (_, chest, waist, _) in trials.items()
    }
    time, _, _, normal_breaths = trials["norm"]
    initial = time < SETUP_S
    neutral = np.median(paths["norm"][initial])
    paths = {style: values - neutral for style, values in paths.items()}
    setup = paths["norm"][initial]
    drive = setup_drive(setup, (2, 3, 4), 20, -2.5)
    if drive is None:
        return None
    ranges = range_result(drive, motion_limits(setup, paths.values()))
    reference_setup = [
        region for _, end, region in normal_breaths if time[end] <= SETUP_S
    ]
    if not (ranges["visible_setup"] and ranges["full_range"] and reference_setup):
        return None
    reference_span = robust_span(np.concatenate(reference_setup))
    observations = {style: readouts(drive, tape) for style, tape in paths.items()}
    scores = {}
    for stage in STAGES:
        scale_stage = "180 ms" if stage.endswith("lead") else stage
        early = observations["norm"][scale_stage][initial]
        scale = robust_span(early[np.isfinite(early)])
        centered_scale, setup_cycles = cycle_setup_scale(time[initial], early)
        if min(reference_span, scale, centered_scale) <= 1e-10:
            return None
        scores[stage] = {
            "scale_ratio": scale / centered_scale,
            "setup_cycles": setup_cycles,
            "styles": {},
        }
        for style, (stamp, _, _, breaths) in trials.items():
            hold_out = SETUP_S if style == "norm" else 0.36
            cycles = [row for row in breaths if stamp[row[0]] >= hold_out]
            signal = observations[style][stage]
            scores[stage]["styles"][style] = {
                **score_breaths(stamp, signal, cycles, scale, reference_span),
                "upper_gains": excursion_limits(signal, cycles, scale, reference_span),
            }
    return scores


def summarize(wearers):
    output = {}
    for stage in STAGES:
        rows = [wearer[stage] for wearer in wearers]
        report = {
            "setup_multiplier": median_or_none([r["scale_ratio"] for r in rows]),
            "cycle_setup_qualified": sum(
                r["setup_cycles"] >= MIN_SETUP_CYCLES for r in rows
            ),
        }
        gain_rows = [
            [
                b[gain]
                for b in r["styles"].values()
                for gain in ("rise_gain", "fall_gain")
            ]
            for r in rows
        ]
        complete_gains = [g for g in gain_rows if all(v is not None for v in g)]
        report["one_gain_eligible"] = len(complete_gains)
        report["one_gain_possible"] = sum(
            shared_multiplier_possible(g) for g in complete_gains
        )
        for style in ("norm", "deep", "pant"):
            breaths = [r["styles"][style] for r in rows]
            report[style] = {
                metric: median_or_none(
                    [b[metric] for b in breaths if b[metric] is not None]
                )
                for metric in (
                    "median_r",
                    "rise_gain",
                    "fall_gain",
                    "peak_phase_locking",
                )
            }
            report[style]["wearers_scored"] = sum(
                b["scored_breaths"] > 0 for b in breaths
            )
            for i, gain in enumerate(("rise_gain", "fall_gain")):
                report[style][gain + "_cycle_setup"] = median_or_none(
                    [
                        b[gain] * r["scale_ratio"]
                        for r, b in zip(rows, breaths, strict=True)
                        if b[gain] is not None
                    ]
                )
                report[style][gain + "_upper"] = median_or_none(
                    [
                        b["upper_gains"][i]
                        for b in breaths
                        if b["upper_gains"][i] is not None
                    ]
                )
        output[stage] = report
    return output


def run(directory):
    wearers = []
    for person, trials in load_trials(directory):
        if person % 3:
            scored = score_wearer(trials)
            if scored is not None:
                wearers.append(scored)
    return {"wearers": len(wearers), "stages": summarize(wearers)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    print(json.dumps(run(cli.parse_args().archive), indent=2, allow_nan=False))
