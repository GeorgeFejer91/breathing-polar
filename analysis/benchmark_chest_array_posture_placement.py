# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare single chest placements under the same modeled torso rotations."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from benchmark_chest_array import (
    DEVELOPMENT,
    FAST_DELIVERY,
    LOWER_MIDLINE,
    RESERVED,
    SOURCE_EXCLUSIONS,
    WINDOW,
    XIPHOID,
    fixed_scale,
    load_recording,
    site,
)
from benchmark_lower_site_posture_budget import (
    apply_case,
    fit_array_site_scale,
    shifted,
    waveform,
)
from polar_signal_processing import ema
from threadpoolctl import threadpool_limits

TILT_DEG = 0.25
ARRAY_AXES = {"rotation about X": np.eye(3)[0], "rotation about Y": np.eye(3)[1]}
NEARBY = (XIPHOID, LOWER_MIDLINE - 1, LOWER_MIDLINE, LOWER_MIDLINE + 1)


def expected_hold_error(model):
    """Rank nearby positions using the fitted Polar scale and known test rotations."""
    heights = np.array([-0.35, 1.35])
    angle = (heights - 0.5) * (model.high_angle - model.low_angle)
    vectors = np.cos(angle)[:, None] * np.asarray(model.center) + np.sin(angle)[
        :, None
    ] * np.asarray(model.tangent)
    return max(
        float(
            np.max(
                np.abs(model.levels(shifted(vectors, axis, sign * TILT_DEG)) - heights)
            )
        )
        for axis in ARRAY_AXES.values()
        for sign in (-1, 1)
    )


def choose_setup_site(models):
    candidates = [i for i in NEARBY if i in models]
    return (
        min(
            candidates,
            key=lambda i: (expected_hold_error(models[i]), i != LOWER_MIDLINE),
        )
        if candidates
        else None
    )


def choose_fixed_site(scores):
    lower = scores[LOWER_MIDLINE]
    return max(
        (
            i
            for i, row in scores.items()
            if row["wearers"] == lower["wearers"]
            and row["joint_passes"] >= lower["joint_passes"]
        ),
        key=lambda i: (scores[i]["worst_axis_r"], i == LOWER_MIDLINE),
    )


def prepare_sites(folder, subject):
    time, held, reference, (stamps, packet) = load_recording(
        folder / f"sub{subject}.mat"
    )[FAST_DELIVERY]
    setup = (time >= WINDOW[0]) & (time < WINDOW[1])
    smoothed = ema(held, 0.12)[setup]
    reference, _ = fixed_scale(reference, setup)
    rows = {}
    for location in range(held.shape[1]):
        try:
            model = fit_array_site_scale(smoothed[:, location])
        except ValueError:
            continue
        rows[location] = model, time, reference + 0.5, stamps, packet[:, location]
    return rows


def score_placements(rows):
    if not rows:
        return {"wearers": 0}
    neutral = apply_case(rows, 0, 0.0)
    axes = {
        label: apply_case(rows, 0, TILT_DEG, axis=axis)
        for label, axis in ARRAY_AXES.items()
    }
    return {
        "wearers": len(rows),
        "neutral": neutral,
        "axes": axes,
        "worst_axis_r": min(case["signed_r"] for case in axes.values()),
        "joint_passes": sum(case["joint_passes"] for case in axes.values()),
        "joint_cases": sum(case["hold_cases"] for case in axes.values()),
    }


def report(folder):
    people = {
        i: prepare_sites(folder, i)
        for i in (*DEVELOPMENT, *RESERVED, *SOURCE_EXCLUSIONS)
    }
    for position in range(16):
        readings = []
        for identity in DEVELOPMENT:
            if position not in people[identity]:
                continue
            model, time, reference, stamps, packets = people[identity][position]
            use = (time >= WINDOW[1]) & (time < time[-1] - 1)
            readings.append(
                np.corrcoef(
                    reference[use], waveform(model, time, stamps, packets)[use]
                )[0, 1]
            )
        if not readings:
            for rows in people.values():
                rows.pop(position, None)
            continue
        sign = np.copysign(1, np.median(readings))
        for rows in people.values():
            if position in rows:
                model, *data = rows[position]
                rows[position] = (
                    replace(model, tangent=tuple(sign * np.asarray(model.tangent))),
                    *data,
                )

    def fixed(subjects, position):
        return [people[i][position] for i in subjects if position in people[i]]

    development = {i: score_placements(fixed(DEVELOPMENT, i)) for i in range(16)}
    selected = choose_fixed_site(development)
    results = {
        "selected_on_development": site(selected),
        "development_sites": {site(i): row for i, row in development.items()},
    }
    for group, subjects in (
        ("reserved", RESERVED),
        ("including_source_quality_exclusions", (*RESERVED, *SOURCE_EXCLUSIONS)),
    ):
        choices = {
            i: choose_setup_site({k: row[0] for k, row in people[i].items()})
            for i in subjects
        }
        nearby = {k: score_placements(fixed(subjects, k)) for k in NEARBY}
        cases = {
            "xiphoid": nearby[XIPHOID],
            "lower_midline": nearby[LOWER_MIDLINE],
            "development_selection": nearby[selected]
            if selected in nearby
            else score_placements(fixed(subjects, selected)),
            "setup_only_selection": score_placements(
                [people[i][k] for i, k in choices.items() if k is not None]
            ),
        }
        results[group] = {
            **cases,
            "nearby_fixed_sites": {site(i): row for i, row in nearby.items()},
            "setup_only_sites": [
                site(k) if k is not None else None for k in choices.values()
            ],
            "scheduled_wearers": len(subjects),
        }
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "directory", type=Path, help="directory with the original Munck v2 MAT files"
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.directory), indent=2, allow_nan=False))
