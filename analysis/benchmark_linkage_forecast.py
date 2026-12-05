# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///
"""Compare local packet forecasts at 10 and 50 output updates per second."""

import argparse
import json
from functools import lru_cache, partial
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
from benchmark_circumference_linkage import score_breaths
from benchmark_linkage_packets import (
    NS,
    READOUTS,
    SOURCE_HZ,
    box_scenario,
    depth_trials,
    gravity,
    independent_reference,
    packet_outputs,
    simulated_packets,
)
from check_polar_linkage import level_to_mm
from polar_packet_readout import MAX_AGE_S

RATE = 200
COUNT = 36
PHASES = (0, 12, 24)
UPDATES = (10, 50)
CONTROLS = ("live lead", "short lead")
FIT_WINDOWS_MS = (40, 60, 90, 120, 180)
NORMAL_R_MARGIN = 0.01
GAIN_ERROR_MARGIN = 0.15


class Recipe(NamedTuple):
    update_hz: int
    window_ms: int
    degree: int
    midpoint: bool
    limit: float

    @property
    def label(self):
        order = "linear" if self.degree == 1 else "quadratic"
        target = "midpoint" if self.midpoint else "tick"
        return f"{self.window_ms} ms {order}, {target}, {self.limit:g} limit"


SETTINGS = tuple(
    Recipe(*row)
    for row in product(UPDATES, FIT_WINDOWS_MS, (1, 2), (False, True), (0.25, 0.50))
)


@lru_cache(maxsize=None)
def polynomial_basis(size, degree):
    basis = np.vander(np.linspace(-1, 0, size), degree + 1, increasing=True)
    return np.linalg.pinv(basis)


def local_forecast(
    levels,
    arrivals,
    ticks,
    *,
    rate,
    window_ms,
    degree,
    advance_s=0,
    limit=0.25,
    base_level=None,
):
    """Fit past samples only and bound the added change around the last level."""
    if len(arrivals) < 2:
        return np.full(len(ticks), np.nan)
    latest = np.searchsorted(arrivals, ticks, side="right") - 1
    safe = np.maximum(latest, 0)
    age = ticks - arrivals[safe]
    samples = round(window_ms * rate / 1000)
    span = (samples - 1) / rate
    endpoint = levels[:, -1]
    coefficients = (levels[:, -samples:] - endpoint[:, None]) @ polynomial_basis(
        samples, degree
    ).T
    weights = np.vander((age + advance_s) / span, degree + 1, increasing=True)
    predicted = endpoint[safe] + np.sum(coefficients[safe] * weights, axis=1)
    base = (
        levels[:, -round(0.030 * rate) :].mean(axis=1)
        if base_level is None
        else base_level
    )
    corrected = base[safe] + np.clip(predicted - base[safe], -limit, limit)
    return np.where((latest > 0) & (age <= MAX_AGE_S), corrected, np.nan)


def estimates(travel, anchors, phase, settings, *, noise_mg=0):
    calibration, stamps, packets = simulated_packets(
        travel, anchors, RATE, COUNT, phase, noise_mg=noise_mg
    )
    arrivals = stamps / NS
    levels = calibration.levels(packets)
    base = calibration.levels(packets[:, -6:].mean(axis=1))
    for hz in UPDATES:
        ticks, tracked = packet_outputs(
            travel, anchors, RATE, COUNT, phase, noise_mg=noise_mg, update_hz=hz
        )
        for control in CONTROLS:
            yield (hz, control), ticks, tracked[:, READOUTS.index(control)]
        for recipe in settings:
            if recipe.update_hz == hz:
                yield (
                    (hz, recipe.label),
                    ticks,
                    local_forecast(
                        levels,
                        arrivals,
                        ticks,
                        rate=RATE,
                        window_ms=recipe.window_ms,
                        degree=recipe.degree,
                        advance_s=0.5 / hz if recipe.midpoint else 0,
                        limit=recipe.limit,
                        base_level=base,
                    ),
                )
        fresh_indices = np.arange(0, len(travel), SOURCE_HZ // hz)
        if not noise_mg:
            # Diagnostic with immediate current position at each display update.
            unbatched = calibration.levels(np.rint(gravity(travel[fresh_indices])))
            yield (hz, "unbatched control"), ticks, unbatched


def compare(time, travel, drive, anchors, references, *, settings):
    output = {}
    scale = np.ptp(drive.distance(anchors))
    for phase in PHASES:
        for (hz, label), _, reading in estimates(travel, anchors, phase, settings):
            scores = output.setdefault((f"{hz} Hz", label), {})
            mm = level_to_mm(reading, anchors)
            trace = drive.distance(np.repeat(mm, SOURCE_HZ // hz)[: len(time)])
            for ref, (breaths, reference_scale) in references.items():
                score = score_breaths(time, trace, breaths, scale, reference_scale)
                scores.setdefault(ref, []).append(score)
    return output


def select(development, hz):
    def scores(recipe, style):
        letter = f"{recipe.update_hz} Hz {recipe.label}"
        return development[style][letter]

    def ordinary_breathing(recipe):
        for style in ("norm", "deep"):
            base = development[style]["10 Hz live lead"]
            measured = scores(recipe, style)
            if measured["median_r"] < base["median_r"] - NORMAL_R_MARGIN:
                return False
            for key in ("rise_gain", "fall_gain"):
                if abs(measured[key] - 1) > abs(base[key] - 1) + GAIN_ERROR_MARGIN:
                    return False
        return True

    candidates = [r for r in SETTINGS if r.update_hz == hz and ordinary_breathing(r)]
    if not candidates:
        return None
    return max(candidates, key=lambda recipe: scores(recipe, "pant")["median_r"])


def check_box(settings):
    source, wanted, travel, holds, anchors = box_scenario()
    errors = {}
    for phase in PHASES:
        for (hz, label), ticks, levels in estimates(
            travel, anchors, phase, settings, noise_mg=1
        ):
            positions = level_to_mm(levels, anchors)
            for start, stop in holds:
                expected = np.interp((start + stop) / 2, source, wanted)
                first = positions[(ticks >= start) & (ticks < start + 1)]
                settled = positions[(ticks >= start + 1) & (ticks < start + 1.5)]
                last = positions[(ticks >= stop - 1) & (ticks < stop)]
                group = errors.setdefault(f"{hz} Hz {label}", [0, 0, 0])
                trial = (
                    np.quantile(abs(first - expected), 0.95),
                    np.quantile(abs(last - expected), 0.95),
                    abs(np.median(last) - np.median(settled)),
                )
                errors[f"{hz} Hz {label}"] = np.maximum(group, trial).tolist()
    return {
        key: dict(
            zip(("entry_p95_mm", "final_p95_mm", "drift_mm"), values, strict=True)
        )
        for key, values in errors.items()
    }


def run(depth_archive, transfer_archive):
    development = depth_trials(
        depth_archive,
        cohort="development",
        compare_method=partial(compare, settings=SETTINGS),
    )
    selected = tuple(
        recipe
        for hz in UPDATES
        if (recipe := select(development["scores"], hz)) is not None
    )
    method = partial(compare, settings=selected)
    return {
        "selected": [recipe._asdict() for recipe in selected],
        "development": development,
        "held_out": depth_trials(depth_archive, compare_method=method),
        "independent_reference": independent_reference(
            transfer_archive, compare_method=method
        ),
        "box": check_box(selected),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("depth_archive", type=Path)
    cli.add_argument("transfer_archive", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            run(args.depth_archive, args.transfer_archive), indent=2, allow_nan=False
        )
    )
