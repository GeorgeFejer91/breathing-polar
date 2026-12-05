# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///

"""Test whether a short, motion-only forecast can recover measured packet lag."""

import argparse
import json
from functools import partial
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
from benchmark_linkage_ble import (
    RATE,
    captures,
    compare,
    outputs,
    score_holds,
    summarize_coverage,
)
from benchmark_linkage_forecast import polynomial_basis
from benchmark_linkage_packets import depth_trials, independent_reference
from polar_packet_readout import LIMIT, Packet, PacketCadence

UPDATE_HZ = 50
HORIZON_S = 0.24
DEVELOPMENT_R_MARGIN = 0.01
DEVELOPMENT_PHASE_MARGIN = 0.03
DEVELOPMENT_GAIN_MARGIN = 0.08


class Forecast(NamedTuple):
    window_ms: int
    order: str
    delayed: bool

    @property
    def label(self):
        delay = "with receipt delay" if self.delayed else "from receipt"
        return f"{self.window_ms} ms {self.order} {delay}"


RECIPES = tuple(
    Forecast(*row)
    for row in product((60, 90, 120), ("linear", "braking"), (False, True))
)


def receipt_age(stamps, received, packets, clock, *, rate=RATE):
    """Estimate transport delay with the same causal clock as the live tracker."""
    cadence = PacketCadence(rate)
    extra = np.empty(len(received))
    for i, (stamp, arrival, xyz) in enumerate(
        zip(stamps, received, packets, strict=True)
    ):
        cadence.check(Packet(int(stamp), arrival, xyz))
        extra[i] = cadence.excess_delay
    latest = np.maximum(0, np.searchsorted(received, clock, side="right") - 1)
    return latest, clock - received[latest], extra[latest]


def predict(levels, base, latest, age, forecast, *, rate=RATE):
    """Forecast recent measured motion while guarding stationary levels and turns."""
    n = round(forecast.window_ms * rate / 1000)
    span = (n - 1) / rate
    degree = 1 if forecast.order == "linear" else 2
    endpoint = levels[:, -1]
    coefficients = (levels[:, -n:] - endpoint[:, None]) @ polynomial_basis(n, degree).T
    slope = coefficients[:, 1]
    block = round(0.015 * rate)
    offsets = np.diff(
        levels[:, -3 * block :].reshape(-1, 3, block).mean(axis=-1), axis=1
    )
    moving = (offsets[:, 0] * slope > 0) & (offsets[:, 1] * slope > 0)
    horizon = np.clip(age, 0, HORIZON_S) / span
    change = slope[latest] * horizon
    if degree == 2:
        bend = coefficients[:, 2]
        # If the fitted motion is slowing, the earliest estimated turning point
        # bounds extrapolation until a newly measured packet confirms a reversal.
        brakes = slope * bend < 0
        turn = np.full(len(levels), np.inf)
        np.divide(-slope, 2 * bend, out=turn, where=brakes)
        horizon = np.minimum(horizon, turn[latest])
        change = (slope[latest] + bend[latest] * horizon) * horizon
    fit_now = endpoint[latest] + coefficients[latest, 0] + change
    correction = np.clip(fit_now - base[latest], -LIMIT, LIMIT)
    return base[latest] + np.where(moving[latest], correction, 0.0)


def extra_readouts(
    calibration, stamps, received, xyz, clock, short, *, forecasts, rate=RATE
):
    latest, elapsed, extra = receipt_age(stamps, received, xyz, clock, rate=rate)
    levels = calibration.levels(xyz)
    base = calibration.levels(xyz[:, -round(0.03 * rate) :].mean(axis=1))
    readouts = {}
    for recipe in forecasts:
        age = elapsed + extra if recipe.delayed else elapsed
        reading = predict(levels, base, latest, age, recipe, rate=rate)
        readouts[recipe.label] = np.where(np.isfinite(short), reading, np.nan)
    return readouts


def output_method(forecasts):
    return partial(
        outputs,
        updates=(UPDATE_HZ,),
        extra_readouts=partial(extra_readouts, forecasts=forecasts),
    )


def scoring(traces, forecasts):
    return {
        "compare_method": partial(
            compare, traces=traces, output_method=output_method(forecasts)
        ),
        "summarize_method": summarize_coverage,
    }


def choose(development, holds):
    prefix = f"quiet, {UPDATE_HZ} Hz "
    short = prefix + "short lead"
    baseline = holds[short]
    eligible = []
    for recipe in RECIPES:
        label = prefix + recipe.label
        level = holds[label]
        if (
            level["complete_and_recent"] < baseline["complete_and_recent"]
            or level["final_p95_mm"] > baseline["final_p95_mm"]
            or level["drift_mm"] > baseline["drift_mm"]
        ):
            continue
        for style in ("norm", "deep"):
            controls, method = development[style][short], development[style][label]
            if (
                method["median_r"] < controls["median_r"] - DEVELOPMENT_R_MARGIN
                or method["peak_phase_locking"]
                < controls["peak_phase_locking"] - DEVELOPMENT_PHASE_MARGIN
                or any(
                    abs(method[key] - 1)
                    > abs(controls[key] - 1) + DEVELOPMENT_GAIN_MARGIN
                    for key in ("rise_gain", "fall_gain")
                )
            ):
                break
        else:
            eligible.append(recipe)
    choices = []
    for delayed in (False, True):
        candidates = [r for r in eligible if r.delayed == delayed]
        if candidates:
            choices.append(
                max(
                    candidates,
                    key=lambda r: development["pant"][prefix + r.label]["median_r"],
                )
            )
    return tuple(choices)


def run(chamber, depth, transfer):
    traces, _ = captures(chamber)
    quiet = {"quiet": traces["quiet"]}
    development = depth_trials(depth, cohort="development", **scoring(quiet, RECIPES))
    holds = score_holds(quiet, output_method=output_method(RECIPES))
    selected = choose(development["scores"], holds)
    return {
        "selected": [r.label for r in selected],
        "development": development,
        "held_out": depth_trials(depth, **scoring(traces, selected)),
        "independent_reference": independent_reference(
            transfer, **scoring(traces, selected)
        ),
        "box": score_holds(traces, output_method=output_method(selected)),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("chamber", type=Path)
    cli.add_argument("depth", type=Path)
    cli.add_argument("transfer", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            run(args.chamber, args.depth, args.transfer), indent=2, allow_nan=False
        )
    )
