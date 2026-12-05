# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay recorded Polar packets at two output rates against concurrent Vernier."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import (
    BASE,
    choose,
    read_pilots,
    summarize,
    uncued_pace,
)
from benchmark_linkage_delay_forecast import Forecast, extra_readouts
from benchmark_linkage_forecast import local_forecast
from benchmark_linkage_packets import NS, READOUTS, replay_packets
from benchmark_packet_coupling import levels as vibration_levels
from benchmark_paired_deviations import evaluate
from benchmark_volitional_feedback import OUTCOMES
from polar_stage_centers import packet_static_level
from polar_vibration import REPLAY_RECIPE
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from threadpoolctl import threadpool_limits

RATES = (10, 50)
FORECASTS = ((60, 1), (90, 1), (180, 1), (180, 2), (360, 1), (360, 2))
BLENDS = (0.25, 0.5)
LABELS = (
    *READOUTS,
    *(f"{ms} ms {'line' if degree == 1 else 'quadratic'}" for ms, degree in FORECASTS),
    *(f"vibration plus {fraction:g} of short lead" for fraction in BLENDS),
)
VIBRATION = "vibration-corrected tilt"
NAMES = (BASE, VIBRATION, *(f"{rate} Hz {label}" for rate in RATES for label in LABELS))
ARRIVAL_FORECASTS = (Forecast(120, "linear", False), Forecast(120, "linear", True))
ARRIVAL_BLEND = "vibration plus quarter of arrival-delay forecast"


class PilotCalibration:
    def __init__(self, tracker):
        self.tracker = tracker

    def levels(self, xyz_mg):
        return packet_static_level(self.tracker, xyz_mg / 1000)

    level = levels


def native_packets(streams, timeline, tracker):
    stamps, xyz, rate = streams["Accelerometer"]
    receipts = stamps[PACKET_SAMPLES - 1 :: PACKET_SAMPLES]
    np.testing.assert_array_equal(receipts, timeline.packet)
    if rate != 100 or xyz.shape != (len(receipts) * PACKET_SAMPLES, 3):
        raise ValueError("Expected the two pilots' complete 100 Hz H10 packets")
    # The historical export omits the native PMD endpoint clock. Use the
    # nominal device interval and keep the reconstructed receipt proxy.
    endpoints = np.arange(1, len(receipts) + 1) * (PACKET_SAMPLES * NS // int(rate))
    packets = xyz.reshape(-1, PACKET_SAMPLES, 3)
    return PilotCalibration(tracker), rate, endpoints, receipts, packets


def build_levels(
    streams, timeline, parent, tracker, settings, *, aligned, forecasts=()
):
    calibration, rate, endpoints, receipts, packets = native_packets(
        streams, timeline, tracker
    )
    heights = calibration.levels(packets)
    base = calibration.levels(packets[:, -3:].mean(axis=1))
    clock = timeline.clock
    gain = settings["gain"]
    vibration = vibration_levels(
        timeline,
        streams,
        parent,
        settings,
        tilt_training=True,
        recipe=REPLAY_RECIPE,
    )
    result = [vibration]
    for hz in RATES:
        interval = 1000 // hz
        phase = 0 if aligned else interval // 2
        ticks = clock[0] + np.arange(phase, 100 * len(clock), interval) / 1000
        live = replay_packets(calibration, rate, endpoints, receipts, packets, ticks)
        fitted = [
            local_forecast(
                heights,
                receipts,
                ticks,
                rate=rate,
                window_ms=ms,
                degree=degree,
                base_level=base,
            )
            for ms, degree in FORECASTS
        ]
        emitted = np.column_stack((live, *fitted))
        latest = np.searchsorted(ticks, clock, side="right") - 1
        previous = emitted[np.maximum(latest, 0)]
        previous[(latest < 0) | ~np.isfinite(parent)] = np.nan
        scaled = gain * previous
        lead = (
            scaled[:, READOUTS.index("short lead")]
            - scaled[:, READOUTS.index("last 30 ms")]
        )
        result.append(
            np.column_stack((scaled, *(vibration[:, 1] + w * lead for w in BLENDS)))
        )
        if hz == 50 and forecasts:
            extra = extra_readouts(
                calibration,
                endpoints,
                receipts,
                packets,
                ticks,
                live[:, READOUTS.index("short lead")],
                forecasts=forecasts,
                rate=rate,
            )
            newest = np.column_stack(list(extra.values()))[np.maximum(latest, 0)]
            newest[(latest < 0) | ~np.isfinite(parent)] = np.nan
            scaled_extra = gain * newest
            result.append(scaled_extra)
            if ARRIVAL_FORECASTS[-1] in forecasts:
                arrival = forecasts.index(ARRIVAL_FORECASTS[-1])
                correction = (
                    scaled_extra[:, arrival] - scaled[:, READOUTS.index("last 30 ms")]
                )
                result.append(vibration[:, 1] + 0.25 * correction)
    return np.column_stack(result)


def report(data, replay, *, aligned=False, forecasts=()):
    trials, estimates = [], {}
    names = (*NAMES, *(f"50 Hz {f.label}" for f in forecasts))
    if ARRIVAL_FORECASTS[-1] in forecasts:
        names = (*names, ARRIVAL_BLEND)

    def build(streams, timeline, parent, tracker, settings):
        return build_levels(
            streams,
            timeline,
            parent,
            tracker,
            settings,
            aligned=aligned,
            forecasts=forecasts,
        )

    def observe(trial, _indices, _reference, wave):
        if trial.repeat >= 5:
            full = np.full((len(trial.elapsed_ms), len(names)), np.nan)
            full[trial.score_span] = wave
            trials.append(trial)
            estimates[trial.pilot, trial.number] = full

    pilots = read_pilots(data, replay, build, chronological=True, observe_trial=observe)
    development, _ = summarize(pilots, development=True, names=names)
    selected, eligible = choose(development, names=names)
    reserved, rests = summarize(pilots, development=False, names=names)
    paired = evaluate(trials, estimates, names)["balanced"]
    trial_r = np.stack(
        [
            scores[:, OUTCOMES.index("r")]
            for paced, _ in pilots
            for repeat, scores in paced
            if repeat >= 5
        ]
    )
    for i, name in enumerate(names):
        reserved[name]["uncued_pace"] = uncued_pace(rests, i)
        reserved[name]["repeat_difference_r"] = paired["methods"][name]["delta_r"]
        reserved[name]["trials_at_r_0_90"] = int(np.sum(trial_r[:, i] >= 0.90))
    return {
        "output_grid": "synchronized"
        if aligned
        else "half a tick from the scoring grid",
        "native_rate_hz": 100,
        "samples_per_packet": PACKET_SAMPLES,
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": len(trials),
        "repeat_difference_pairs": paired["pairs"],
        "selection": selected,
        "eligible": eligible,
        "development": development,
        "reserved": reserved,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--aligned", action="store_true", help="align the two output grids to scoring"
    )
    cli.add_argument(
        "--arrival-forecast",
        action="store_true",
        help="evaluate the two frozen fits using the reconstructed pilot packet clock",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(
                    args.data,
                    args.replay,
                    aligned=args.aligned,
                    forecasts=ARRIVAL_FORECASTS if args.arrival_forecast else (),
                ),
                indent=2,
                allow_nan=False,
            )
        )
