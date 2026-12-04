# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay the live anchor tracker using paced setup proxies in the two pilots."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_polar_correlation import balanced, load_trials
from benchmark_volitional_feedback import OUTCOMES, ROOT, pilot_inputs, vernier_scores
from polar_voluntary_tracker import CausalReadout, ThreeLevelCalibration
from threadpoolctl import threadpool_limits

SETTINGS = tuple(product((0.25, 0.75, 1.25), (0.12, 0.35)))


def proxy_anchors(packet, xyz_packets, setup_start, delay):
    """Use only the first 20 s of existing paced instructions as a proxy for the anchor capture."""
    relative = packet - setup_start
    setup = (relative >= 0) & (relative < 20)
    cue = np.sin(2 * np.pi * 0.1 * (relative[setup] - delay))
    samples = xyz_packets[setup]
    return ThreeLevelCalibration.fit(
        samples[cue < -0.75].reshape(-1, 3),
        samples[np.abs(cue) < 0.3].reshape(-1, 3),
        samples[cue > 0.75].reshape(-1, 3),
    )


def stream_replay(reader, packet, stamps, axes, clock, calibration_end):
    wave = np.full(len(clock), np.nan)
    first = np.searchsorted(clock, calibration_end)
    packet_index = np.searchsorted(packet, calibration_end - 0.75)
    for i in range(first, len(clock)):
        now = clock[i]
        while packet_index < len(packet) and packet[packet_index] <= now:
            reader.observe(
                packet[packet_index], stamps[packet_index], axes[packet_index]
            )
            packet_index += 1
        emitted = reader.step(now)
        if emitted is not None:
            wave[i] = emitted
    return wave


def report(data, replay):
    trials = load_trials(replay)
    outcomes = {setting: [] for setting in SETTINGS}
    failures = {setting: {} for setting in SETTINGS}
    for inputs, scored in pilot_inputs(data, trials, with_raw=True):
        packet, _, _, windows, clock, _, (stamps, xyz, rate) = inputs
        stamps = stamps.reshape(len(packet), -1)
        axes = xyz.reshape(len(packet), -1, 3)
        setup_start = windows[0][-2]
        pilot = scored[0][0].pilot
        for delay, smoothing in SETTINGS:
            setting = delay, smoothing
            try:
                calibration = proxy_anchors(packet, axes, setup_start, delay)
            except ValueError as error:
                failures[setting][pilot] = str(error)
                continue
            reader = CausalReadout(calibration, rate, smoothing_s=smoothing)
            emitted = stream_replay(
                reader, packet, stamps, axes, clock, setup_start + 20
            )
            for trial, indices in scored:
                estimates = emitted[indices, None]
                if not np.isfinite(estimates).all():
                    raise ValueError(
                        "No complete output on the shared pilot scoring interval"
                    )
                measure = vernier_scores(
                    trial.references[trial.score_span, 1], estimates
                )[0]
                outcomes[setting].append((trial, measure))
    result = {}
    for setting, data_rows in outcomes.items():
        result[str(setting)] = {"setup_failures": failures[setting]}
        if failures[setting]:
            continue
        observed, measures = zip(*data_rows, strict=True)
        matrix = np.asarray(measures)
        for name, indices in (
            ("development", [i for i, t in enumerate(observed) if t.repeat <= 4]),
            ("reserved", [i for i, t in enumerate(observed) if t.repeat >= 5]),
        ):
            result[str(setting)][name] = {
                "trials": len(indices),
                "scores": dict(
                    zip(
                        OUTCOMES,
                        balanced(matrix, observed, indices).tolist(),
                        strict=True,
                    )
                ),
            }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
