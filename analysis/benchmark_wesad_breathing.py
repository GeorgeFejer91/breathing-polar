# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Transfer frozen tilt and packet lead to the WESAD chest device during guided breathing."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from benchmark_chest_array import (
    SCORE_NAMES,
    block_means,
    fixed_scale,
    growth_scores,
    polar_rate_grid,
    timing_adjustments,
)
from benchmark_polar_only import unit
from polar_signal_processing import HZ, ema
from reconstruct_pilot_feedback import PACKET_SAMPLES
from threadpoolctl import threadpool_limits

SOURCE_HZ = 700
DEVELOPMENT = (2, 3, 4, 5)
RESERVED = (6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17)
CANDIDATES = tuple("XYZ") + tuple(f"about {axis}" for axis in "XYZ")
CONDITIONS = ("baseline", "seated guided", "seated guided using baseline setup")


def minute_seconds(token):
    """Bound ambiguously printed M.s times by the two possible M.ss readings."""
    whole, _, digits = token.partition(".")
    if len(digits) > 2 or not (
        whole.isdecimal() and (not digits or digits.isdecimal())
    ):
        raise ValueError(f"Invalid protocol time {token!r}")
    seconds = [int(digits.ljust(2, "0")), int(digits.zfill(2))]
    valid = [60 * int(whole) + value for value in seconds if value < 60]
    if not valid:
        raise ValueError(f"Invalid protocol time {token!r}")
    return min(valid), max(valid)


def protocol_blocks(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=";")
        _, order, start, end = [next(reader) for _ in range(4)]
    blocks = {}
    for label, first, last in zip(order[1:], start[1:], end[1:]):
        if label in ("Base", "Medi 1", "Medi 2"):
            lo, hi = minute_seconds(first)[1], minute_seconds(last)[0]
            if hi - lo < 120 or label in blocks:
                raise ValueError(f"Invalid {label} interval in {path.name}")
            blocks[label] = (lo, hi)
    if set(blocks) != {"Base", "Medi 1", "Medi 2"}:
        raise ValueError(f"Missing conditions in {path.name}")
    baseline = blocks.pop("Base")
    guided = sorted(blocks.values())
    if not (baseline[1] < guided[0][0] and guided[0][1] < guided[1][0]):
        raise ValueError("Expected distinct baseline and guided intervals")
    return baseline, guided


def load_stream(path):
    with path.open("rb") as stream:
        stream.readline()
        (device,) = json.loads(stream.readline().removeprefix(b"# ")).values()
        sensors = device["sensor"]
        if (
            device["sampling rate"] != SOURCE_HZ
            or sensors.count("XYZ") != 3
            or sensors.count("RESPIRATION") != 1
        ):
            raise ValueError(f"Unexpected RespiBAN channels in {path.name}")
        analog = [2 + i for i, sensor in enumerate(sensors) if sensor == "XYZ"]
        table = np.loadtxt(
            stream,
            dtype=np.int32,
            usecols=(0, *analog, 2 + sensors.index("RESPIRATION")),
        )
    if table[0, 0] != 0 or np.any(np.diff(table[:, 0]) != 1):
        raise ValueError(f"Unexpected sample counter gap in {path.name}")
    source = table[:, 1:4]
    # The source documentation puts -1 g at ADC 28000 and +1 g at 38000.
    xyz_mg = (source.astype(float) - 33000.0) / 5.0
    reference = block_means(table[:, 4], SOURCE_HZ // HZ)
    clock = (np.arange(1, len(reference) + 1) * (SOURCE_HZ // HZ) - 1) / SOURCE_HZ
    ticks, held, packets = polar_rate_grid(
        xyz_mg, SOURCE_HZ, clock, packet_samples=PACKET_SAMPLES, quantized=True
    )
    return ticks, held, packets, reference[clock >= ticks[0]]


def sensor_estimates(clock, held, packets, setup):
    """Fit the gravity center and fixed span on chest acceleration alone."""
    orientation = unit(ema(held, 0.12))
    center = unit(np.median(orientation[setup], axis=0))
    tangents = unit(np.eye(3) - center[:, None] * center[None, :])
    # A rotation of the housing around a fixed axis can tip it past upright.
    # Measure that rotation within the plane perpendicular to its axis.
    radial = unit(center[None, :] - np.diag(center))
    circular = np.cross(np.eye(3), radial)

    def angles(directions):
        return np.column_stack(
            (
                np.arctan2(directions @ tangents.T, (directions @ center)[:, None]),
                np.arctan2(directions @ circular.T, directions @ radial.T),
            )
        )

    base, span = fixed_scale(angles(orientation), setup)
    stamps, values = packets
    observed = angles(unit(values)) / span
    lead = next(
        correction
        for setting, correction in timing_adjustments(clock, stamps, observed)
        if setting == (3, 0.2, 0.25)
    )
    predictions = np.stack((base, base + lead), axis=2)
    predictions[clock <= clock[setup][-1]] = np.nan
    return predictions, np.rad2deg(span)


def setup_window(clock, block):
    return (clock >= block[0] + 5) & (clock < block[0] + 35)


def subject_data(folder, subject):
    folder = (
        folder
        if (folder / f"S{subject}_quest.csv").exists()
        else folder / f"S{subject}"
    )
    baseline, guided = protocol_blocks(folder / f"S{subject}_quest.csv")
    clock, held, packets, belt = load_stream(folder / f"S{subject}_respiban.txt")
    if clock[-1] < guided[-1][1] - 1 / HZ:
        raise ValueError(f"Recording S{subject} ends before the scheduled trials")
    output = {key: [] for key in CONDITIONS}
    for setup_block, baseline_setup in ((baseline, True), (guided[0], False)):
        setup = setup_window(clock, setup_block)
        estimates, spans = sensor_estimates(clock, held, packets, setup)
        reference, _ = fixed_scale(belt, setup)
        blocks = ([baseline] if baseline_setup else []) + guided
        for block in blocks:
            # Exclude setup and score the same guided rows for both calibration choices.
            begin = block[0] + (35 if block in (baseline, guided[0]) else 0)
            use = (clock >= begin) & (clock < block[1])
            key = (
                "baseline"
                if block == baseline
                else CONDITIONS[2 if baseline_setup else 1]
            )
            output[key].append((reference[use], estimates[use], spans))
    return output


def choose_axis(records, candidates=(0, 1, 2)):
    # Fit the mounted device's common axis and sign only on the uncorrected
    # development meditations. Apply the same decision to every other readout.
    wearers = []
    for subject in DEVELOPMENT:
        blocks = []
        for reference, estimates, _ in records[subject]["seated guided"]:
            blocks.append(np.corrcoef(reference, estimates[:, :, 0].T)[0, 1:])
        wearers.append(np.median(blocks, axis=0))
    correlations = np.median(wearers, axis=0)
    axis = candidates[int(np.argmax(np.abs(correlations[list(candidates)])))]
    return axis, (-1 if correlations[axis] < 0 else 1), correlations


def summarize(records, axis, polarity):
    report = {}
    for condition in CONDITIONS:
        scores, spans, frames, short_scores = [], [], [], []
        for subject in RESERVED:
            parts, widths, short_parts = [], [], []
            count = 0
            for reference, estimates, span in records[subject][condition]:
                output = estimates[:, axis, :] * polarity
                if not (np.isfinite(reference).all() and np.isfinite(output).all()):
                    raise ValueError(
                        f"Missing common coverage in S{subject} {condition}"
                    )
                parts.append(growth_scores(reference, output))
                width = 40 * HZ
                complete = len(reference) // width * width
                samples = np.column_stack((reference[:complete], output[:complete]))
                short = [
                    np.corrcoef(block.T)[0, 1:]
                    for block in samples.reshape(-1, width, 3)
                ]
                short_parts.append(np.median(short, axis=0))
                widths.append(span[axis])
                count += len(reference)
            scores.append(np.median(parts, axis=0))
            short_scores.append(np.median(short_parts, axis=0))
            spans.append(np.median(widths))
            frames.append(count)
        values = np.asarray(scores)
        modes = {}
        for i, name in enumerate(("no lead", "limited lead")):
            modes[name] = {
                "median": dict(
                    zip(
                        SCORE_NAMES,
                        np.median(values[:, i], axis=0).tolist(),
                        strict=True,
                    )
                ),
                "r_by_subject": dict(
                    zip(RESERVED, values[:, i, 0].tolist(), strict=True)
                ),
                "r_at_least_0p90": int((values[:, i, 0] >= 0.90).sum()),
                "median_40_second_r": float(np.median(np.asarray(short_scores)[:, i])),
            }
        report[condition] = {
            "sessions": sum(len(records[s][condition]) for s in RESERVED),
            "scored_ticks": sum(frames),
            "median_setup_span_deg": float(np.median(spans)),
            "modes": modes,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        help="extracted WESAD directory with S*/ or flat original raw and schedule files",
    )
    folder = parser.parse_args().directory
    with threadpool_limits(1):
        records = {
            subject: subject_data(folder, subject)
            for subject in (*DEVELOPMENT, *RESERVED)
        }
        comparisons = {}
        for family, candidates in (
            ("toward housing axis", (0, 1, 2)),
            ("about housing axis", (3, 4, 5)),
        ):
            axis, polarity, correlations = choose_axis(records, candidates)
            comparisons[family] = {
                "axis": CANDIDATES[axis],
                "polarity": polarity,
                "development_unadjusted_guided_r_by_axis": correlations[
                    list(candidates)
                ].tolist(),
                "conditions": summarize(records, axis, polarity),
            }
        print(
            json.dumps(
                {
                    "development": DEVELOPMENT,
                    "reserved": RESERVED,
                    "comparisons": comparisons,
                },
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
