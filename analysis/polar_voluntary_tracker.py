# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pylsl==1.18.2"]
# ///
"""Polar-only three-level calibration, causal readout and LSL acquisition bridge."""

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

OUTPUT_HZ = 10
MAX_INPUT_AGE_S = 0.75
ANGLE_SEPARATION = 0.002
OUTLET_NAME = "respyra_polar_control"
OUTLET_LABELS = ("polar_level", "sample_time_s", "receipt_time_s", "inference_time_s")


def direction(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= 1e-8:
        raise ValueError("A finite nonzero gravity vector is required")
    return vector / length


@dataclass(frozen=True)
class ThreeLevelCalibration:
    """Fixed signed angular plane and two positive slopes through 0, 0.5 and 1."""

    center: tuple[float, float, float]
    tangent: tuple[float, float, float]
    low_angle: float
    high_angle: float

    @classmethod
    def fit(cls, low, middle, high):
        readings = []
        captures = []
        for samples in (low, middle, high):
            samples = np.asarray(samples, dtype=float)
            if (
                samples.ndim != 2
                or samples.shape[1] != 3
                or len(samples) < 12
                or not np.isfinite(samples).all()
            ):
                raise ValueError(
                    "Each setup level needs at least 12 finite XYZ samples"
                )
            readings.append(direction(np.median(samples, axis=0)))
            captures.append(samples)
        low_point, center, high_point = readings
        delta = high_point - low_point
        tangent = direction(delta - (delta @ center) * center)
        def tilt(vector):
            return np.arctan2(vector @ tangent, vector @ center)

        lower = float(tilt(low_point))
        upper = float(tilt(high_point))
        if (
            lower > -ANGLE_SEPARATION
            or upper < ANGLE_SEPARATION
            or min(low_point @ center, high_point @ center) <= 0
        ):
            raise ValueError(
                "The setup needs distinct low and high tilt on either side of the middle"
            )
        quartiles = np.array([np.quantile(tilt(marked), [0.25, 0.75]) for marked in captures])
        if np.any(quartiles[:-1, 1] >= quartiles[1:, 0]):
            raise ValueError("Polar tilt levels overlap during setup")
        return cls(tuple(center.tolist()), tuple(tangent.tolist()), lower, upper)

    def level(self, xyz):
        """Extrapolate from the same calibration slope outside either anchor."""
        vector = np.asarray(xyz, dtype=float)
        angle = np.arctan2(vector @ self.tangent, vector @ self.center)
        span = self.high_angle if angle >= 0 else -self.low_angle
        return 0.5 + float(angle) / (2 * span)


class CausalReadout:
    """Input rows arrive in acquisition order. Each output uses only received rows."""

    def __init__(self, calibration, sample_rate, *, smoothing_s=0.12):
        if (
            not np.isfinite([sample_rate, smoothing_s]).all()
            or sample_rate <= 0
            or smoothing_s <= 0
        ):
            raise ValueError("Sampling rate and smoothing time must be positive")
        self.calibration = calibration
        self.window = max(1, round(0.12 * sample_rate))
        self.smoothing_s = smoothing_s
        self.recent = np.empty((0, 3))
        self.sample_time = None
        self.received = None
        self.last_step = None
        self.smoothed = None

    def observe(self, received_s, stamps, xyz):
        if not len(stamps):
            return
        rows = np.asarray(xyz, dtype=float)
        stamps = np.asarray(stamps, dtype=float)
        if rows.shape != (len(stamps), 3) or not np.isfinite(received_s):
            raise ValueError("Expected paired row times and three acceleration axes")
        if self.received is not None and received_s < self.received:
            raise ValueError("Receipt times must increase")
        finite = (
            np.isfinite(rows).all(axis=1)
            & np.isfinite(stamps)
            & (np.linalg.norm(rows, axis=1) > 1e-8)
        )
        rows, stamps = rows[finite], stamps[finite]
        if not len(stamps):
            return
        # A long dropout may occur inside a transport chunk. Backdating at
        # ordinary packet boundaries can instead make adjacent stamps overlap.
        gaps = np.flatnonzero(np.diff(stamps) > MAX_INPUT_AGE_S)
        if len(gaps):
            rows, stamps = rows[gaps[-1] + 1 :], stamps[gaps[-1] + 1 :]
        if (
            self.received is None
            or received_s - self.received > MAX_INPUT_AGE_S
            or stamps[0] - self.sample_time > MAX_INPUT_AGE_S
            or len(gaps)
        ):
            self.recent = self.recent[:0]
            self.smoothed = None
        self.recent = np.concatenate((self.recent, rows))[-self.window :]
        self.received = received_s
        self.sample_time = float(stamps[-1])

    def step(self, now):
        if self.received is None or now < self.received:
            return None
        if self.last_step is not None and now <= self.last_step:
            raise ValueError("Inference times must increase")
        previous, self.last_step = self.last_step, now
        if (
            now - min(self.sample_time, self.received) > MAX_INPUT_AGE_S
            or len(self.recent) < self.window
        ):
            self.smoothed = None
            return None
        average = self.recent.mean(axis=0)
        if self.smoothed is None:
            self.smoothed = average
        else:
            alpha = -np.expm1(-(now - previous) / self.smoothing_s)
            self.smoothed += alpha * (average - self.smoothed)
        if np.linalg.norm(self.smoothed) <= 1e-8:
            return None
        return self.calibration.level(self.smoothed)


def capture_anchor(inlet, clock, duration):
    # Discard data from before the wearer requested this capture.
    inlet.flush()
    start = clock()
    stop = start + duration
    rows = []
    while clock() < stop:
        batch, stamps = inlet.pull_chunk(timeout=0.05, max_samples=512)
        rows.extend(
            row
            for row, stamp in zip(batch, stamps, strict=True)
            if start <= stamp <= stop
        )
    return rows, (start, stop)


def live(inlet, outlet, clock, writer, readout, duration):
    started = clock()
    while duration is None or clock() - started < duration:
        scheduled = clock()
        samples, stamps = inlet.pull_chunk(timeout=0, max_samples=512)
        if stamps:
            readout.observe(clock(), stamps, samples)
        inference = clock()
        level = readout.step(inference)
        emitted = clock()
        missing = float("nan")
        outlet.push_sample(
            [
                missing if level is None else level,
                missing if readout.sample_time is None else readout.sample_time,
                missing if readout.received is None else readout.received,
                inference,
            ],
            timestamp=emitted,
        )
        writer.writerow((emitted, "polar", "" if level is None else level, ""))
        time.sleep(max(0.0, scheduled + 1 / OUTPUT_HZ - clock()))


def main(args):
    import pylsl

    setup_path = args.csv.with_suffix(".setup.json")
    if args.csv.exists() or setup_path.exists():
        raise SystemExit(
            "Use a new session filename. Existing recordings are preserved."
        )
    sources = pylsl.resolve_byprop("name", args.stream, timeout=3.0)
    if len(sources) != 1:
        raise SystemExit("Expected one LSL stream with the specified name")
    spec = sources[0]
    if (
        spec.type() != "Accelerometer"
        or spec.channel_count() != 3
        or spec.nominal_srate() <= 0
    ):
        raise SystemExit("Expected the three-axis Polar H10 Accelerometer stream")
    inlet = pylsl.StreamInlet(spec, max_buflen=1, processing_flags=pylsl.proc_clocksync)
    inlet.open_stream(timeout=3.0)
    info = pylsl.StreamInfo(
        OUTLET_NAME,
        "PolarControl",
        len(OUTLET_LABELS),
        0,
        pylsl.cf_double64,
        args.csv.stem,
    )
    channels = info.desc().append_child("channels")
    for label in OUTLET_LABELS:
        channel = channels.append_child("channel")
        channel.append_child_value("label", label)
        channel.append_child_value(
            "unit", "normalized" if label == "polar_level" else "seconds"
        )
    outlet = pylsl.StreamOutlet(info)
    levels, windows = [], {}
    try:
        print(f"LSL output ready: {OUTLET_NAME}.")
        for label in ("low", "middle", "high"):
            input(f"At the comfortable {label} chest level, press Enter to sample.")
            readings, windows[label] = capture_anchor(
                inlet, pylsl.local_clock, args.anchor_s
            )
            levels.append(readings)
        calibration = ThreeLevelCalibration.fit(*levels)
        setup = {
            "axis_stream": spec.name(),
            "sample_rate_hz": spec.nominal_srate(),
            "windows_lsl_s": windows,
            "calibration": asdict(calibration),
        }
        with setup_path.open("x", encoding="utf-8") as file:
            json.dump(setup, file, indent=2)
        with args.csv.open("x", newline="", encoding="utf-8", buffering=1) as file:
            writer = csv.writer(file)
            writer.writerow(("time_s", "source", "level", "clipped"))
            print("Tracking. Press Ctrl+C to finish.")
            live(
                inlet,
                outlet,
                pylsl.local_clock,
                writer,
                CausalReadout(calibration, spec.nominal_srate()),
                args.duration_s,
            )
    except KeyboardInterrupt:
        print("Recording stopped.")
    finally:
        inlet.close_stream()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--stream", required=True, help="exact Polar acceleration LSL stream name"
    )
    cli.add_argument("--csv", required=True, type=Path, help="new Polar emission CSV")
    cli.add_argument("--anchor-s", type=float, default=1.5)
    cli.add_argument("--duration-s", type=float)
    args = cli.parse_args()
    if not np.isfinite(args.anchor_s) or args.anchor_s <= 0:
        cli.error("--anchor-s must be positive")
    if args.duration_s is not None and (
        not np.isfinite(args.duration_s) or args.duration_s <= 0
    ):
        cli.error("--duration-s must be positive")
    main(args)
