# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pylsl==1.18.2", "scipy==1.17.0"]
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
COMPARISON_NAME = "respyra_polar_comparison"
COMPARISON_TYPE = "PolarControlComparison"
COMPARISON_LEVELS = ("polar_direct", "polar_posture_corrected")
POSTURE_PROMPTS = {
    "lean_forward": "slightly forward",
    "lean_backward": "slightly back",
    "lean_left": "slightly left",
    "lean_right": "slightly right",
}
POSTURE_NOISE_GAIN = 1.5


def direction(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= 1e-8:
        raise ValueError("A finite nonzero gravity vector is required")
    return vector / length


def anchor_rows(samples):
    rows = np.asarray(samples, dtype=float)
    if (
        rows.ndim != 2
        or rows.shape[1] != 3
        or len(rows) < 12
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Each setup capture needs at least 12 finite XYZ samples")
    return rows


@dataclass(frozen=True)
class ThreeLevelCalibration:
    """Fixed signed angular plane and two positive slopes through 0, 0.5 and 1."""

    center: tuple[float, float, float]
    tangent: tuple[float, float, float]
    low_angle: float
    high_angle: float

    @classmethod
    def fit(cls, low, middle, high, *, projection=None):
        captures = [anchor_rows(samples) for samples in (low, middle, high)]
        low_point, center, high_point = [
            direction(np.median(samples, axis=0)) for samples in captures
        ]
        delta = high_point - low_point
        if projection is None:
            tangent = direction(delta - (delta @ center) * center)
        else:
            proposed = np.asarray(projection, dtype=float)
            if proposed.shape != (3,) or not np.isfinite(proposed).all():
                raise ValueError(
                    "A finite three-axis correction projection is required"
                )
            tangent = proposed - (proposed @ center) * center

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
        quartiles = np.array(
            [np.quantile(tilt(marked), [0.25, 0.75]) for marked in captures]
        )
        if np.any(quartiles[:-1, 1] >= quartiles[1:, 0]):
            raise ValueError("Polar tilt levels overlap during setup")
        return cls(tuple(center.tolist()), tuple(tangent.tolist()), lower, upper)

    def level(self, xyz):
        """Extrapolate from the same calibration slope outside either anchor."""
        return float(self.levels(xyz))

    def levels(self, xyz):
        """Evaluate the same fixed scale over one or several acceleration readings."""
        vector = np.asarray(xyz, dtype=float)
        angle = np.arctan2(vector @ self.tangent, vector @ self.center)
        span = np.where(angle >= 0, self.high_angle, -self.low_angle)
        return 0.5 + angle / (2 * span)

    @property
    def anchor_gaps_degrees(self):
        return np.rad2deg([-self.low_angle, self.high_angle])


def upright_level_variation(calibration, levels):
    """Half the interquartile output width at each upright level."""
    return [
        0.5 * float(np.ptp(np.quantile(calibration.levels(rows), (0.25, 0.75))))
        for rows in levels
    ]


def fit_posture_calibration(levels, posture, *, outer_postures=None):
    """Compare frozen readouts on marked postures with known level instructions."""
    from polar_lean_projection import minimax_weights

    baseline = ThreeLevelCalibration.fit(*levels)
    captures = {name: anchor_rows(rows) for name, rows in posture.items()}
    if not captures:
        raise ValueError("At least one marked posture capture is needed")
    targets = dict.fromkeys(captures, 0.5)
    if outer_postures is not None:
        if set(outer_postures) != {0, 1} or not all(outer_postures.values()):
            raise ValueError("Depth setup needs both low and high posture captures")
        for target, marked in outer_postures.items():
            for name, rows in marked.items():
                if name in captures:
                    raise ValueError("Posture capture names must be distinct")
                captures[name] = anchor_rows(rows)
                targets[name] = target
    centers = {
        name: direction(np.median(rows, axis=0)) for name, rows in captures.items()
    }
    tangent = np.asarray(baseline.tangent)
    middle = np.asarray(baseline.center)
    plane = np.column_stack((tangent, np.cross(middle, tangent)))

    def metrics(model):
        return {
            name: {
                "center_level": model.level(centers[name]),
                "level_quartiles": np.quantile(
                    model.levels(rows), (0.25, 0.75)
                ).tolist(),
                "target_level": targets[name],
            }
            for name, rows in captures.items()
        }

    def capture_errors(summary):
        return np.array(
            [
                max(abs(q - row["target_level"]) for q in row["level_quartiles"])
                for row in summary.values()
            ]
        )

    direct = metrics(baseline)
    baseline_errors = capture_errors(direct)
    corrected = None
    setup_error = None
    allowances = None
    if outer_postures is None:
        changes = np.vstack(list(centers.values())) @ plane
        upper, lower = [
            direction(np.median(rows, axis=0)) for rows in (levels[2], levels[0])
        ]
        breath = (upper - lower) @ plane
        try:
            weights = minimax_weights(
                breath, changes, POSTURE_NOISE_GAIN
            ) * np.linalg.norm(breath)
            corrected = ThreeLevelCalibration.fit(*levels, projection=plane @ weights)
        except ValueError as error:
            setup_error = str(error)
    else:
        # Permit changes smaller than the observed half-interquartile width
        # at the corresponding upright anchor.
        upright_variation = dict(
            zip((0, 0.5, 1), upright_level_variation(baseline, levels), strict=True)
        )
        allowances = {
            name: upright_variation[target] for name, target in targets.items()
        }
        allowed = baseline_errors + np.array(list(allowances.values()))
        limit = np.sqrt(POSTURE_NOISE_GAIN**2 - 1)
        best = (float(np.max(baseline_errors)), float(np.mean(baseline_errors)), 0.0)
        for cross_weight in np.linspace(-limit, limit, 121):
            try:
                candidate = ThreeLevelCalibration.fit(
                    *levels, projection=plane @ [1, cross_weight]
                )
            except ValueError:
                continue
            errors = capture_errors(metrics(candidate))
            if np.any(errors > allowed + 1e-8):
                continue
            key = (float(np.max(errors)), float(np.mean(errors)), abs(cross_weight))
            if key < best and max(baseline_errors - errors) > 1e-8:
                corrected, best = candidate, key
        if corrected is None:
            setup_error = (
                "No tested projection improved the setup without worsening a held level"
            )

    alternative = metrics(corrected) if corrected is not None else None
    accepted = bool(
        alternative is not None
        and (
            max(capture_errors(alternative)) < max(baseline_errors) - 1e-8
            if outer_postures is None
            else True
        )
    )
    return (corrected if accepted else baseline), {
        "correction_selected": accepted,
        "baseline_calibration": asdict(baseline),
        "corrected_calibration": asdict(corrected) if corrected is not None else None,
        "baseline_postures": direct,
        "corrected_postures": alternative,
        "corrected_setup_error": setup_error,
        "geometry_noise_gain_bound": POSTURE_NOISE_GAIN,
        "posture_fit": "middle" if outer_postures is None else "low_middle_high",
        "posture_setup_variation_allowances": allowances,
    }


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


def live(inlet, outlet, clock, writer, readout, duration, *, comparison=None):
    started = clock()
    while duration is None or clock() - started < duration:
        scheduled = clock()
        samples, stamps = inlet.pull_chunk(timeout=0, max_samples=512)
        if stamps:
            readout.observe(clock(), stamps, samples)
        inference = clock()
        level = readout.step(inference)
        missing = float("nan")
        if comparison is not None:
            comparison_outlet, mappings = comparison
            comparison_levels = [
                missing
                if level is None or mapping is None
                else mapping.level(readout.smoothed)
                for mapping in mappings
            ]
        emitted = clock()
        outlet.push_sample(
            [
                missing if level is None else level,
                missing if readout.sample_time is None else readout.sample_time,
                missing if readout.received is None else readout.received,
                inference,
            ],
            timestamp=emitted,
        )
        if comparison is not None:
            comparison_outlet.push_sample(comparison_levels, timestamp=emitted)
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

    def make_outlet(name, kind, labels, source_id):
        info = pylsl.StreamInfo(
            name, kind, len(labels), 0, pylsl.cf_double64, source_id
        )
        channels = info.desc().append_child("channels")
        for label in labels:
            channel = channels.append_child("channel")
            channel.append_child_value("label", label)
            channel.append_child_value(
                "unit", "seconds" if label.endswith("_s") else "normalized"
            )
        return pylsl.StreamOutlet(info)

    outlet = make_outlet(OUTLET_NAME, "PolarControl", OUTLET_LABELS, args.csv.stem)
    comparison_id = f"{args.csv.stem}-comparison"
    comparison_outlet = (
        make_outlet(COMPARISON_NAME, COMPARISON_TYPE, COMPARISON_LEVELS, comparison_id)
        if args.posture_setup
        else None
    )
    levels, windows = [], {}
    try:
        print(f"LSL output ready: {OUTLET_NAME}.")
        if comparison_outlet is not None:
            print(f"LSL comparison ready: {COMPARISON_NAME}.")
        for label in ("low", "middle", "high"):
            input(f"At the comfortable {label} chest level, press Enter to sample.")
            readings, windows[label] = capture_anchor(
                inlet, pylsl.local_clock, args.anchor_s
            )
            levels.append(readings)
        posture_summary = comparison = None
        if args.posture_setup:
            posture = {}
            for label, cue in POSTURE_PROMPTS.items():
                input(
                    f"Return upright, then lean {cue} at the same comfortable middle chest level. "
                    "When settled, press Enter to sample."
                )
                posture[label], windows[label] = capture_anchor(
                    inlet, pylsl.local_clock, args.anchor_s
                )
            outer_postures = None
            if args.posture_depth_check:
                outer_postures = {}
                for target, depth in ((0, "low"), (1, "high")):
                    outer_postures[target] = {}
                    for label in ("lean_forward", "lean_left"):
                        cue = POSTURE_PROMPTS[label]
                        name = f"{depth}_{label}"
                        input(
                            f"Return upright, then lean {cue} at the comfortable {depth} chest level. "
                            "When settled, press Enter to sample."
                        )
                        outer_postures[target][name], windows[name] = capture_anchor(
                            inlet, pylsl.local_clock, args.anchor_s
                        )
            _, posture_summary = fit_posture_calibration(
                levels, posture, outer_postures=outer_postures
            )
            direct = ThreeLevelCalibration(**posture_summary["baseline_calibration"])
            corrected_meta = posture_summary["corrected_calibration"]
            corrected = (
                ThreeLevelCalibration(**corrected_meta)
                if corrected_meta is not None
                else None
            )
            mappings = dict(zip(COMPARISON_LEVELS, (direct, corrected), strict=True))
            chosen = (
                COMPARISON_LEVELS[int(posture_summary["correction_selected"])]
                if args.feedback_mapping == "setup-choice"
                else args.feedback_mapping
            )
            calibration = mappings[chosen]
            if calibration is None:
                raise SystemExit(
                    "The marked setup did not produce a valid corrected mapping"
                )
            posture_summary["feedback_mapping"] = chosen
            comparison = comparison_outlet, tuple(mappings.values())
            print(
                "Selected the posture-corrected mapping."
                if chosen == "polar_posture_corrected"
                else "Selected the direct mapping after checking the marked postures."
            )
        else:
            calibration = ThreeLevelCalibration.fit(*levels)
        gaps = calibration.anchor_gaps_degrees
        if np.any(gaps < args.min_anchor_gap_deg):
            raise SystemExit(
                f"Measured adjacent setup gaps {gaps[0]:.2f}° and {gaps[1]:.2f}°. "
                f"Both must reach {args.min_anchor_gap_deg:g}°. Refit and repeat setup."
            )
        setup = {
            "axis_stream": spec.name(),
            "sample_rate_hz": spec.nominal_srate(),
            "windows_lsl_s": windows,
            "calibration": asdict(calibration),
            "min_anchor_gap_deg": args.min_anchor_gap_deg,
        }
        if posture_summary is not None:
            setup["posture_check"] = posture_summary
            setup["comparison_source_id"] = comparison_id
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
                comparison=comparison,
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
    cli.add_argument(
        "--min-anchor-gap-deg",
        type=float,
        default=0.0,
        help="optional minimum angle between each adjacent pair of setup levels",
    )
    cli.add_argument(
        "--posture-setup",
        action="store_true",
        help="sample four marked leans during setup",
    )
    cli.add_argument(
        "--posture-depth-check",
        action="store_true",
        help="include low and high chest levels in the posture calibration",
    )
    cli.add_argument("--duration-s", type=float)
    cli.add_argument(
        "--feedback-mapping",
        choices=("setup-choice", *COMPARISON_LEVELS),
        default="setup-choice",
        help="choose the displayed mapping before a posture comparison block",
    )
    args = cli.parse_args()
    if args.feedback_mapping != "setup-choice" and not args.posture_setup:
        cli.error("--feedback-mapping requires --posture-setup")
    if args.posture_depth_check and not args.posture_setup:
        cli.error("--posture-depth-check requires --posture-setup")
    if not np.isfinite(args.anchor_s) or args.anchor_s <= 0:
        cli.error("--anchor-s must be positive")
    if not np.isfinite(args.min_anchor_gap_deg) or not 0 <= args.min_anchor_gap_deg < 90:
        cli.error("--min-anchor-gap-deg must be at least zero and below 90")
    if args.duration_s is not None and (
        not np.isfinite(args.duration_s) or args.duration_s <= 0
    ):
        cli.error("--duration-s must be positive")
    main(args)
