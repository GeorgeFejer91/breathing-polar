# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare single-site breathing tilt estimates on the recorded Munck chest array."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_polar_only import MAX_AGE, packet_grid, spans, unit
from benchmark_volitional_asymmetric import FIXED_CENTER_RECIPES
from benchmark_volitional_feedback import (
    OUTCOMES,
    ROOT,
    belt_extrema,
    belt_turn_indices,
    pilot_screen,
    vernier_scores,
)
from benchmark_volitional_gravity import calibrate, corrected_inputs
from benchmark_volitional_packet_trend import slopes
from benchmark_volitional_posture import posture_bank
from benchmark_volitional_smoothing import fixed_geometry
from polar_gravity_correction import remove_direction
from polar_signal_processing import HZ, ema
from reconstruct_pilot_feedback import PACKET_SAMPLES, previous_indices
from scipy.io import loadmat
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

SOURCE_SENSOR_ORDER = (1, 8, 9, 16, 2, 7, 10, 15, 3, 6, 11, 14, 4, 5, 12, 13)
VARIABLES = tuple(
    f"SCG_{(index - 1) // 8 + 1}_{(index - 1) % 8 + 1}" for index in SOURCE_SENSOR_ORDER
)
XIPHOID = 9
LOWER_MIDLINE = 13
DEVELOPMENT = (1, 2, 3, 4)
RESERVED = (5, 6, 7, 11, 12)
SOURCE_EXCLUSIONS = (8, 9, 10, 13)
NOMINAL_AXIS = np.array([0.0, 1.0, 0.0])
WINDOW = (5, 35)
MODELS = ("vertical", "setup PCA")
SCORE_NAMES = (*OUTCOMES, "smaller_rise_gain", "smaller_fall_gain")
POLAR_DELIVERY = "360 ms delivery, 1 mg"
FAST_DELIVERY = "180 ms delivery, 200 Hz, 1 mg"
TERMINAL_AVERAGES = (30, 60, 120, 180)
BOUNDED_LEAD = (3, 0.2, 0.25)


def block_means(values, width):
    used = len(values) // width * width
    return values[:used].reshape((-1, width, *values.shape[1:])).mean(axis=1)


def polar_rate_grid(
    xyz, sample_hz, clock, *, packet_samples, quantized, native_hz=100, average_ms=120
):
    """Reduce alternate sampling and delivery schedules to the common host clock."""
    # Last available source sample strictly before each native sampling boundary.
    # The 500 Hz recordings have alternating two/three-sample bins at 200 Hz.
    sample_count = len(xyz) * native_hz // sample_hz
    indices = (np.arange(1, sample_count + 1) * sample_hz - 1) // native_hz
    native = xyz[indices]
    if quantized:
        native = np.rint(native)
    ends = np.arange(packet_samples - 1, len(native), packet_samples)
    width = round(average_ms * native_hz / 1000)
    if width <= 0:
        raise ValueError("The packet average must include at least one native sample")
    ends = ends[ends >= width - 1]
    readings = native[ends[:, None] - np.arange(width - 1, -1, -1)].mean(axis=1)
    stamps = indices[ends] / sample_hz
    available = previous_indices(stamps, clock)
    valid = available >= 0
    return clock[valid], readings[available[valid]], (stamps, readings)


def load_recording(path, *, terminal_only=False):
    data = loadmat(path, variable_names=(*VARIABLES, "ECG_1_1", "FS"))
    sample_hz = int(data["FS"].item())
    if sample_hz not in (500, 1000):
        raise ValueError(f"{path.name} has an unexpected sample rate")
    xyz = np.stack([data[name] for name in VARIABLES], axis=1)
    belt = data["ECG_1_1"][:, 0]
    if (
        len(xyz) != len(belt)
        or not np.isfinite(xyz).all()
        or not np.isfinite(belt).all()
    ):
        raise ValueError(
            f"{path.name} has incomplete acceleration or reference samples"
        )
    xyz = 0.0039 * xyz[..., [1, 0, 2]] * np.array([-1, -1, 1])
    width = sample_hz // HZ
    reference = block_means(belt, width)
    clock = (np.arange(1, len(reference) + 1) * width - 1) / sample_hz
    if terminal_only:
        site_xyz = xyz[:, LOWER_MIDLINE : LOWER_MIDLINE + 1]
        modes = {}
        for milliseconds in TERMINAL_AVERAGES:
            ticks, held, packets = polar_rate_grid(
                site_xyz,
                sample_hz,
                clock,
                packet_samples=PACKET_SAMPLES,
                quantized=True,
                native_hz=200,
                average_ms=milliseconds,
            )
            modes[milliseconds] = ticks, held, reference[-len(ticks) :], packets
        return modes
    modes = {
        "source 100 ms block mean": (clock, block_means(xyz, width), reference, None)
    }
    for size in (10, PACKET_SAMPLES):
        for quantized in (False, True):
            name = f"{size * 10} ms delivery, {'1 mg' if quantized else 'source precision'}"
            ticks, held, packets = polar_rate_grid(
                xyz, sample_hz, clock, packet_samples=size, quantized=quantized
            )
            modes[name] = ticks, held, reference[-len(ticks) :], packets
    ticks, held, packets = polar_rate_grid(
        xyz,
        sample_hz,
        clock,
        packet_samples=PACKET_SAMPLES,
        quantized=True,
        native_hz=200,
    )
    modes[FAST_DELIVERY] = ticks, held, reference[-len(ticks) :], packets
    return modes


def fixed_scale(values, setup):
    low, middle, high = np.quantile(values[setup], (0.05, 0.50, 0.95), axis=0)
    span = high - low
    if np.any(span <= 1e-10):
        raise ValueError("A setup range is flat")
    return (values - middle) / span, span


def angular_coordinates(axes, center, tangent):
    return np.arctan2(np.sum(axes * tangent, axis=-1), np.sum(axes * center, axis=-1))


def timing_adjustments(clock, stamps, packet_levels):
    """Project measured motion for at most the sample age and a fixed short lead."""
    newest = previous_indices(stamps, clock)
    available = newest >= 0
    newest = np.maximum(0, newest)
    age = clock - stamps[newest]
    available &= age <= MAX_AGE
    for history in (3, 5):
        velocity = np.column_stack(
            [slopes(stamps, level, history, True) for level in packet_levels.T]
        )
        for advance in (0.0, 0.1, 0.2):
            correction = (age + advance)[:, None] * velocity[newest]
            correction = np.where(available[:, None], correction, np.nan)
            yield (history, advance), correction
            if history == 3 and advance == 0.2:
                for limit in (0.15, 0.25, 0.35):
                    yield (history, advance, limit), np.clip(correction, -limit, limit)


def tilt_readouts(xyz, setup, *, clock=None, packets=None):
    orientation = unit(ema(xyz, 0.12))
    center = unit(np.median(orientation[setup], axis=0))
    vertical = unit(NOMINAL_AXIS - (center @ NOMINAL_AXIS)[:, None] * center)
    centered = orientation[setup] - orientation[setup].mean(axis=0)
    tangent = centered - np.sum(centered * center, axis=-1)[..., None] * center
    _, axes = np.linalg.eigh(np.einsum("nsc,nsd->scd", tangent, tangent))
    principal = axes[:, :, -1]
    principal = np.where(
        np.sum(principal * vertical, axis=-1, keepdims=True) < 0, -principal, principal
    )
    offsets = []
    for axis in np.eye(3)[:2]:
        turn = Rotation.from_rotvec(np.deg2rad(0.5) * axis)
        offsets.append(turn.apply(center))
    result = {}
    for name, axis in zip(MODELS, (vertical, principal), strict=True):
        angle = angular_coordinates(orientation, center, axis)
        levels, span = fixed_scale(angle, setup)
        false_movement = angular_coordinates(np.asarray(offsets), center, axis)
        tilt_span = np.rad2deg(span)
        lean_error = np.abs(false_movement) / span
        result[name] = (levels, tilt_span, lean_error)
        if packets is not None:
            stamps, observed = packets
            packet_levels = angular_coordinates(unit(observed), center, axis) / span
            for setting, adjustment in timing_adjustments(clock, stamps, packet_levels):
                result[f"{name}, lead {setting}"] = (
                    levels + adjustment,
                    tilt_span,
                    lean_error,
                )
    return result


def subject_inputs(directory, subject):
    output = {}
    for source, (time, xyz, reference, packets) in load_recording(
        directory / f"sub{subject}.mat"
    ).items():
        setup = (time >= WINDOW[0]) & (time < WINDOW[1])
        evaluation = (time >= WINDOW[1]) & (time < time[-1] - 1)
        reference, _ = fixed_scale(reference, setup)
        readouts = tilt_readouts(
            xyz,
            setup,
            clock=time,
            packets=packets if source in (POLAR_DELIVERY, FAST_DELIVERY) else None,
        )
        for model, (levels, span, lean) in readouts.items():
            output[source, model] = (
                reference[evaluation],
                levels[evaluation],
                span,
                lean,
            )
    return output


def growth_scores(reference, estimates):
    output = vernier_scores(reference, estimates)
    reference_span = np.ptp(np.quantile(reference, (0.05, 0.95)))
    peak, trough = belt_extrema(reference, reference_span)
    small = []
    for starts, ends, sign in ((trough, peak, 1), (peak, trough, -1)):
        first, last = belt_turn_indices(
            reference, starts, ends, 0.10 * reference_span, sign
        )
        change = reference[last] - reference[first]
        gains = (estimates[last] - estimates[first]) / change[:, None]
        sizes = np.abs(change)
        half = sizes <= np.median(sizes)
        small.append(np.median(gains[half], axis=0))
    return np.column_stack((output, *small))


def paired_depth_correlations(reference, estimate):
    """Test breath-to-breath depth at the belt's turn times."""
    span = np.ptp(np.quantile(reference, (0.05, 0.95)))
    peak, trough = belt_extrema(reference, span)
    result = []
    for sign, starts, ends in ((1, trough, peak), (-1, peak, trough)):
        first, last = belt_turn_indices(reference, starts, ends, 0.10 * span, sign)
        actual = reference[last] - reference[first]
        measured = estimate[last] - estimate[first]
        valid = len(actual) >= 3 and min(np.ptp(actual), np.ptp(measured)) > 1e-8
        result.append(float(np.corrcoef(actual, measured)[0, 1]) if valid else None)
    return result


def terminal_average_benchmark(directory):
    subjects = {}
    models = {"direct": "vertical", "bounded lead": f"vertical, lead {BOUNDED_LEAD}"}
    for subject in sorted((*DEVELOPMENT, *RESERVED, *SOURCE_EXCLUSIONS)):
        recording = load_recording(directory / f"sub{subject}.mat", terminal_only=True)
        subjects[subject] = {}
        for milliseconds, (time, xyz, reference, packets) in recording.items():
            setup = (time >= WINDOW[0]) & (time < WINDOW[1])
            evaluation = (time >= WINDOW[1]) & (time < time[-1] - 1)
            reference, _ = fixed_scale(reference, setup)
            outputs = tilt_readouts(xyz, setup, clock=time, packets=packets)
            for name, key in models.items():
                levels, span, lean = outputs[key]
                subjects[subject][milliseconds, name] = (
                    reference[evaluation],
                    levels[evaluation],
                    span,
                    lean,
                )

    report = {}
    for key in subjects[DEVELOPMENT[0]]:
        fits = [subjects[subject][key] for subject in DEVELOPMENT]
        polarity = np.copysign(
            1,
            np.median(
                [
                    np.corrcoef(reference, levels[:, 0])[0, 1]
                    for reference, levels, _, _ in fits
                ]
            ),
        )
        groups = {}
        for label, group in (
            ("development", DEVELOPMENT),
            ("reserved", RESERVED),
            (
                "including_source_quality_exclusions",
                sorted((*RESERVED, *SOURCE_EXCLUSIONS)),
            ),
        ):
            records, depth = [], []
            for subject in group:
                reference, levels, span, lean = subjects[subject][key]
                levels = levels * polarity
                records.append((growth_scores(reference, levels), span, lean))
                depth.append(paired_depth_correlations(reference, levels[:, 0]))
            median_depth = []
            for correlations in zip(*depth, strict=True):
                valid = [r for r in correlations if r is not None]
                median_depth.append(float(np.median(valid)) if valid else None)
            scores = aggregate(
                records, [0] * len(records), array_sites=(LOWER_MIDLINE,)
            )
            groups[label] = {**scores, "depth_r_rise_fall": median_depth}
        milliseconds, method = key
        report.setdefault(str(milliseconds), {})[method] = groups
    return report


def site(index):
    return f"{index // 4 + 1},{index % 4 + 1}"


def aggregate(records, selection, *, array_sites=range(16)):
    data = [
        record[0][position] for record, position in zip(records, selection, strict=True)
    ]
    spans = [
        record[1][position] for record, position in zip(records, selection, strict=True)
    ]
    lean = [
        record[2][:, position]
        for record, position in zip(records, selection, strict=True)
    ]
    correlations = [float(row[0]) for row in data]
    return {
        "sites": [site(array_sites[i]) for i in selection],
        "n": len(data),
        "median": dict(zip(SCORE_NAMES, np.median(data, axis=0).tolist(), strict=True)),
        "r_by_wearer": correlations,
        "reached_r_0p90": sum(r >= 0.90 for r in correlations),
        "median_setup_span_deg": float(np.median(spans)),
        "median_error_from_half_degree_rotation": np.median(lean, axis=0).tolist(),
    }


def compare_sites(inputs):
    result = {}
    for key in inputs[DEVELOPMENT[0]]:
        fits = [inputs[subject][key] for subject in DEVELOPMENT]
        initial = [
            growth_scores(reference, estimate)[:, 0]
            for reference, estimate, _, _ in fits
        ]
        polarity = np.where(np.median(initial, axis=0) < 0, -1, 1)
        scores = {
            subject: (growth_scores(reference, estimate * polarity), span, lean)
            for subject, item in inputs.items()
            for reference, estimate, span, lean in [item[key]]
        }
        development_r = np.median(
            [scores[subject][0][:, 0] for subject in DEVELOPMENT], axis=0
        )
        chosen = int(np.argmax(development_r))
        clean = [scores[subject] for subject in RESERVED]
        inclusive = [
            scores[subject] for subject in sorted((*RESERVED, *SOURCE_EXCLUSIONS))
        ]
        sites = {
            "xiphoid": [XIPHOID] * len(clean),
            "site selected in development": [chosen] * len(clean),
            "largest accelerometer setup span": [
                int(np.argmax(row[1])) for row in clean
            ],
        }
        result[" / ".join(key)] = {
            "development_signed_r_by_site": development_r.tolist(),
            "polarity_by_site": polarity.tolist(),
            "reserved": {
                name: aggregate(clean, selection) for name, selection in sites.items()
            },
            "all_reserved_sites": {
                site(i): aggregate(clean, [i] * len(clean)) for i in range(16)
            },
            "including_source_quality_exclusions": {
                "xiphoid": aggregate(inclusive, [XIPHOID] * len(inclusive)),
                "site selected in development": aggregate(
                    inclusive, [chosen] * len(inclusive)
                ),
            },
        }
    return result


def polar_pilot_bank(packet, xyz, setup, windows, time, _folder, acceleration):
    radius, _, axes = calibrate(packet, xyz, acceleration[1], windows[0][-2])
    xyz, setup = corrected_inputs(xyz, setup, axes["between packets"], radius, 1.0)
    grid, fresh, _ = packet_grid(packet, xyz, time)
    segments = tuple(spans(fresh))
    geometry, _, (weights, usable) = fixed_geometry(
        grid, fresh, segments, setup[30], windows, time
    )
    tangent, center, _, _, scale = geometry
    coordinates = np.full((len(time), 2), np.nan)
    for part in segments:
        orientation = unit(ema(grid[part], 0.12))
        coordinates[part] = (orientation @ tangent - center) / scale
    packet_levels = (unit(xyz) @ tangent - center) / scale
    incumbent = posture_bank(packet, xyz, setup, windows, time, fixed_only=True)
    result = {("published", "fixed"): incumbent[FIXED_CENTER_RECIPES[1]]}
    for setting, adjustment in (
        (("no lead",), 0.0),
        *timing_adjustments(time, packet, packet_levels),
    ):
        point = coordinates + adjustment
        level = 0.5 + 0.8 * (point[:, 0] + point[:, 1] * weights)
        result[(*setting, "fixed")] = np.where(usable, level, np.nan)

    # Keep these pilot setup axes, center, gains and posture weights identical
    # across cadences. Change only when the latest 120 ms becomes available.
    half_time, half_xyz = half_packet_proxy(*acceleration)
    half_xyz = remove_direction(half_xyz, axes["between packets"], radius, 1.0)
    for cadence, ends, samples in (
        ("recorded", packet, xyz),
        ("half packet proxy", half_time, half_xyz),
    ):
        held, valid, _ = packet_grid(ends, samples, time)
        smoothed = np.full((len(time), 2), np.nan)
        for part in spans(valid):
            smoothed[part] = (unit(ema(held[part], 0.12)) @ tangent - center) / scale
        base = 0.5 + 0.8 * (smoothed[:, 0] + smoothed[:, 1] * weights)
        points = (unit(samples) @ tangent - center) / scale
        ix = np.maximum(0, previous_indices(ends, time))
        # Form both slopes in final display units before the bound. Project
        # the same three recent observations with the current posture weights.
        motion = []
        for length in (3, 2):
            slopes_at_ticks = np.column_stack(
                [slopes(ends, component, length, False)[ix] for component in points.T]
            )
            motion.append(
                0.8 * (slopes_at_ticks[:, 0] + slopes_at_ticks[:, 1] * weights)
            )
        fitted, latest = motion
        velocity = np.sign(fitted) * np.clip(
            latest * np.sign(fitted), 0, np.abs(fitted)
        )
        extra = np.clip((time - ends[ix] + 0.2) * velocity, -0.25, 0.25)
        result[cadence, "direct", "fixed"] = np.where(usable & valid, base, np.nan)
        result[cadence, "bounded timing", "fixed"] = np.where(
            usable & valid, base + extra, np.nan
        )
    return result


def half_packet_proxy(times, raw, rate):
    """Optimistic earlier release of the first 18 recorded samples in each group."""
    if rate != 100:
        raise ValueError(
            "The half-packet sensitivity requires the original 100 Hz acquisition"
        )
    size = PACKET_SAMPLES // 2
    ends = times.reshape(-1, size)[:, -1]
    latest = raw.reshape(-1, size, 3)[:, -round(0.12 * rate) :].mean(axis=1) / 1000
    # Backdating occasionally puts a first-half stamp before the previous
    # complete packet. A half that did not advance time adds no earlier update.
    ordered = np.r_[True, ends[1:] > np.maximum.accumulate(ends[:-1])]
    return ends[ordered], latest[ordered]


def hold_challenge():
    time = np.arange(160) / HZ
    bounds = [0, 2, 2.7, 7.7, 8.35, time[-1]]
    amounts = [0.4, 0.4, 1.65, 1.65, -0.45, -0.45]
    reference = np.interp(time, bounds, amounts)
    stamps = np.arange(0, time[-1], PACKET_SAMPLES / 100)
    levels = np.interp(stamps, bounds, amounts)
    held = ema(levels[previous_indices(stamps, time)], 0.12)
    output = {"no lead": held}
    for setting, correction in timing_adjustments(time, stamps, levels[:, None]):
        output[str(setting)] = held + correction[:, 0]
    final = ((time >= 3.7) & (time < 7.7)) | (time >= 9.35)
    entry = ((time >= 2.7) & (time < 3.7)) | ((time >= 8.35) & (time < 9.35))
    return {
        key: {
            "rmse": float(np.sqrt(np.mean((wave - reference) ** 2))),
            "max_error_first_second_of_hold": float(
                np.max(np.abs(wave[entry] - reference[entry]))
            ),
            "max_error_after_first_second_of_hold": float(
                np.max(np.abs(wave[final] - reference[final]))
            ),
        }
        for key, wave in output.items()
    }


def terminal_hold_challenge():
    time = np.arange(240) / HZ
    native = np.arange(200 * 24) / 200
    edges = [0, 2, 2.7, 6.7, 6.9, 11.4, 12.25, 16.25, 16.45, 24]
    heights = [0.3, 0.3, 1.33, 1.33, 1.45, 1.45, -0.33, -0.33, -0.45, -0.45]
    angle_per_span = np.deg2rad(2)
    angle = angle_per_span * np.interp(native, edges, heights)
    xyz = 1000 * np.column_stack((np.cos(angle), np.sin(angle)))
    result = {}
    for milliseconds in TERMINAL_AVERAGES:
        ticks, held, (stamps, packets) = polar_rate_grid(
            xyz,
            200,
            time,
            packet_samples=PACKET_SAMPLES,
            quantized=True,
            native_hz=200,
            average_ms=milliseconds,
        )
        direct = ema(np.arctan2(held[:, 1], held[:, 0]) / angle_per_span, 0.12)
        measured = np.arctan2(packets[:, 1], packets[:, 0]) / angle_per_span
        lead = dict(timing_adjustments(ticks, stamps, measured[:, None]))[BOUNDED_LEAD][
            :, 0
        ]
        reference = np.interp(ticks, edges, heights)
        windows = [2.7, 6.9, 12.25, 16.45]
        entry = np.logical_or.reduce([(ticks >= s) & (ticks < s + 1) for s in windows])
        late = [(ticks >= s + 2.5) & (ticks < s + 4) for s in windows]
        result[str(milliseconds)] = {}
        for name, wave in (("direct", direct), ("bounded lead", direct + lead)):
            levels = [float(np.median(wave[window])) for window in late]
            gains = ((levels[1] - levels[0]) / 0.12, (levels[2] - levels[3]) / 0.12)
            difference = np.abs(wave - reference)
            result[str(milliseconds)][name] = {
                "max_entry_error": float(np.max(difference[entry])),
                "max_late_hold_error": float(
                    np.max(difference[np.logical_or.reduce(late)])
                ),
                "minimum_adjustment_gain": min(gains),
            }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "directory", type=Path, help="directory with the Munck v2 MAT files"
    )
    cli.add_argument(
        "--pilots",
        action="store_true",
        help="compare the timing correction on the local H10 pilots",
    )
    cli.add_argument(
        "--lower-site-averages",
        action="store_true",
        help="compare 200 Hz terminal averages at the previously selected lower midline",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        if args.lower_site_averages:
            report = {
                "lower_site_terminal_averages": terminal_average_benchmark(
                    args.directory
                ),
                "simulation": terminal_hold_challenge(),
            }
        else:
            inputs = {i: subject_inputs(args.directory, i) for i in range(1, 14)}
            report = {
                "placement": compare_sites(inputs),
                "simulation": hold_challenge(),
            }
        if args.pilots:
            report["pilots"] = pilot_screen(
                ROOT / "data",
                ROOT / "docs/replay",
                polar_pilot_bank,
                {
                    "Published magnitude correction": ("published", "fixed"),
                    "Matched readout without lead": ("no lead", "fixed"),
                    "Three packets and 0.2 s lead": (3, 0.2, "fixed"),
                    "Three packets and 0.2 s lead, correction limited to 0.25": (
                        3,
                        0.2,
                        0.25,
                        "fixed",
                    ),
                    **{
                        f"{cadence}, {mode}": (cadence, mode, "fixed")
                        for cadence in ("recorded", "half packet proxy")
                        for mode in ("direct", "bounded timing")
                    },
                },
                with_raw=True,
            )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
