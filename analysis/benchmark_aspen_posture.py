# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare a frozen breathing hinge with direct tilt on the public ASPEN archive."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from benchmark_feedback_agreement import score_block
from benchmark_polar_only import unit
from benchmark_uncued_breaths import turns
from polar_repeat_setup import HZ
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

SOURCE_HZ = 100
SETUP_SECONDS = 60
WIDTH = HZ * SETUP_SECONDS
METHODS = (
    "fixed projection",
    "fixed hinge",
    "multi-pose hinge",
    "stored pose offsets",
    "stored pose projections",
)
GROUPS = ("original pose", "other setup pose", "unseen pose")
LEVELS = ("low", "low with bands close", "other", "high")
QUIET_TICKS = 4 * HZ
LEVEL_TOLERANCE = 0.10
DEVELOPMENT = (1, 2)
# The released file numbered 005 duplicates 007 and conflicts with its own header.
RESERVED = (3, 4, 6, 7)
SETUP_BAND = butter(2, (0.08, 0.45), fs=HZ, btype="bandpass", output="sos")


def load_recording(header):
    lines = header.read_text(encoding="utf-8").splitlines()
    record, channels, hz, count = lines[0].split()
    filename = record + ".dat"
    if not re.fullmatch(r"G-ID\d{3}", record) or (int(channels), int(hz)) != (
        7,
        SOURCE_HZ,
    ):
        raise ValueError(f"Unexpected ASPEN header in {header.name}")
    gain, offset = [], []
    for line, units in zip(lines[1:6], ("m/s²",) * 3 + ("mV",) * 2, strict=True):
        file, encoding, scale, *_ = line.split()
        match = re.fullmatch(r"([0-9.]+)\((-?\d+)\)/(.+)", scale)
        if file != filename or encoding != "16" or not match or match[3] != units:
            raise ValueError(f"Unexpected ASPEN channel in {header.name}")
        gain.append(float(match[1]))
        offset.append(int(match[2]))
    path = header.with_suffix(".dat")
    if path.stat().st_size != int(count) * int(channels) * 2:
        raise ValueError(f"Unexpected ASPEN sample count in {path.name}")
    raw = np.memmap(path, dtype="<i2", mode="r", shape=(int(count), int(channels)))
    fields = [line.split() for line in lines[1:8]]
    starts = [int(field[5]) for field in fields]
    checksums = [int(field[6]) for field in fields]
    if (
        raw[0].tolist() != starts
        or raw.sum(axis=0).astype(np.int16).tolist() != checksums
    ):
        raise ValueError(f"ADC readings disagree with the header in {path.name}")
    tick = np.arange(2 * SOURCE_HZ // HZ - 1, len(raw), SOURCE_HZ // HZ)
    values = np.column_stack(
        [raw[tick[:, None] - np.arange(12), axis].mean(axis=1) for axis in range(3)]
    )
    contact = raw[tick[:, None] - np.arange(12), 3:5]
    clipped = np.any(np.abs(contact.astype(np.int32)) >= 32767, axis=1)
    values = (values - offset[:3]) / gain[:3]
    reference = (contact.mean(axis=1) - offset[3:]) / gain[3:]
    reference[clipped] = np.nan
    return values, reference


def quiet_blocks(acceleration):
    """Choose quiet minutes at the recording's earlier acceleration magnitude."""
    radius = np.linalg.norm(acceleration, axis=1)
    start_radius = np.median(radius[: 5 * WIDTH])
    orientation = unit(acceleration)
    blocks = []
    for start in range(5 * WIDTH, len(orientation) - WIDTH + 1, WIDTH):
        index = slice(start, start + WIDTH)
        vectors = orientation[index]
        center = unit(np.median(vectors, axis=0))
        if (
            np.quantile(vectors @ center, 0.05) >= np.cos(np.deg2rad(5))
            and np.quantile(np.linalg.norm(np.diff(vectors, axis=0), axis=1), 0.95)
            < np.deg2rad(1.0)
            and 0.9 * start_radius < np.median(radius[index]) < 1.1 * start_radius
        ):
            blocks.append((index, center))
    return orientation, blocks


def calibration_blocks(quiet, cutoff):
    chosen = []
    for index, center in quiet:
        if index.stop > cutoff:
            break
        if all(center @ old <= np.cos(np.deg2rad(25)) for _, old in chosen):
            chosen.append((index, center))
    return chosen


def local_direction(orientation, index, center):
    band = sosfiltfilt(SETUP_BAND, orientation[index], axis=0)
    band -= (band @ center)[:, None] * center
    _, basis = np.linalg.eigh(band.T @ band)
    direction = basis[:, -1]
    return direction * np.copysign(1, direction[np.argmax(np.abs(direction))])


def hinge_level(axis, center, orientation):
    """Read signed rotation around a fixed sensor axis, retaining any steady level."""
    origin = unit(center - (center @ axis) * axis)
    tangent = np.cross(axis, origin)
    x, y = orientation @ origin, orientation @ tangent
    return np.where(np.hypot(x, y) >= 0.2, np.arctan2(y, x), np.nan)


def fixed_scale(values, setup):
    low, high = np.quantile(values[setup], (0.10, 0.90), axis=0)
    return (values - (low + high) / 2) / np.where(high - low > 1e-8, high - low, np.nan)


def readouts(orientation, calibration):
    indices, centers = zip(*calibration, strict=True)
    directions = np.stack(
        [local_direction(orientation, index, center) for index, center in calibration]
    )
    first_center, first_direction = centers[0], directions[0]
    axis = np.cross(first_center, first_direction)
    _, vectors = np.linalg.eigh(directions.T @ directions)
    common = vectors[:, 0] if len(centers) >= 2 else axis
    common *= np.copysign(1, common @ axis)
    first = indices[0]
    direct = orientation @ first_direction
    one_hinge = hinge_level(axis, first_center, orientation)
    common_hinge = hinge_level(common, first_center, orientation)
    home = np.asarray(centers)
    posture = np.argmax(orientation @ home.T, axis=1)
    home_angle = hinge_level(common, first_center, home)
    relative = common_hinge - home_angle[posture]
    marked = np.arctan2(np.sin(relative), np.cos(relative))
    fixed = fixed_scale(
        np.column_stack((direct, one_hinge, common_hinge, marked)), first
    )
    directions *= np.where(
        np.sum(np.cross(common, home) * directions, axis=1) < 0, -1, 1
    )[:, None]
    anchors = [
        np.quantile(orientation[index] @ direction, (0.10, 0.90))
        for index, direction in zip(indices, directions, strict=True)
    ]
    lower, upper = np.asarray(anchors)[posture].T
    projected = np.sum(orientation * directions[posture], axis=1)
    local = (projected - (lower + upper) / 2) / np.where(
        upper - lower > 1e-8, upper - lower, np.nan
    )
    return np.column_stack((fixed, local))


def reference_scale(reference, first):
    """Use the first reference setup only as an independent scoring scale."""
    result = np.full_like(reference, np.nan)
    for channel in range(reference.shape[1]):
        segment = reference[:, channel]
        if np.isfinite(segment[first]).all() and np.ptp(segment[first]) > 1e-8:
            result[:, channel] = fixed_scale(segment, first)
    return result


def score_window(belt, waves):
    _, _, _, correlation, phase, _ = score_block(
        np.column_stack((belt, belt, waves)), 0
    )
    _, _, cycles = turns(belt, (slice(0, len(belt)),), 0.20, 0.12, 0.7)
    a, b, c = cycles.T
    use = (belt[b] - belt[a] >= 0.20) & (belt[b] - belt[c] >= 0.20)
    a, b, c = a[use], b[use], c[use]
    result = np.full((len(METHODS), 8), np.nan)
    result[:, 0] = correlation[1:]
    result[:, 1] = phase[1:]
    result[:, 2] = np.mean(np.abs(waves - belt[:, None]), axis=0)
    if len(a):
        low = np.r_[a, c]
        result[:, 3] = np.median(np.abs(waves[b] - belt[b, None]), axis=0)
        result[:, 4] = np.median(np.abs(waves[low] - belt[low, None]), axis=0)
        result[:, 5] = np.median(
            (waves[b] - waves[a]) / (belt[b] - belt[a])[:, None], axis=0
        )
        result[:, 6] = np.median(
            (waves[b] - waves[c]) / (belt[b] - belt[c])[:, None], axis=0
        )
    result[:, 7] = np.abs(result[:, 0])
    return result, len(a)


def score_steady_windows(belts, waves):
    """Use both reference bands to find four-second windows, even if a readout is absent."""
    count = len(belts) // QUIET_TICKS
    belts = belts[: count * QUIET_TICKS].reshape(count, QUIET_TICKS, 2)
    waves = waves[: count * QUIET_TICKS].reshape(count, QUIET_TICKS, waves.shape[1])
    complete = np.isfinite(belts).all(axis=(1, 2))
    belts, waves = belts[complete], waves[complete]
    widths = np.ptp(np.quantile(belts, (0.05, 0.95), axis=1), axis=0)
    steady = (widths <= LEVEL_TOLERANCE).all(axis=1)
    belts, waves = belts[steady], waves[steady]
    heights = np.median(belts, axis=1)
    low, high = (heights <= -0.4).all(axis=1), (heights >= 0.4).all(axis=1)
    bands_close = np.mean(np.abs(belts[:, :, 0] - belts[:, :, 1]), axis=1)

    readout_width = np.ptp(np.quantile(waves, (0.05, 0.95), axis=1), axis=0)
    height_mae = np.mean(np.abs(waves - belts[:, :, :1]), axis=1)
    scores = np.stack((readout_width, height_mae), axis=-1)
    scores[~np.isfinite(waves).all(axis=1)] = np.nan
    return {
        "low": scores[low],
        "low with bands close": scores[low & (bands_close <= LEVEL_TOLERANCE)],
        "other": scores[~(low | high)],
        "high": scores[high],
    }


def summarize_steady(wearers, methods=METHODS):
    scores = np.concatenate(wearers)
    output = {"windows": len(scores), "wearers": sum(bool(len(w)) for w in wearers)}
    by_method = {}
    for column, name in enumerate(methods):
        windows = scores[:, column]
        complete = np.isfinite(windows).all(axis=1)
        steady = complete & (windows[:, 0] <= LEVEL_TOLERANCE)
        typical = []
        for wearer in wearers:
            values = wearer[:, column]
            valid = np.isfinite(values).all(axis=1)
            if valid.any():
                typical.append(np.median(values[valid], axis=0))
        width, error = np.median(typical, axis=0) if typical else (None, None)
        by_method[name] = {
            "available": int(complete.sum()),
            "steady": int(steady.sum()),
            "steady_and_close": int(
                (steady & (windows[:, 1] <= LEVEL_TOLERANCE)).sum()
            ),
            "median_width": width,
            "median_height_mae": error,
        }
    return {**output, "methods": by_method}


def score_recording(orientation, reference, quiet, calibration, cutoff, sign):
    waves = sign * readouts(orientation, calibration)
    first = calibration[0][0]
    references = reference_scale(reference, first)
    centers = np.stack([center for _, center in calibration])
    group = {name: [] for name in GROUPS}
    quiet_levels = {name: {level: [] for level in LEVELS} for name in GROUPS}
    available = dict.fromkeys(GROUPS, 0)
    complete_reference = dict.fromkeys(GROUPS, 0)
    for index, center in quiet:
        if index.start < cutoff:
            continue
        similarity = centers @ center
        match = np.argmax(similarity)
        name = (
            ("original pose" if match == 0 else "other setup pose")
            if (similarity[match] >= np.cos(np.deg2rad(12)))
            else "unseen pose"
        )
        available[name] += 1
        steady_windows = score_steady_windows(references[index], waves[index])
        for level, metrics in steady_windows.items():
            quiet_levels[name][level].append(metrics)
        first_belt, second_belt = references[index].T
        if not np.isfinite(first_belt).all() or np.ptp(first_belt) <= 1e-10:
            continue
        complete_reference[name] += 1
        if not np.isfinite(waves[index]).all():
            continue
        result, turns_count = score_window(first_belt, waves[index])
        both = np.isfinite(second_belt).all() and np.ptp(second_belt) > 1e-10
        band_agreement = np.corrcoef(first_belt, second_belt)[0, 1] if both else np.nan
        group[name].append((result, turns_count, band_agreement))
    return (
        group,
        available,
        complete_reference,
        {
            name: {
                level: (
                    np.concatenate(segments)
                    if segments
                    else np.empty((0, len(METHODS), 2))
                )
                for level, segments in levels.items()
            }
            for name, levels in quiet_levels.items()
        },
    )


def median_or_nan(rows, axis=0):
    masked = np.ma.masked_invalid(rows)
    return np.ma.filled(np.ma.median(masked, axis=axis), np.nan)


def summary(results, availability, references):
    metrics = (
        "r",
        "phase_locking",
        "level_mae",
        "peak_mae",
        "trough_mae",
        "rise_gain",
        "fall_gain",
        "absolute_r",
    )
    output = {}
    for group in GROUPS:
        per_wearer = [rows[group] for rows in results if rows[group]]
        if not per_wearer:
            continue
        values = median_or_nan(
            [median_or_nan([x[0] for x in rows]) for rows in per_wearer]
        )
        bands = median_or_nan(
            [median_or_nan([x[2] for x in rows]) for rows in per_wearer]
        )
        positive = np.count_nonzero(
            np.array([x[0][:, 0] for rows in per_wearer for x in rows]) >= 0.90, axis=0
        )
        output[group] = {
            "wearers": len(per_wearer),
            "quiet_windows": sum(entry[group] for entry in availability),
            "complete_reference_windows": sum(entry[group] for entry in references),
            "windows": sum(map(len, per_wearer)),
            "cycles": sum(x[1] for rows in per_wearer for x in rows),
            "band_agreement_r": float(bands),
            "methods": {
                name: dict(
                    zip(metrics, row, strict=True), windows_at_or_above_0_90=int(n)
                )
                for name, row, n in zip(METHODS, values, positive, strict=True)
            },
        }
    return output


def benchmark(folder):
    development = []
    results = []
    availability = []
    references = []
    quiet_levels = []
    counts = []
    for n in (*DEVELOPMENT, *RESERVED):
        acceleration, reference = load_recording(folder / f"G-ID{n:03}.hea")
        orientation, quiet = quiet_blocks(acceleration)
        cutoff = len(orientation) // 2
        calibration = calibration_blocks(quiet, cutoff)
        if not calibration:
            continue
        if n in DEVELOPMENT:
            first, center = calibration[0]
            wave = orientation[first] @ local_direction(orientation, first, center)
            belt = reference[first, 0]
            if np.isfinite(belt).all():
                development.append(np.corrcoef(wave, belt)[0, 1])
            continue
        if not development or not np.isfinite(development).all():
            raise ValueError("Missing independent development polarity")
        sign = float(np.copysign(1, sum(development)))
        rows, available, complete_reference, steady = score_recording(
            orientation, reference, quiet, calibration, cutoff, sign
        )
        results.append(rows)
        availability.append(available)
        references.append(complete_reference)
        quiet_levels.append(steady)
        counts.append(len(calibration))
    if not results:
        raise ValueError("Missing reserved recordings with a quiet setup")
    return {
        "development_polarity_r": development,
        "setup_pose_counts": counts,
        "reserved": summary(results, availability, references),
        "reserved_steady_levels": {
            group: {
                level: summarize_steady([row[group][level] for row in quiet_levels])
                for level in LEVELS
            }
            for group in GROUPS
        },
        "simulated_holds": simulate_holds(),
    }


def simulate_holds():
    """Use a known hinge, two calibrated poses and later four-second holds."""
    axis = np.array([0.0, 0.0, 1.0])
    first = np.array([1.0, 0.0, 0.0])
    second = unit(np.array([0.45, 0.75, 0.49]))
    setup_angle = 0.07 * np.sin(2 * np.pi * 0.2 * np.arange(WIDTH) / HZ)
    high, low = 0.19, -0.15
    hold_angle = np.repeat((high, low), 4 * HZ)

    def rotate(angle, center):
        return Rotation.from_rotvec(angle[:, None] * axis).apply(center)

    orientation = np.concatenate(
        (
            rotate(setup_angle, first),
            rotate(setup_angle, second),
            rotate(hold_angle, second),
        )
    )
    first_minute = slice(0, WIDTH)
    calibration = [(first_minute, first), (slice(WIDTH, 2 * WIDTH), second)]
    waves = readouts(orientation, calibration)
    prefix = readouts(orientation[: 2 * WIDTH + 4 * HZ], calibration)
    np.testing.assert_allclose(waves[: len(prefix)], prefix, rtol=0, atol=1e-12)
    expected = fixed_scale(np.r_[setup_angle, hold_angle], first_minute)[
        -len(hold_angle) :
    ]
    report = {}
    for name, levels in zip(METHODS, waves[2 * WIDTH :].T, strict=True):
        report[name] = {
            "high": float(np.median(levels[: 4 * HZ])),
            "low": float(np.median(levels[4 * HZ :])),
            "high_width": float(np.ptp(levels[: 4 * HZ])),
            "low_width": float(np.ptp(levels[4 * HZ :])),
            "hold_mae": float(np.mean(np.abs(levels - expected))),
        }
    return {
        "expected_high": float(expected[0]),
        "expected_low": float(expected[-1]),
        "readouts": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="directory of original G-ID001–007 WFDB files"
    )
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    with threadpool_limits(1):
        result = benchmark(args.archive)
    report = json.dumps(result, indent=2)
    if args.json:
        args.json.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
