# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Measure drum travel hidden by Polar codes, packet variation, and mechanical play."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_pilot_baselines import baseline_intervals
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT, read_recording
from scipy.signal import savgol_filter
from threadpoolctl import threadpool_limits

RADIUS = ROTOR_RADIUS_MM
LIMIT_MM = 20
RATE = 100
PITCHES = (0, 30, 60)
ORIENTATIONS = ("cardinal shaft", "diagonal shaft")
ZERO_OFFSETS_MG = ((0, 0, 0), (0.20, 0.35, -0.30), (-0.35, 0.20, 0.40))
STEPS_MM = (0.020, 0.040, 0.080, 0.120, 0.240, 0.320)
AVERAGES = (3, 12, 36)
PLAY_MM = (0.0, 0.025, 0.050, 0.100)
PACKETS_PER_PAIR = 24
TREND_SAMPLES = 151
REPEATS = 12


def frame(name):
    if name == "cardinal shaft":
        return np.eye(3)
    first = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    shaft = np.ones(3) / np.sqrt(3)
    return np.stack((first, np.cross(shaft, first), shaft))


def gravity_terms(pitch_deg, housing, offset):
    pitch = np.radians(pitch_deg)
    cos_axis, sin_axis = 1000 * np.cos(pitch) * housing[:2]
    axial = 1000 * np.sin(pitch) * housing[2] + offset
    return cos_axis, sin_axis, axial


def gravity(angle, terms):
    cos_axis, sin_axis, axial = terms
    return (
        np.cos(angle[..., None]) * cos_axis
        + np.sin(angle[..., None]) * sin_axis
        + axial
    )


def cells(terms):
    """Find every whole-mg code boundary of the drum across its tested travel."""
    limit = LIMIT_MM / RADIUS
    boundaries = [-limit, limit]
    for cosine, sine, center in zip(*terms, strict=True):
        width = np.hypot(cosine, sine)
        if width < 1e-10:
            continue
        integers = np.arange(np.floor(center - width), np.ceil(center + width))
        crossings = (integers + 0.5 - center) / width
        crossing_angle = np.arccos(crossings[abs(crossings) < 1])
        phase = np.arctan2(sine, cosine)
        possible = phase + np.r_[crossing_angle, -crossing_angle]
        possible = np.concatenate(
            [possible + turn for turn in (-2 * np.pi, 0, 2 * np.pi)]
        )
        boundaries.extend(possible[abs(possible) < limit])
    edges = np.unique(np.round(boundaries, 13))
    centers = (edges[:-1] + edges[1:]) / 2
    _, code_ids = np.unique(
        np.rint(gravity(centers, terms)), axis=0, return_inverse=True
    )
    return edges, code_ids


def ambiguity_fraction(edges, codes, step):
    stop = edges[-1] - step
    starts = np.unique(np.clip(np.r_[edges, edges - step], edges[0], stop))
    mid = (starts[:-1] + starts[1:]) / 2
    before = np.searchsorted(edges, mid, side="right") - 1
    after = np.searchsorted(edges, mid + step, side="right") - 1
    return float(
        np.sum(np.diff(starts)[codes[before] == codes[after]]) / (stop - edges[0])
    )


def decode(xyz, housing, offset):
    rotated = (xyz - offset) @ housing.T
    return RADIUS * np.arctan2(rotated[..., 1], rotated[..., 0])


def quantization_result(pitch, name, offset):
    housing = frame(name)
    terms = gravity_terms(pitch, housing, offset)
    edges, codes = cells(terms)
    lower = np.full(codes.max() + 1, np.inf)
    upper = np.full_like(lower, -np.inf)
    np.minimum.at(lower, codes, edges[:-1])
    np.maximum.at(upper, codes, edges[1:])
    center = (edges[1:] + edges[:-1]) / 2
    atan = decode(np.rint(gravity(center, terms)), housing, offset)
    width = RADIUS * (upper - lower).max()
    atan_error = np.maximum(
        abs(atan - RADIUS * edges[:-1]), abs(atan - RADIUS * edges[1:])
    )
    return {
        "inclination_deg": pitch,
        "housing": name,
        "zero_offset_mg": offset,
        "largest_indistinguishable_step_mm": float(width),
        "worst_code_midpoint_error_mm": float(width / 2),
        "worst_ordinary_angle_error_mm": float(atan_error.max()),
        "unchanged_code_fraction_by_step": {
            str(step): ambiguity_fraction(edges, codes, step / RADIUS)
            for step in STEPS_MM
        },
    }


def rest_residuals(raw, continuous):
    """Remove a slow trend across packets while preserving noise in their means."""
    residuals = np.full_like(raw, np.nan, dtype=float)
    edge = (TREND_SAMPLES // 2 + PACKET_SAMPLES - 1) // PACKET_SAMPLES
    starts = []
    for run in np.split(np.arange(len(raw)), np.flatnonzero(~continuous) + 1):
        if len(run) < PACKETS_PER_PAIR + 2 * edge:
            continue
        values = raw[run].reshape(-1, 3)
        trend = savgol_filter(values, TREND_SAMPLES, 2, axis=0)
        core = slice(edge, -edge)
        residuals[run[core]] = (values - trend).reshape(-1, PACKET_SAMPLES, 3)[core]
        starts.extend(run[edge : len(run) - edge - PACKETS_PER_PAIR + 1])
    if not starts:
        raise ValueError("No continuous early Polar rest sequences")
    return residuals, np.asarray(starts)


def rest_replay_inputs(directory):
    streams = read_recording(directory)
    start, stop = baseline_intervals(*streams["markers"][:2], streams["stim"][0])[
        "pre_baseline"
    ]
    stamps, xyz, rate = streams["Accelerometer"]
    stamps = stamps.reshape(-1, PACKET_SAMPLES)
    if rate != RATE or not np.allclose(np.diff(stamps, axis=1), 1 / RATE, atol=1e-6):
        raise ValueError("Expected native 100 Hz Polar packets")
    complete = (stamps[:, 0] >= start) & (stamps[:, -1] < stop)
    stamps = stamps[complete]
    differences = np.diff(stamps[:, -1])
    continuous = (differences > 0) & (differences <= 0.55)
    raw = xyz.reshape(-1, PACKET_SAMPLES, 3)[complete]
    return rest_residuals(raw, continuous)


def build_replay(noise, starts):
    rng = np.random.default_rng(42)
    positions = np.repeat([-19.50, 0, 19.50], 2 * REPEATS)
    positions += rng.uniform(-0.15, 0.15, len(positions))
    directions = np.tile(np.repeat([-1, 1], REPEATS), 3)
    from_packet = rng.choice(starts, size=len(positions))
    replay = noise[from_packet[:, None] + np.arange(PACKETS_PER_PAIR)]
    entry = 4.0 + rng.uniform(0, 0.35, len(positions))
    clock = np.arange(PACKETS_PER_PAIR * PACKET_SAMPLES) / RATE
    ramp = np.clip((clock[None, :] - entry[:, None]) / 0.15, 0, 1)
    end = clock[PACKET_SAMPLES - 1 :: PACKET_SAMPLES]
    return positions, directions, replay, entry, ramp, end


def held_readout(positions, noise, housing, terms, offset, length):
    xyz = gravity(positions / RADIUS, terms).reshape(noise.shape)
    captured = np.rint(xyz + noise)
    return decode(captured[:, :, -length:].mean(axis=2), housing, offset)


def difference(readout, entry, end):
    before = (end[None, :] >= entry[:, None] - 1) & (end[None, :] < entry[:, None])
    after = (end[None, :] >= entry[:, None] + 3.15) & (
        end[None, :] < entry[:, None] + 4.15
    )
    early = np.nanmedian(np.where(before, readout, np.nan), axis=1)
    late = np.nanmedian(np.where(after, readout, np.nan), axis=1)
    spread = np.nanmax(np.where(after, readout, np.nan), axis=1) - np.nanmin(
        np.where(after, readout, np.nan), axis=1
    )
    return late - early, spread, early


def sustained_step(readout, baseline, entry, end, directions, step):
    signed = directions[:, None] * (readout - baseline[:, None])
    above = signed >= 0.5 * step
    valid = (end[None, :-1] >= entry[:, None]) & (end[None, 1:] <= entry[:, None] + 1)
    return np.any(above[:, :-1] & above[:, 1:] & valid, axis=1)


def paired_results(replay, pitch, name, play):
    positions, directions, noise, entry, ramp, end = replay
    housing = frame(name)
    offset = np.asarray(ZERO_OFFSETS_MG[1])
    terms = gravity_terms(pitch, housing, offset)
    start = positions + directions * play / 2
    fixed = np.broadcast_to(start[:, None], ramp.shape)
    results = []
    for length in AVERAGES:
        control = held_readout(fixed, noise, housing, terms, offset, length)
        false, spread, control_start = difference(control, entry, end)
        for step in STEPS_MM:
            observed = fixed + directions[:, None] * np.maximum(step * ramp - play, 0)
            reading = held_readout(observed, noise, housing, terms, offset, length)
            change, moved_spread, before = difference(reading, entry, end)
            gain = directions * change / step
            accepted = (gain >= 0.8) & (gain <= 1.2) & (abs(false) <= 0.2 * step)
            timely = sustained_step(reading, before, entry, end, directions, step)
            false_step = sustained_step(
                control, control_start, entry, end, directions, step
            )
            false_step |= sustained_step(
                control, control_start, entry, end, -directions, step
            )
            results.append(
                {
                    "inclination_deg": pitch,
                    "housing": name,
                    "play_mm": play,
                    "averaging_ms": length * 1000 // RATE,
                    "command_mm": step,
                    "pairs": len(gain),
                    "accepted": int(accepted.sum()),
                    "timely_and_accepted": int((accepted & timely & ~false_step).sum()),
                    "timely_false_controls": int(false_step.sum()),
                    "median_gain": float(np.median(gain)),
                    "control_p95_change_mm": float(np.quantile(abs(false), 0.95)),
                    "control_p95_fourth_second_width_mm": float(
                        np.quantile(spread, 0.95)
                    ),
                    "step_p95_fourth_second_width_mm": float(
                        np.quantile(moved_spread, 0.95)
                    ),
                }
            )
    return results


def report(data):
    noise = [rest_replay_inputs(p.parent) for p in sorted(data.glob("*/metadata.json"))]
    if len(noise) != 2:
        raise ValueError("Expected the two original Polar pilot recordings")
    return {
        "rotor_radius_mm": RADIUS,
        "clean_quantization": [
            quantization_result(*args)
            for args in product(PITCHES, ORIENTATIONS, ZERO_OFFSETS_MG)
        ],
        "residual_rms_mg_by_pilot": [
            np.sqrt(np.nanmean(rows**2, axis=(0, 1))).tolist() for rows, _ in noise
        ],
        "packet_mean_residual_rms_mg_by_pilot": [
            np.sqrt(np.nanmean(rows.mean(axis=1) ** 2, axis=0)).tolist()
            for rows, _ in noise
        ],
        "pair_runs_by_pilot": [
            [
                row
                for args in product(PITCHES, ORIENTATIONS, PLAY_MM)
                for row in paired_results(replay, *args)
            ]
            for replay in (build_replay(*source) for source in noise)
        ],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data), indent=2, allow_nan=False))
