# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare XYZ location estimates within each completed Polar packet before fitting or tracking."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_curved_setup import block_changes, summarize
from benchmark_motion_agreement import paced_scores
from benchmark_paired_deviations import released_estimates
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import align_packets, setup_window
from benchmark_rest_breaks import rest_breaks
from polar_stage_centers import stage_center_readouts
from reconstruct_pilot_feedback import (
    PACKET_SAMPLES,
    ROOT,
    parse_markers,
    read_recording,
)
from threadpoolctl import threadpool_limits

MEAN, HUBER, SPATIAL, RADIAL = METHODS = (
    "ordinary mean",
    "spatial Huber",
    "smoothed spatial median",
    "magnitude weighted mean",
)


def locations(stamps, raw_mg, rate):
    """Four estimates in g, all stamped at the same actual packet end. Ignore an unfinished last packet."""
    stamps, raw_mg = np.asarray(stamps), np.asarray(raw_mg)
    if stamps.ndim != 1 or raw_mg.shape != (len(stamps), 3) or rate != 100:
        raise ValueError("Expected the pilot's 100 Hz native XYZ stream in mg")
    stop = len(stamps) - len(stamps) % PACKET_SAMPLES
    packet, mean_g = align_packets(stamps[:stop], raw_mg[:stop], rate)
    rows = raw_mg[:stop].reshape(-1, PACKET_SAMPLES, 3)[:, -round(0.12 * rate) :]
    center = rows.mean(axis=1)

    def iterate(initial, cutoff=None):
        x = initial.copy()
        for _ in range(32):
            delta = rows - x[:, None]
            squared = np.sum(delta**2, axis=2)
            if cutoff is None:
                weights = 1 / np.sqrt(squared + 0.1**2)
            else:
                weights = np.minimum(
                    1, cutoff[:, None] / np.maximum(np.sqrt(squared), 1e-12)
                )
            x += (
                np.sum(delta * weights[:, :, None], axis=1)
                / weights.sum(axis=1)[:, None]
            )
        return x

    median = iterate(center)
    cutoff = np.maximum(
        1.0, 1.5 * np.median(np.linalg.norm(rows - median[:, None], axis=2), axis=1)
    )
    huber = iterate(median, cutoff)
    norm = np.linalg.norm(rows, axis=2)
    residual = norm - np.median(norm, axis=1)[:, None]
    scale = np.maximum(1.0, 2 * np.median(np.abs(residual), axis=1))
    weights = 1 / (1 + (residual / scale[:, None]) ** 2)
    radial = (
        center
        + np.sum((rows - center[:, None]) * weights[:, :, None], axis=1)
        / weights.sum(axis=1)[:, None]
    )
    return packet, {
        MEAN: mean_g,
        HUBER: huber / 1000,
        SPATIAL: median / 1000,
        RADIAL: radial / 1000,
    }


def readouts(packet, xyz_by_method, clock, range_period, rest, start):
    """Each method's own XYZ locations determine all its setup parameters and later samples."""
    waves = {}
    for method, xyz in xyz_by_method.items():
        anchors = setup_window(packet, xyz, *range_period, 30)
        _, waves[method] = stage_center_readouts(
            packet, xyz, anchors, clock, rest, start
        )
    return waves


def synthetic_inputs():
    """100 Hz rigid-gravity input with known plateaus, ramps, and graded steps."""
    stamps = np.arange(-22100, 6400) / 100
    pitch = 0.035 * np.sin(2 * np.pi * stamps / 10)
    roll = np.zeros_like(stamps)
    rest = (-183.0, -3.0)
    mask = (stamps >= rest[0]) & (stamps < rest[1])
    pitch[mask] += 0.01
    roll[mask] = 0.008
    # Graded steps and four-second box phases, followed by excursions outside setup.
    knots = [
        20,
        23.99,
        24,
        28,
        28.01,
        31.99,
        32,
        36,
        36.01,
        40,
        44,
        48,
        52,
        52.01,
        56,
        56.01,
        60,
    ]
    angles = [
        0,
        0,
        0.0035,
        0.0035,
        0,
        0,
        -0.0035,
        -0.0035,
        0,
        0.035,
        0.035,
        -0.035,
        -0.035,
        0.12,
        0.12,
        -0.12,
        -0.12,
    ]
    pitch[stamps >= 20] = np.interp(stamps[stamps >= 20], knots, angles)
    raw = 1000 * np.column_stack(
        (np.sin(pitch) * np.cos(roll), np.sin(roll), np.cos(pitch) * np.cos(roll))
    )
    clock = np.arange(-2200, 631) / 10
    args = (clock, (-219.0, -189.0), rest, 0.0)
    return stamps, raw, args


def simulated_steps():
    """Compare clean plateaus with one impulsive native sample per tracking packet."""
    stamps, raw, args = synthetic_inputs()
    clock = args[0]
    packet, xyz = locations(stamps, raw, 100)
    clean = readouts(packet, xyz, *args)
    corrupt = raw.copy()
    ends = np.arange(PACKET_SAMPLES - 1, len(raw), PACKET_SAMPLES)
    tracking = ends[stamps[ends] >= 20]
    corrupt[tracking, 0] += 80 * (-1.0) ** np.arange(len(tracking))
    _, xyz = locations(stamps, corrupt, 100)
    noisy = readouts(packet, xyz, *args)
    ends = (28, 36, 44, 52, 56, 60)
    plateau = [(clock >= end - 1) & (clock < end) for end in ends]
    all_plateaus = np.any(plateau, axis=0)
    result = {}
    for name in METHODS:
        w = clean[name]
        late = {
            end: float(np.median(w[(clock >= end - 0.5) & (clock < end)]))
            for end in (24, *ends)
        }
        result[name] = {
            "small_rise_change": late[28] - late[24],
            "small_fall_change": late[36] - late[24],
            "box_high_low": [late[44], late[52]],
            "beyond_setup_high_low": [late[56], late[60]],
            "maximum_final_second_hold_width": max(
                float(np.ptp(w[ix])) for ix in plateau
            ),
            "impulse_maximum_hold_error": float(
                np.max(np.abs(noisy[name][all_plateaus] - w[all_plateaus]))
            ),
        }
    return result


def report(data, replay):
    trials = load_trials(replay)
    released, columns = released_estimates(replay, trials)
    control = columns.index("control_stage_cue")
    attempts, packets = {}, {}
    rests = {"early": [], "reserved": []}
    for pilot, file in enumerate(sorted(data.glob("*/metadata.json")), 1):
        s = read_recording(file.parent)
        t, belt = prepare_baselines(s)
        _, begin, end, *_ = parse_markers(*s["markers"][:2])
        packet, xyz = locations(*s["Accelerometer"])
        if not np.array_equal(packet, t.packet) or not np.array_equal(xyz[MEAN], t.xyz):
            raise ValueError(
                "The ordinary mean must reproduce the archived packet clock and XYZ values exactly"
            )
        waves = readouts(
            packet,
            xyz,
            t.clock,
            (begin, end),
            t.periods["pre_baseline"],
            t.windows[0][-2],
        )
        packets[pilot] = {
            "completed": len(packet),
            "distance_from_mean_mg_p50_p95_p99": {
                name: np.quantile(
                    1000 * np.linalg.norm(values - xyz[MEAN], axis=1),
                    [0.50, 0.95, 0.99],
                ).tolist()
                for name, values in xyz.items()
            },
        }
        for number, ix in t.trial_indices(
            tr for tr in trials if tr.pilot == pilot
        ).items():
            attempts[pilot, number] = {name: wave[ix] for name, wave in waves.items()}
            if not np.allclose(
                waves[MEAN][ix],
                released[pilot, number][:, control],
                atol=5.1e-7,
                rtol=0,
                equal_nan=True,
            ):
                raise ValueError(
                    "Mean packets changed the released paced-midpoint trace"
                )
        blocks = [
            (n, a, b)
            for n, a, b, _ in rest_breaks(*s["markers"][:2], t.windows, s["stim"][0])
        ]
        bank = np.column_stack([waves[name] for name in METHODS])
        for block, a, b in [*blocks, ("final", *t.periods["post_baseline"])]:
            rests["early" if block == 9 else "reserved"].extend(
                block_changes(
                    pilot, block, a, b, t.clock, belt, bank, s["Respiration"][0], packet
                )
            )
    splits = {
        "early": [t for t in trials if t.number <= 18 and t.repeat <= 4],
        "reserved": [t for t in trials if t.repeat in (5, 6)],
    }
    if list(packets) != [1, 2] or [len(v) for v in splits.values()] != [34, 24]:
        raise ValueError(
            "Expected both original pilot recordings and the common 34/24 trial split"
        )
    result = {
        "primary": HUBER,
        "window": "Last 12 samples of a completed 36-sample H10 packet at 100 Hz, with the original packet-end timestamp.",
        "fit": "Each input independently supplies its 30 s Polar range, 180 s initial rest and two 10 s setup cue cycles. Freeze the rest-adjusted paced-midpoint readout.",
        "evaluation": "34 early paced trials versus 24 reserved repeats 5–6. Uncued development uses the first break. Reserved uses the next two breaks and the final baseline per pilot.",
        "native_packets": packets,
        "synthetic": simulated_steps(),
    }
    for split, paced in splits.items():
        result[split] = {
            "paced": paced_scores(paced, attempts, METHODS),
            "uncued": {
                str(p): summarize(
                    [r for r in rests[split] if p == "both" or r["pilot"] == p], METHODS
                )
                for p in (1, 2, "both")
            },
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
