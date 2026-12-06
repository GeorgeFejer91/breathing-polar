# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.8", "numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5",
#     "scikit-learn==1.8.0", "scipy==1.17.1", "threadpoolctl==3.6.0",
# ]
# ///
"""Repair short XYZ transients before the Polar tilt and vibration calculations."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_adaptive_feedback import BASE, choose, read_pilots, summarize
from benchmark_packet_coupling import levels, pace_in_pilot_rests
from benchmark_polar_only import packet_grid
from benchmark_quiet_levels import PRIMARY
from benchmark_rotor_axis_setup import (
    ADJUSTED_HOLDS_S,
    FULL_HOLDS_S,
    PROFILE_S,
    positions,
)
from benchmark_setup_packet_forecast import RATE, VIBRATION
from polar_repeat_setup import HZ, MAX_AGE
from polar_stage_centers import packet_static_level
from polar_vibration import REPLAY_RECIPE, spectral_matrices
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT
from score_wearer_control import waveform
from threadpoolctl import threadpool_limits

SETTINGS = tuple(product((0.010, 0.020, 0.040), (1, 2)))
BRANCHES = ("tilt", "vibration", "both")
LABELS = tuple(f"{threshold * 1000:g} mg · {run} sample" for threshold, run in SETTINGS)
NAMES = (
    BASE,
    VIBRATION,
    *(f"{label} · {branch}" for label in LABELS for branch in BRANCHES),
)


def repair_packets(packets, cutoff, max_run):
    """Use two agreeing samples on either side of an isolated one- or two-sample burst."""
    fixed = packets.copy()
    touched = np.zeros(packets.shape[:2], dtype=bool)
    for width in range(max_run, 0, -1):
        starts = np.arange(2, packets.shape[1] - width - 1)
        inside = starts[:, None] + np.arange(width)
        left, right = packets[:, starts - 1], packets[:, starts + width]
        chord = right - left
        outer = (
            np.linalg.norm(chord, axis=-1),
            np.linalg.norm(left - packets[:, starts - 2], axis=-1),
            np.linalg.norm(packets[:, starts + width + 1] - right, axis=-1),
        )
        stable = np.maximum.reduce(outer) <= cutoff / 2
        fraction = np.arange(1, width + 1) / (width + 1)
        interpolated = (
            left[:, :, None] + chord[:, :, None] * fraction[None, None, :, None]
        )
        residual = np.linalg.norm(packets[:, inside] - interpolated, axis=-1)
        isolated = (
            stable
            & (residual >= cutoff).all(axis=-1)
            & ~touched[:, inside].any(axis=-1)
        )
        packet, location = np.nonzero(isolated)
        ticks = inside[location]
        fixed[packet[:, None], ticks] = interpolated[packet, location]
        touched[packet[:, None], ticks] = True
    return fixed, touched


def build_levels(streams, timeline, parent, tracker, settings, diagnostics):
    stamp, raw, rate = streams["Accelerometer"]
    if rate != RATE or raw.shape != (len(timeline.packet) * PACKET_SAMPLES, 3):
        raise ValueError("Expected complete 100 Hz native H10 packets")
    np.testing.assert_array_equal(
        stamp[PACKET_SAMPLES - 1 :: PACKET_SAMPLES], timeline.packet
    )
    packets = raw.reshape(-1, PACKET_SAMPLES, 3) / 1000
    setup_complete = timeline.windows[settings["gain_setup_trial"] - 1][-2] + 20
    tracking = timeline.packet >= setup_complete
    plain, vibration = levels(
        timeline, streams, parent, settings, tilt_training=True, recipe=REPLAY_RECIPE
    ).T
    old_height = packet_static_level(tracker, timeline.xyz)
    variants, audit = [plain, vibration], {}
    for label, (threshold, run) in zip(LABELS, SETTINGS, strict=True):
        repaired, marked = repair_packets(packets[tracking], threshold, run)
        replacement = packets.copy()
        replacement[tracking] = repaired
        # Preserve original milligravity values for every sample outside repaired runs.
        replaced_mg = raw.astype(float).reshape(packets.shape)
        mask = np.zeros(packets.shape[:2], dtype=bool)
        mask[tracking] = marked
        replaced_mg[mask] = replacement[mask] * 1000
        corrected_streams = {
            **streams,
            "Accelerometer": (stamp, replaced_mg.reshape(-1, 3), rate),
        }
        _, clean_vibration = levels(
            timeline,
            corrected_streams,
            parent,
            settings,
            tilt_training=True,
            recipe=REPLAY_RECIPE,
        ).T
        revised_height = packet_static_level(tracker, replacement[:, -12:].mean(axis=1))
        height_change = np.zeros_like(old_height)
        touched_tail = mask[:, -12:].any(axis=1)
        height_change[touched_tail] = (
            settings["gain"] * (revised_height - old_height)[touched_tail]
        )
        aligned, fresh, _ = packet_grid(
            timeline.packet, height_change[:, None], timeline.clock, max_age=MAX_AGE
        )
        delta = np.where(fresh, aligned[:, 0], 0)
        variants.extend((vibration + delta, clean_vibration, clean_vibration + delta))
        audit[label] = {
            "samples_repaired": int(marked.sum()),
            "samples_seen_after_setup": marked.size,
            "packets_repaired": int(marked.any(axis=1).sum()),
            "packets_seen_after_setup": int(tracking.sum()),
            "packets_with_tilt_tail_repaired": int(touched_tail.sum()),
        }
    diagnostics.append(audit)
    return np.column_stack(variants)


def simulation(mode):
    """Separate brief impulses from real sustained position changes in a virtual H10."""
    fast_periods = (4.4, 3.2, 2.2, 3.5, 1.8, 2.4)
    turns = PROFILE_S[-1] + np.r_[0, np.cumsum(fast_periods)]

    def profile(time):
        phase = np.interp(time, turns, np.arange(len(turns)))
        return positions(time) / 8 + 0.24 * (1 - np.cos(2 * np.pi * phase))

    count = int((turns[-1] + 1) * RATE / PACKET_SAMPLES)
    native_time = np.arange(-PACKET_SAMPLES, (count - 1) * PACKET_SAMPLES) / RATE
    ends = native_time[PACKET_SAMPLES - 1 :: PACKET_SAMPLES]
    receipts = ends + np.resize([0.03, 0.06, 0.10], len(ends))
    x = 0.028 * profile(native_time)
    y = 0.005 * np.sin(2 * np.pi * 0.08 * native_time)
    z = np.sqrt(1 - x**2 - y**2)
    movement = np.column_stack((x, y, z))
    # Native vibration in the measurement band remains present in the clean comparison.
    vibration = 0.002 * np.sin(2 * np.pi * 11 * native_time[:, None] + [0.2, 0.5, 1])
    clean = (
        np.round((movement + vibration) * 1000).reshape(-1, PACKET_SAMPLES, 3) / 1000
    )
    samples = clean.copy()
    injected = np.zeros(samples.shape[:2], dtype=bool)
    if mode == "interior bursts":
        for starts, width in (
            (np.arange(0, len(samples), 3), 1),
            (np.arange(1, len(samples), 3), 2),
        ):
            sign = (-1.0) ** starts
            native = np.arange(28, 28 + width)
            samples[starts[:, None], native] += sign[:, None, None] * np.array(
                [0.09, 0.05, 0.04]
            )
            injected[starts[:, None], native] = True
    if mode == "persistent displacement":
        chosen = (ends >= 7) & (ends < 10)
        samples[chosen] += np.array([0.013, -0.010, 0.004])

    ticks = np.arange(0.1, turns[-1], 1 / HZ)
    expected = 0.5 + profile(ticks)
    fast = ticks >= turns[0]
    holds = (*FULL_HOLDS_S, *ADJUSTED_HOLDS_S)
    late = [(ticks >= end - 1) & (ticks < end) for _, end in holds]
    targets = np.array([np.median(expected[w]) for w in late])
    reference = spectral_matrices(clean, RATE)
    candidates = [("as measured", samples, np.zeros_like(injected))]
    candidates.extend(
        (name, *repair_packets(samples, *setting))
        for name, setting in zip(LABELS, SETTINGS, strict=True)
    )
    scores = {}
    for label, packet, flags in candidates:
        track, fresh, _ = packet_grid(receipts, packet[:, -12:].mean(axis=1), ticks)
        if not fresh.all():
            raise ValueError("Simulated feedback should cover every tick")
        estimate = 0.5 + track[:, 0] / 0.028
        held = np.array([np.median(estimate[w]) for w in late])
        spectra = spectral_matrices(packet, RATE)
        scores[label] = {
            "samples_repaired": int(flags.sum()),
            "injected_samples_repaired": int((flags & injected).sum()),
            "injected_samples": int(injected.sum()),
            "worst_fourth_second_error": max(
                float(np.max(abs(estimate[w] - expected[w]))) for w in late
            ),
            "worst_fourth_second_motion": max(float(np.ptp(estimate[w])) for w in late),
            "small_adjustment_gain": (
                (held[2:] - held[:2]) / (targets[2:] - targets[:2])
            ).tolist(),
            "fast_r": waveform(expected[fast], estimate[fast])["signed_r"],
            "relative_vibration_matrix_error": float(
                np.linalg.norm(spectra - reference) / np.linalg.norm(reference)
            ),
        }
    return scores


def report(data, replay):
    diagnostics = []

    def build(streams, timeline, parent, tracker, settings):
        return build_levels(streams, timeline, parent, tracker, settings, diagnostics)

    pilots = read_pilots(data, replay, build, chronological=True)
    development, _ = summarize(pilots, development=True, names=NAMES)
    reserved, rests = summarize(pilots, development=False, names=NAMES)
    choices = {
        BASE: development[VIBRATION],
        **{name: development[name] for name in NAMES[2:]},
    }
    selected, eligible = choose(choices, names=tuple(choices))
    width = np.concatenate([r["motion"] for r in rests])
    error = np.concatenate([r["errors"] for r in rests])
    quiet = np.concatenate([r["quiet_samples"] for r in rests])
    repair_effect = abs(quiet - quiet[:, :, 1:2]).max(axis=1)
    for index, name in enumerate(NAMES):
        reserved[name]["quiet_height_and_motion_pass"] = int(
            ((width[:, index] <= PRIMARY) & (error[:, index] <= PRIMARY)).sum()
        )
        reserved[name]["quiet_windows_changed"] = int(
            (repair_effect[:, index] > 1e-10).sum()
        )
        reserved[name]["max_quiet_level_change"] = float(repair_effect[:, index].max())
        reserved[name]["pace"] = pace_in_pilot_rests(rests, index)
    return {
        "development_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "selected": VIBRATION if selected == BASE else selected,
        "eligible": [VIBRATION if name == BASE else name for name in eligible],
        "repair_audit": diagnostics,
        "reserved": reserved,
        "simulation": {
            mode: simulation(mode)
            for mode in ("clean", "interior bursts", "persistent displacement")
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
