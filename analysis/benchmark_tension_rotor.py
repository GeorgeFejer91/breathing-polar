# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "pyxdf==1.17.5"]
# ///
"""Replay measured belt tension through a spring-driven virtual Polar rotor."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_feedback_agreement import score_block
from benchmark_linkage_packets import NS, gravity, replay_packets
from benchmark_optical_linkage import transmitted_travel
from benchmark_pilot_baselines import prepare_baselines, read_recording
from benchmark_polar_correlation import load_trials
from benchmark_straight_back_packets import delivery_clock
from benchmark_uncued_breaths import turns
from check_polar_linkage import level_to_mm
from polar_voluntary_tracker import ThreeLevelCalibration
from reconstruct_pilot_feedback import ROOT
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

SPRING_N_PER_MM = (0.4, 0.6, 0.8)
MIDDLE_N = 10.0
TRAVEL_MM = 20.0
SETUP_MM = np.array([-4.0, 0.0, 4.0])
BENCH_LOW_N = 1.0
BENCH_HIGH_N = 19.0
SMALL_STEP_N = 0.20
RINGDOWN_S = 0.04
SCORE_HZ = 10
SOURCE_HZ = 100
DISPLAY_HZ = 50
PACKET_ROWS = 36
FIXED_PLAY_MM = 0.10
BOX_TIMES = np.array([0, 2, 4, 8, 8.5, 12.5, 14.5, 18.5, 19, 23, 24])
BOX_FORCES = np.array(
    [
        MIDDLE_N,
        MIDDLE_N,
        BENCH_HIGH_N,
        BENCH_HIGH_N,
        BENCH_HIGH_N - SMALL_STEP_N,
        BENCH_HIGH_N - SMALL_STEP_N,
        BENCH_LOW_N,
        BENCH_LOW_N,
        BENCH_LOW_N + SMALL_STEP_N,
        BENCH_LOW_N + SMALL_STEP_N,
        BENCH_LOW_N + SMALL_STEP_N,
    ]
)
HOLDS = ((4, 8), (14.5, 18.5), (8.5, 12.5), (19, 23))


def ideal_travel(force, stiffness):
    return (np.asarray(force) - MIDDLE_N) / stiffness


def travel_stress(force, stiffness, *, play, ringdown, support_degrees=0):
    """Zero-state-shift mechanical stress with unity settled gain and optional play."""
    command = ideal_travel(force, stiffness)
    if ringdown:
        fraction = -np.expm1(-1 / (SOURCE_HZ * ringdown))
        command = command[0] + lfilter(
            [fraction], [1, fraction - 1], command - command[0]
        )
    travel = transmitted_travel(command, play, relaxation=0)
    return travel, travel + ROTOR_RADIUS_MM * np.deg2rad(support_degrees)


def virtual_polar(force, stiffness, *, rate, phase, play, ringdown, support_degrees=0):
    """Read past and present rotor samples on the existing Polar packet code path."""
    real, apparent = travel_stress(
        force, stiffness, play=play, ringdown=ringdown, support_degrees=support_degrees
    )
    index = np.arange(len(force) * rate // SOURCE_HZ) * SOURCE_HZ // rate
    native = gravity(apparent[index])
    native += np.random.default_rng(42).normal(0, 2, native.shape)
    xyz = np.rint(native)
    complete = np.arange(phase + PACKET_ROWS - 1, len(index), PACKET_ROWS)
    sensor_time = complete * NS // rate
    kept, receipt = delivery_clock(sensor_time, "jitter", None)
    samples = xyz[complete[kept, None] + np.arange(1 - PACKET_ROWS, 1)]
    # Independent known masses set the scale. The force waveform is absent from setup.
    markers = np.rint(gravity(SETUP_MM))
    calibration = ThreeLevelCalibration.fit(
        *(np.repeat(row[None, :], 12, axis=0) for row in markers), rotor_axis=True
    )
    clock = np.arange(len(force) * DISPLAY_HZ // SOURCE_HZ) / DISPLAY_HZ
    levels = replay_packets(
        calibration,
        rate,
        sensor_time[kept] + NS,
        receipt,
        samples,
        clock,
        modes=("last 30 ms",),
    )[:, 0]
    predicted = MIDDLE_N + stiffness * level_to_mm(levels, SETUP_MM)
    reached = abs(real[:: SOURCE_HZ // DISPLAY_HZ]) <= TRAVEL_MM
    return clock, np.where(reached, predicted, np.nan)


def summarize_box(force, stiffness, outputs):
    time, response = outputs
    expected = force[:: SOURCE_HZ // DISPLAY_HZ]
    error, late_error, motion, settled = [], [], [], []
    for start, end in HOLDS:
        early = (time >= start) & (time < start + 1)
        late = (time >= end - 1) & (time < end)
        if not np.isfinite(response[early | late]).all():
            return {"all_holds_in_travel": False}
        error.append(float(np.mean(abs(response[early] - expected[early]))))
        late_error.append(float(np.mean(abs(response[late] - expected[late]))))
        motion.append(float(np.ptp(response[late])))
        settled.append(float(np.median(response[late])))
    gain = (np.array(settled[2:]) - settled[:2]) / [-SMALL_STEP_N, SMALL_STEP_N]
    return {
        "all_holds_in_travel": True,
        "worst_first_second_mae_n": max(error),
        "worst_late_height_mae_n": max(late_error),
        "worst_late_width_n": max(motion),
        "high_low_settled_force_n": settled[:2],
        "adjustment_gain": gain.tolist(),
        "n_per_degree": float(stiffness * ROTOR_RADIUS_MM * np.pi / 180),
    }


def box_benchmark(stiffness):
    source_t = np.arange(int(BOX_TIMES[-1] * SOURCE_HZ)) / SOURCE_HZ
    force = np.interp(source_t, BOX_TIMES, BOX_FORCES)
    support = np.where(
        ((source_t >= 6) & (source_t < 8)) | ((source_t >= 16.5) & (source_t < 18.5)),
        2.0,
        0.0,
    )
    cases = (
        ("rigid, 0.03 mm play", 0.03, 0),
        ("rigid, 0.10 mm play", FIXED_PLAY_MM, 0),
        ("rigid, 0.30 mm play", 0.30, 0),
        ("2 degree tilt during holds", FIXED_PLAY_MM, support),
    )
    report = {}
    for name, play, tilt in cases:
        rows = [
            summarize_box(
                force,
                stiffness,
                virtual_polar(
                    force,
                    stiffness,
                    rate=200,
                    phase=phase,
                    play=play,
                    ringdown=RINGDOWN_S,
                    support_degrees=tilt,
                ),
            )
            for phase in (0, 12, 24)
        ]
        if not all(row["all_holds_in_travel"] for row in rows):
            report[name] = {"all_holds_in_travel": False}
            continue
        report[name] = {
            "all_holds_in_travel": True,
            "worst_first_second_mae_n": max(
                row["worst_first_second_mae_n"] for row in rows
            ),
            "worst_late_height_mae_n": max(
                row["worst_late_height_mae_n"] for row in rows
            ),
            "worst_late_width_n": max(row["worst_late_width_n"] for row in rows),
            "median_high_low_settled_force_n": np.median(
                [row["high_low_settled_force_n"] for row in rows], axis=0
            ).tolist(),
            "median_adjustment_gain": np.median(
                [row["adjustment_gain"] for row in rows], axis=0
            ).tolist(),
            "n_per_degree": rows[0]["n_per_degree"],
        }
    return report


def pace_benchmark(stiffness):
    """Challenge the same fixed force calibration with changing depth and pace."""
    starts = np.array([3.0, 13.0, 17.0, 24.5, 28.0])
    depths = np.array([2.0, 5.0, 3.0, 6.0])
    source_t = np.arange(int((starts[-1] + 1) * SOURCE_HZ)) / SOURCE_HZ
    phase = np.interp(source_t, starts, np.arange(len(starts)))
    cycle = np.minimum(np.floor(phase).astype(int), len(depths) - 1)
    force = 3 + depths[cycle] * (1 - np.cos(2 * np.pi * phase)) / 2
    results = {}
    for rate in (100, 200):
        trial_rows = []
        for offset in (0, 12, 24):
            time, estimate = virtual_polar(
                force,
                stiffness,
                rate=rate,
                phase=offset,
                play=FIXED_PLAY_MM,
                ringdown=RINGDOWN_S,
            )
            target = force[:: SOURCE_HZ // DISPLAY_HZ]
            row = []
            for start, end in pairwise(starts):
                inside = (time >= start) & (time < end)
                expected, output = target[inside], estimate[inside]
                found_peak = time[inside][int(np.argmax(output))]
                row.append(
                    [
                        float(np.corrcoef(expected, output)[0, 1]),
                        float(found_peak - (start + end) / 2),
                        float(np.ptp(output) / np.ptp(expected)),
                    ]
                )
            trial_rows.append(row)
        results[f"{rate} Hz"] = np.median(trial_rows, axis=0).tolist()
    return {
        "cycle_duration_s": np.diff(starts).tolist(),
        "depth_n": depths.tolist(),
        "fields": ["r", "peak_delay_s", "depth_gain"],
        "results": results,
    }


def score_trial(force, simulated, fixed_span):
    """Use the original Vernier score times. Ranking cannot exploit fitted clock shifts."""
    good = np.isfinite(simulated)
    record = {"coverage": float(good.mean())}
    if not good.all():
        return record
    r, plv = score_block(np.column_stack((force, force, simulated)), 0)[3:5]
    peak, trough, cycles = turns(
        force, (slice(0, len(force)),), 0.20 * fixed_span, 0.12, 0.7
    )
    for key, indices in (("peak_mae_n", peak), ("trough_mae_n", trough)):
        if len(indices):
            record[key] = float(np.mean(abs(force[indices] - simulated[indices])))
    for key, left, right in (
        ("rise_gain", cycles[:, 0], cycles[:, 1]),
        ("fall_gain", cycles[:, 1], cycles[:, 2]),
    ):
        change = force[right] - force[left]
        valid = abs(change) >= 0.20 * fixed_span
        if valid.any():
            record[key] = float(
                np.median(
                    (simulated[right[valid]] - simulated[left[valid]]) / change[valid]
                )
            )
    return {**record, "r": float(r[-1]), "plv": float(plv[-1])}


def pilot_force_profiles(data, replay):
    trials = [trial for trial in load_trials(replay) if trial.repeat in (5, 6)]
    profiles = []
    all_trial_loads = []
    for pilot, file in enumerate(sorted(data.glob("*/metadata.json")), 1):
        streams = read_recording(file.parent)
        timeline, _ = prepare_baselines(streams)
        time, values, rate = streams["Respiration"]
        if (
            rate != SCORE_HZ
            or not np.isfinite(values[:, 0]).all()
            or np.any(np.diff(time) <= 0)
        ):
            raise ValueError(
                "Expected a finite, monotonically timestamped 10 Hz force stream"
            )
        for _, _, _, start, stop in timeline.windows:
            left, right = np.searchsorted(time, (start, stop))
            all_trial_loads.append(values[left:right, 0])
        selected = [trial for trial in trials if trial.pilot == pilot]
        indices = timeline.trial_indices(selected)
        for trial in selected:
            score_time = timeline.clock[indices[trial.number][trial.score_span]]
            warm_s = 2
            source_sec = np.arange(
                round((score_time[-1] - score_time[0] + warm_s + 0.1) * SOURCE_HZ)
            )
            source_time = score_time[0] - warm_s + source_sec / SOURCE_HZ
            if source_time[0] < time[0] or source_time[-1] > time[-1]:
                raise ValueError(
                    "The engineering replay extends beyond the recorded force"
                )
            source = np.interp(source_time, time, values[:, 0])
            reference = np.interp(score_time, time, values[:, 0])
            span = np.ptp(np.quantile(reference, (0.05, 0.95)))
            profiles.append(
                (score_time - score_time[0] + warm_s, reference, source, span)
            )
    if len(profiles) != 24:
        raise ValueError("Expected 24 reserved waveforms")
    return profiles, np.concatenate(all_trial_loads)


def archived_load_benchmark(profiles, stiffness, *, play=FIXED_PLAY_MM):
    result = {}
    for rate in (100, 200):
        rows = []
        for score_time, reference, force, span in profiles:
            phase_rows = []
            for phase in (0, 12, 24):
                time, response = virtual_polar(
                    force,
                    stiffness,
                    rate=rate,
                    phase=phase,
                    play=play,
                    ringdown=RINGDOWN_S,
                )
                ticks = np.rint(score_time * DISPLAY_HZ).astype(int)
                np.testing.assert_allclose(time[ticks], score_time, atol=1e-8, rtol=0)
                phase_rows.append(score_trial(reference, response[ticks], span))
            rows.append(phase_rows)
        flat = [row for phases in rows for row in phases]
        complete = [phases for phases in rows if all("r" in row for row in phases)]
        keys = (
            "coverage",
            "r",
            "plv",
            "peak_mae_n",
            "trough_mae_n",
            "rise_gain",
            "fall_gain",
        )
        result[f"{rate} Hz"] = {
            "trials": len(rows),
            "fully_covered_trials_all_phases": len(complete),
            "trials_r_ge_0p90_all_phases": sum(
                min(row["r"] for row in phases) >= 0.90 for phases in complete
            ),
            "median": {
                key: float(np.median([row[key] for row in flat if key in row]))
                for key in keys
                if any(key in row for row in flat)
            },
        }
    return result


def report(data, replay):
    profiles, all_trial_loads = pilot_force_profiles(data, replay)
    _, bounds, _, spans = zip(*profiles, strict=True)
    loads = np.concatenate(bounds)
    return {
        "force_drive_is_archived_vernier": True,
        "held_increments_n": SMALL_STEP_N,
        "bench_neutral_n": MIDDLE_N,
        "complete_tracking_loads": {
            "samples": len(all_trial_loads),
            "min_max_n": [
                float(np.min(all_trial_loads)),
                float(np.max(all_trial_loads)),
            ],
            "coverage_with_0p4_n_per_mm_at_8n": float(
                np.mean((all_trial_loads >= 0) & (all_trial_loads <= 16))
            ),
        },
        "pilot_load_p00_p05_p50_p95_p100_n": np.quantile(
            loads, (0, 0.05, 0.5, 0.95, 1)
        ).tolist(),
        "median_trial_p05_p95_span_n": float(np.median(spans)),
        "changing_pace_at_0p6_n_per_mm": pace_benchmark(0.6),
        "designs": {
            str(stiffness): {
                "ideal_unilateral_force_range_n": [
                    max(0, MIDDLE_N - stiffness * TRAVEL_MM),
                    MIDDLE_N + stiffness * TRAVEL_MM,
                ],
                "setup_loads_n": (MIDDLE_N + stiffness * SETUP_MM).tolist(),
                "archived_loads": archived_load_benchmark(profiles, stiffness),
                "bench_loads": box_benchmark(stiffness),
            }
            for stiffness in SPRING_N_PER_MM
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
