# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Apply frozen Polar readouts to the pilots' marked three-minute baselines."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from benchmark_chest_array import SCORE_NAMES, growth_scores
from benchmark_paired_deviations import evaluate
from benchmark_polar_correlation import balanced
from benchmark_polar_only import align_packets, packet_grid, setup_window, spans, unit
from benchmark_tilt_axis import calibration_axis, fixed_readout, gravity_grid
from benchmark_volitional_feedback import (
    NEGATIVE_X,
    OUTCOMES,
    ROOT,
    belt_extrema,
    level,
    project,
    vernier_scores,
)
from benchmark_volitional_gravity import calibrate, corrected_inputs
from benchmark_volitional_smoothing import FAST_CORRECTED, smoothing_candidates
from polar_signal_processing import HZ, ema
from reconstruct_pilot_feedback import belt_calibration, parse_markers, read_recording
from threadpoolctl import threadpool_limits

UNPACED = ("mount_x", "range_pca")
FAST = "control_gravity_fast"
NO_TIMING = "fast_without_timing"


def baseline_intervals(times, labels, cue_times):
    intervals = {}
    for name in ("pre_baseline", "post_baseline"):
        start, stop = [
            times[np.asarray(labels) == f"{name}_{event}"] for event in ("start", "end")
        ]
        if len(start) != 1 or len(stop) != 1 or stop[0] <= start[0]:
            raise ValueError(f"Expected one ordered {name} interval")
        if np.any((cue_times >= start[0]) & (cue_times < stop[0])):
            raise ValueError(f"Target samples present in {name}")
        intervals[name] = (float(start[0]), float(stop[0]))
    if intervals["pre_baseline"][1] >= intervals["post_baseline"][0]:
        raise ValueError("Baseline intervals overlap")
    return intervals


def scaled_belt(clock, stamps, force, calibration):
    values = 0.5 + (force - calibration["center_n"]) / (
        calibration["display_max_n"] - calibration["display_min_n"]
    )
    index = np.searchsorted(stamps, clock, side="left")
    left = np.maximum(0, index - 1)
    right = np.minimum(index, len(stamps) - 1)
    valid = (clock == stamps[right]) | (
        (clock >= stamps[0])
        & (clock <= stamps[-1])
        & (stamps[right] - stamps[left] <= 0.30)
    )
    return np.where(valid, np.interp(clock, stamps, values), np.nan)


@dataclass(frozen=True)
class BaselineTimeline:
    packet: np.ndarray
    xyz: np.ndarray
    range_setup: np.ndarray
    windows: list
    periods: dict
    clock: np.ndarray

    def trial_indices(self, trials):
        starts = {n: begin for n, _, _, begin, _ in self.windows}
        indices = {}
        for t in trials:
            elapsed = starts[t.number] + t.elapsed_ms / 1000
            ix = np.rint((elapsed - self.clock[0]) * HZ).astype(int)
            if not np.allclose(self.clock[ix], elapsed, atol=0.00051, rtol=0):
                raise ValueError(
                    "The trial replay no longer matches the inferred Polar clock"
                )
            indices[t.number] = ix
        return indices


def prepare_baselines(streams):
    """Reconstruct the native Polar timeline and return Vernier separately for scoring."""
    marker, labels, _ = streams["markers"]
    periods = baseline_intervals(marker, labels, streams["stim"][0])
    _, start, end, center, amplitude, windows = parse_markers(marker, labels)
    if (
        end > periods["pre_baseline"][0]
        or periods["pre_baseline"][1] > windows[0][-2]
        or windows[-1][-1] > periods["post_baseline"][0]
    ):
        raise ValueError(
            "Range calibration and paced tracking must precede their respective evaluations"
        )
    packet, xyz = align_packets(*streams["Accelerometer"])
    setup = setup_window(packet, xyz, start, end, 30)
    stop = periods["post_baseline"][1]
    clock = packet[0] + np.arange(round((stop - packet[0]) * HZ) + 2) / HZ
    stamps, force, _ = streams["Respiration"]
    scale = belt_calibration(stamps, force[:, 0], start, end, center, amplitude)
    reference = scaled_belt(clock, stamps, force[:, 0], scale)
    return BaselineTimeline(packet, xyz, setup, windows, periods, clock), reference


def score_reserved(trials, estimates, methods):
    """Use the same original score spans for the full and matched-repeat comparisons."""
    per_trial = []
    for t in trials:
        waves = estimates[t.pilot, t.number][t.score_span]
        if not np.isfinite(waves).all():
            raise ValueError("Incomplete Polar coverage on a reserved trial")
        per_trial.append(vernier_scores(t.references[t.score_span, 1], waves))
    absolute = {}
    for label, pilots in (("balanced", (1, 2)), ("pilot1", (1,)), ("pilot2", (2,))):
        selected = [i for i, t in enumerate(trials) if t.pilot in pilots]
        scores = balanced(np.asarray(per_trial), trials, selected)
        absolute[label] = {
            "trials": len(selected),
            "ticks": sum(
                len(trials[i].elapsed_ms[trials[i].score_span]) for i in selected
            ),
            "methods": {
                name: dict(zip(OUTCOMES, row.tolist(), strict=True))
                for name, row in zip(methods, scores, strict=True)
            },
        }
    difference = evaluate(trials, estimates, methods)
    return absolute, {k: difference[k] for k in ("balanced", "pilots")}


def range_only(packet, xyz, setup_xyz, clock):
    """Two signed uncued readouts using the earlier range capture alone."""
    setup = ema(setup_xyz, 0.2)
    calibrated = unit(setup)
    center = unit(calibrated.mean(axis=0))
    _, _, principal = np.linalg.svd(
        calibrated - calibrated.mean(axis=0), full_matrices=False
    )
    axis = principal[0] if principal[0] @ NEGATIVE_X >= 0 else -principal[0]
    samples, valid, _ = packet_grid(packet, xyz, clock)
    filtered = np.full_like(samples, np.nan)
    for part in spans(valid):
        filtered[part] = ema(samples[part], 0.2)
    result = {}
    for name, direction in zip(UNPACED, (NEGATIVE_X, axis), strict=True):
        tangent = unit(direction - (direction @ center) * center)
        low, high = np.quantile(project(setup, tangent, True, center), (0.05, 0.95))
        result[name] = level(project(filtered, tangent, True, center), low, high)
    return result


def final_readouts(packet, xyz, setup, windows, clock, raw, stop):
    """At the final baseline, carry forward the weights already in use for trial 36."""
    radius, _, directions = calibrate(packet, xyz, raw, windows[0][-2])
    corrected, anchors = corrected_inputs(
        xyz, setup, directions["between packets"], radius, 1
    )
    timing_windows = [*windows[:-1], (*windows[-1][:-1], stop)]
    bank = smoothing_candidates(
        packet,
        corrected,
        anchors,
        timing_windows,
        clock,
        filters=[FAST_CORRECTED[:3]],
        penalties=[FAST_CORRECTED[3], None],
        gains=[FAST_CORRECTED[4]],
    )
    no_timing = (*FAST_CORRECTED[:3], None, *FAST_CORRECTED[4:])
    return {FAST: bank[FAST_CORRECTED], NO_TIMING: bank[no_timing]}


def baseline_setup_readouts(packet, xyz, range_setup, clock, start):
    """Learn a direction only from the first minute of available baseline motion."""
    orientations, valid = gravity_grid(packet, xyz, clock, 0.2)
    training = (clock >= start) & (clock < start + 60)
    if training.sum() != 60 * HZ or not valid[training].all():
        raise ValueError("The first baseline minute needs continuous Polar setup data")
    setup = orientations[training]
    range_axes = unit(ema(range_setup, 0.2))
    result = {}
    for label, penalty in (("band", None), ("motion_penalized", 0.10)):
        axis = calibration_axis(setup, penalty)
        if axis @ NEGATIVE_X < 0:
            axis = -axis
        # Compare using the original range versus a quiet-breath calibration span.
        for scale, anchors in (("range_scale", range_axes), ("rest_scale", setup)):
            mapped = fixed_readout(orientations, anchors, axis)
            result[f"{label}_{scale}"] = np.where(clock >= start + 60, mapped, np.nan)
    return result


def measure(reference, estimates):
    common = np.isfinite(reference) & np.isfinite(estimates).all(axis=1)
    # Do not let intervals on either side of missing data contribute a false breath.
    regions = tuple(spans(common))
    if len(regions) != 1 or regions[0].stop - regions[0].start < 30 * HZ:
        raise ValueError(
            "Expected one continuous shared baseline window of at least 30 seconds"
        )
    ref, waves = reference[common], estimates[common]
    scores = growth_scores(ref, waves)
    width = np.ptp(np.quantile(ref, (0.05, 0.95)))
    maxima, _ = belt_extrema(ref, width)
    if len(maxima) < 3:
        raise ValueError("Too few reference peaks for inter-breath intervals")
    seconds = np.diff(maxima) / HZ
    methods = []
    for wave, values in zip(waves.T, scores, strict=True):
        error = wave - ref
        methods.append(
            {
                **dict(zip(SCORE_NAMES, values.tolist(), strict=True)),
                "mean_level_difference": float(np.mean(error)),
            }
        )
    return {
        "ticks": len(common),
        "shared_ticks": int(common.sum()),
        "reference_5_to_95_span": float(width),
        "reference_peak_intervals": len(seconds),
        "reference_interval_s_p10_median_p90": np.quantile(
            seconds, [0.1, 0.5, 0.9]
        ).tolist(),
    }, methods


def analyze(streams):
    timeline, belt = prepare_baselines(streams)
    packet, xyz, setup = timeline.packet, timeline.xyz, timeline.range_setup
    clock, periods = timeline.clock, timeline.periods
    baseline_start, baseline_end = periods["pre_baseline"]
    final = periods["post_baseline"][1]
    estimates = range_only(packet, xyz, setup, clock)
    estimates.update(
        final_readouts(
            packet,
            xyz,
            {30: setup},
            timeline.windows,
            clock,
            streams["Accelerometer"][1],
            final,
        )
    )
    quiet_setup = baseline_setup_readouts(packet, xyz, setup, clock, baseline_start)
    report, plots = {}, {}
    for phase, (begin, stop) in periods.items():
        selected = (clock >= begin) & (clock < stop)
        names = UNPACED if phase == "pre_baseline" else tuple(estimates)
        waves = np.column_stack([estimates[name][selected] for name in names])
        info, scores = measure(belt[selected], waves)
        report[phase] = {**info, "methods": dict(zip(names, scores, strict=True))}
        plots[phase] = (
            clock[selected] - begin,
            belt[selected],
            dict(zip(names, waves.T, strict=True)),
        )
    for phase, (begin, stop) in (
        ("pre_baseline_after_setup", (baseline_start + 60, baseline_end)),
        ("post_baseline", periods["post_baseline"]),
    ):
        selected = (clock >= begin) & (clock < stop)
        sources = {**{name: estimates[name] for name in UNPACED}, **quiet_setup}
        info, scores = measure(
            belt[selected], np.column_stack([v[selected] for v in sources.values()])
        )
        entry = report.setdefault(phase, {**info, "methods": {}})
        entry["methods"].update(zip(sources, scores, strict=True))
    return report, plots


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    args = cli.parse_args()
    folders = sorted(args.data.glob("*/metadata.json"))
    if len(folders) != 2:
        raise ValueError("Expected two original Polar pilot exports")
    with threadpool_limits(1):
        results = [analyze(read_recording(file.parent)) for file in folders]
    print(json.dumps([report for report, _ in results], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
