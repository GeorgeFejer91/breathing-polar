# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0"]
# ///
"""Score recorded Polar and display control against simultaneous Vernier effort."""

import argparse
import csv
import json
import re
from collections import defaultdict
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from polar_box_cues import BOX_PHASE_S, BOX_PHASES
from polar_packet_readout import UNCORRECTED_SENSOR_SOURCE
from polar_paired_readout import ROTOR_COMPARISON_SOURCES
from polar_pose_step import POSE_MIDPOINT_MODE, POSE_STEP_MODES, POSE_STEP_SIDE
from polar_posture_correction import POSTURE_MODE, check_posture_levels
from polar_rest_adjustment import REST_GAIN_EPOCH, REST_GAIN_MODES
from polar_voluntary_tracker import (
    COMPARISON_MODES,
    ORDER_BALANCED_MODE,
    PACKET_MODES,
    UPRIGHT_COMPARISON_MODE,
)
from respiratory_turns import ordered_pairs
from scipy.signal import find_peaks
from waveform_agreement import wave_metrics
from wearer_control_identity import verify_scoring_recording

SOURCES = ("vernier", "polar", "display")
COMPARISON_SOURCES = tuple(
    dict.fromkeys(
        source
        for labels in COMPARISON_MODES.values()
        for source in labels
        if source != POSE_STEP_SIDE
    )
)
REFERENCE_GAP_S = 0.25
FLOAT_TOLERANCE = 1e-9
ARRIVAL_FRACTION = 0.25
SIGNED_HOLD_S = 4.0
BOX_SEQUENCE_S = BOX_PHASE_S * 4
PACE_CHANGE_S = 1.0
PACE_TURN_TOLERANCE_S = 1.0


def load_samples(path):
    rows = {
        name: []
        for name in (
            *SOURCES,
            *COMPARISON_SOURCES,
            *ROTOR_COMPARISON_SOURCES,
            UNCORRECTED_SENSOR_SOURCE,
            REST_GAIN_EPOCH,
        )
    }
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["time_s", "source", "level", "clipped"]:
            raise ValueError("Expected time_s,source,level,clipped")
        for row in reader:
            time = float(row["time_s"])
            level = float(row["level"]) if row["level"] else np.nan
            source, clipped = row["source"], row["clipped"]
            if (
                not np.isfinite(time)
                or (row["level"] and not np.isfinite(level))
                or source not in rows
            ):
                raise ValueError(f"Invalid observation at line {reader.line_num}")
            allowed = {"0", "1"} if source == "display" and np.isfinite(level) else {""}
            if clipped not in allowed:
                raise ValueError(f"Invalid clipping flag at line {reader.line_num}")
            rows[source].append((time, level, clipped == "1"))
    result = {}
    for source, data in rows.items():
        if source not in SOURCES and not data:
            continue
        array = np.asarray(data, dtype=float).reshape(-1, 3)
        if np.any(np.diff(array[:, 0]) <= 0):
            raise ValueError(f"{source} timestamps must increase")
        result[source] = array
    return result


def observed_at(samples, time, max_age):
    """Use only the last recorded output that had already appeared on the shared clock."""
    if not len(samples):
        return np.full(len(time), np.nan)
    previous = np.searchsorted(samples[:, 0], time, side="right") - 1
    sample = samples[np.maximum(previous, 0)]
    fresh = (previous >= 0) & (time - sample[:, 0] <= max_age + FLOAT_TOLERANCE)
    return np.where(fresh, sample[:, 1], np.nan)


def waveform(reference, estimate):
    usable = np.isfinite(reference)
    paired = usable & np.isfinite(estimate)
    ref, pred = reference[paired], estimate[paired]
    agreement = wave_metrics(ref, pred) if len(ref) else None
    r = None
    if len(ref) >= 3 and np.ptp(ref) > 1e-10 and np.ptp(pred) > 1e-10:
        r = float(np.corrcoef(ref, pred)[0, 1])
    return {
        "reference_samples": int(usable.sum()),
        "matched_samples": int(paired.sum()),
        "coverage": float(paired.sum() / usable.sum()) if usable.any() else None,
        "signed_r": r,
        "level_rmse": agreement["rmse"] if agreement else None,
        "level_bias": agreement["bias"] if agreement else None,
        "ccc": agreement["ccc"]
        if len(ref) >= 2 and np.isfinite(agreement["ccc"])
        else None,
    }


def cycle_intervals(time, waveform, min_excursion, max_gap, *, between=None):
    """Find complete trough–peak–trough cycles within continuous observations."""
    cycles = []
    good = np.flatnonzero(np.isfinite(waveform))
    broken = (np.diff(good) != 1) | (np.diff(time[good]) > max_gap)
    if between is not None:
        broken |= ~between[good[1:] - 1]
    cuts = np.flatnonzero(broken) + 1
    for region in np.split(good, cuts):
        if len(region) < 3:
            continue
        trace = waveform[region]
        maxima = find_peaks(trace, prominence=min_excursion)[0]
        minima = find_peaks(-trace, prominence=min_excursion)[0]
        for left, right in pairwise(minima):
            inner = maxima[(maxima > left) & (maxima < right)]
            if len(inner) == 1:
                cycles.append((region[left], region[inner[0]], region[right]))
    return np.asarray(cycles, dtype=int).reshape(-1, 3)


def cycle_landmarks(time, waveform, min_excursion, max_gap, *, between=None):
    """Derive phase only inside full trough–peak–trough cycles."""
    phase = np.full(len(time), np.nan)
    troughs, peaks, ends = cycle_intervals(
        time, waveform, min_excursion, max_gap, between=between
    ).T
    for left, peak, right in zip(troughs, peaks, ends, strict=True):
        phase[left : right + 1] = np.interp(
            time[left : right + 1], time[[left, peak, right]], [0, np.pi, 2 * np.pi]
        )
    return phase, (time[ends] - time[troughs]).tolist(), peaks, troughs


def cycle_score(
    time, reference, estimate, min_excursion, *, max_gap=REFERENCE_GAP_S, between=None
):
    """Pair independent phase estimates on the original clock without filling gaps."""
    ref_phase, ref_periods, peaks, troughs = cycle_landmarks(
        time, reference, min_excursion, max_gap
    )
    phase, periods, _, _ = cycle_landmarks(
        time, estimate, min_excursion, max_gap, between=between
    )
    valid_ref = np.isfinite(ref_phase)
    common = valid_ref & np.isfinite(phase)
    mean_angle = (
        np.exp(1j * (phase[common] - ref_phase[common])).mean()
        if common.any()
        else None
    )
    error = np.abs(estimate - reference)
    peaks_error = error[peaks[np.isfinite(error[peaks])]]
    troughs_error = error[troughs[np.isfinite(error[troughs])]]
    return {
        "reference_cycles": len(ref_periods),
        "estimated_cycles": len(periods),
        "phase_samples": int(common.sum()),
        "phase_coverage": float(common.sum() / valid_ref.sum())
        if valid_ref.any()
        else None,
        "phase_locking": float(np.abs(mean_angle)) if mean_angle is not None else None,
        "mean_phase_offset_degrees": float(np.angle(mean_angle, deg=True))
        if mean_angle is not None
        else None,
        "reference_median_bpm": float(60 / np.median(ref_periods))
        if ref_periods
        else None,
        "estimated_median_bpm": float(60 / np.median(periods)) if periods else None,
        "peak_mae": float(np.mean(peaks_error)) if len(peaks_error) else None,
        "trough_mae": float(np.mean(troughs_error)) if len(troughs_error) else None,
    }


def turn_level_errors(reference, estimate, indices):
    error = estimate[indices] - reference[indices]
    return {
        "matched_turns": len(error),
        "mean_signed_error": float(error.mean()) if len(error) else None,
        "mean_absolute_error": float(np.abs(error).mean()) if len(error) else None,
    }


def cycle_depth_agreement(reference, estimate, cycles, min_excursion, *, between=None):
    """Measure signed rises and falls between Vernier turns with complete coverage."""
    left, peak, right = cycles.T
    expected = np.column_stack(
        (reference[peak] - reference[left], reference[peak] - reference[right])
    )
    eligible = (expected >= min_excursion).all(axis=1)
    covered = np.array(
        [
            np.isfinite(estimate[a : b + 1]).all()
            and (between is None or between[a:b].all())
            for a, b in zip(left, right, strict=True)
        ],
        dtype=bool,
    )
    matched = eligible & covered
    level = np.column_stack(
        (estimate[peak] - estimate[left], estimate[peak] - estimate[right])
    )[matched]
    target = expected[matched]
    depth = waveform(target.mean(axis=1), level.mean(axis=1))
    median_gain = (
        np.median(level / target, axis=0).tolist() if matched.any() else (None, None)
    )
    return {
        "eligible_cycles": int(eligible.sum()),
        "complete_cycles": int(matched.sum()),
        "signed_depth_r": depth["signed_r"],
        "depth_rmse": depth["level_rmse"],
        "rises_same_direction": int((level[:, 0] > 0).sum()),
        "falls_same_direction": int((level[:, 1] > 0).sum()),
        "median_rise_gain": median_gain[0],
        "median_fall_gain": median_gain[1],
        "peak_levels": turn_level_errors(reference, estimate, peak[matched]),
        "trough_levels": turn_level_errors(
            reference, estimate, np.unique(cycles[matched][:, (0, 2)])
        ),
    }


def native_pace_changes(time, reference_cycles, raw, min_excursion, max_age):
    """Compare neighboring Vernier periods with cycles on native output timestamps."""
    stamps, values, _ = raw.T
    output_cycles = cycle_intervals(stamps, values, min_excursion, max_age)
    troughs = ordered_pairs(
        np.unique(reference_cycles[:, (0, 2)]),
        np.unique(output_cycles[:, (0, 2)]),
        time,
        PACE_TURN_TOLERANCE_S,
        output_time=stamps,
    )
    peaks = ordered_pairs(
        reference_cycles[:, 1],
        output_cycles[:, 1],
        time,
        PACE_TURN_TOLERANCE_S,
        output_time=stamps,
    )
    actual_cycles = set(map(tuple, output_cycles))
    changes = []
    unchanged_measurable = false_changes = 0
    for (a, high1, b), (shared, high2, c) in pairwise(reference_cycles):
        if b != shared:
            continue
        before, after = float(time[b] - time[a]), float(time[c] - time[b])
        change = after - before
        first = (troughs.get(a), peaks.get(high1), troughs.get(b))
        second = (troughs.get(b), peaks.get(high2), troughs.get(c))
        matched = first in actual_cycles and second in actual_cycles
        covered = continuous_output(raw, time[a], time[c], max_age)
        output = None
        if matched and covered:
            i, j, k = first[0], first[2], second[2]
            earlier, later = float(stamps[j] - stamps[i]), float(stamps[k] - stamps[j])
            output = (earlier, later, float(stamps[j] - time[b]))
        if abs(change) < PACE_CHANGE_S - FLOAT_TOLERANCE:
            if output is not None:
                unchanged_measurable += 1
                false_changes += (
                    abs(output[1] - output[0]) >= PACE_CHANGE_S - FLOAT_TOLERANCE
                )
            continue

        output_change = None if output is None else output[1] - output[0]
        if not covered:
            outcome = "output_unavailable"
        elif output is None:
            outcome = "turns_unmatched"
        elif abs(output_change) < PACE_CHANGE_S - FLOAT_TOLERANCE:
            outcome = "change_below_minimum"
        elif output_change * change < 0:
            outcome = "reversed"
        else:
            outcome = "recovered"
        changes.append(
            {
                "middle_trough_s": float(time[b]),
                "end_s": float(time[c]),
                "direction": "faster" if change < 0 else "slower",
                "reference_period_before_s": before,
                "reference_period_after_s": after,
                "reference_period_change_s": change,
                "output_period_before_s": None if output is None else output[0],
                "output_period_after_s": None if output is None else output[1],
                "output_period_change_s": output_change,
                "change_turn_delay_s": None if output is None else output[2],
                "outcome": outcome,
            }
        )
    return {
        "minimum_change_s": PACE_CHANGE_S,
        "turn_tolerance_s": PACE_TURN_TOLERANCE_S,
        "eligible": len(changes),
        "measurable": sum(row["output_period_change_s"] is not None for row in changes),
        "recovered": sum(row["outcome"] == "recovered" for row in changes),
        "unchanged_measurable": unchanged_measurable,
        "false_changes": false_changes,
        "changes": changes,
    }


def transition(time, reference, estimate, min_excursion, *, raw=None, max_age=None):
    """Measure same-time endpoint gain and arrival at 25% of the measured Vernier movement."""
    result = waveform(reference, estimate)
    result.update(arrival_delay_s=None, reference_arrival_s=None, output_arrival_s=None)
    if len(time) < 3 or not np.isfinite(reference[[0, -1]]).all():
        return dict(
            result,
            outcome="reference_unavailable",
            arrival_status="reference_unavailable",
        )
    delta = reference[-1] - reference[0]
    if abs(delta) < min_excursion:
        return dict(
            result,
            outcome="reference_change_below_minimum",
            arrival_status="reference_change_below_minimum",
            reference_change=float(delta),
        )
    result.update(
        direction="rise" if delta > 0 else "fall", reference_change=float(delta)
    )
    fraction = ARRIVAL_FRACTION - FLOAT_TOLERANCE
    if reference_complete(time, reference, time[0], time[-1]):
        ref_cross = np.flatnonzero((reference - reference[0]) / delta >= fraction)
        result["reference_arrival_s"] = float(time[ref_cross[0]])
    if not np.isfinite(estimate[[0, -1]]).all():
        return dict(
            result, outcome="output_unavailable", arrival_status="output_unavailable"
        )

    gain = (estimate[-1] - estimate[0]) / delta
    status = (
        "reversed"
        if gain < 0
        else "missed"
        if gain < ARRIVAL_FRACTION - FLOAT_TOLERANCE
        else "same_direction"
    )
    result.update(outcome=status, control_gain=float(gain))
    if result["reference_arrival_s"] is None:
        return dict(result, arrival_status="reference_discontinuous")

    output_time, output_levels = time, estimate
    if raw is not None:
        if not continuous_output(raw, time[0], time[-1], max_age):
            return dict(result, arrival_status="output_discontinuous")
        first, stop = np.searchsorted(raw[:, 0], (time[0], time[-1]), side="right")
        output_time, output_levels, _ = raw[first:stop].T
    elif not np.isfinite(estimate).all():
        return dict(result, arrival_status="output_discontinuous")

    crossings = np.flatnonzero((output_levels - estimate[0]) / delta >= fraction)
    if not len(crossings):
        return dict(result, arrival_status="threshold_not_reached")
    arrival = float(output_time[crossings[0]])
    return dict(
        result,
        arrival_status="measured",
        output_arrival_s=arrival,
        arrival_delay_s=arrival - result["reference_arrival_s"],
    )


def preceding_hold(events, rejected, release):
    """Link an operator-marked release to the previous reviewed opportunity."""
    release_start = float(release["start_s"])
    prior = max(
        (
            event
            for event in events
            if event is not release and float(event["start_s"]) <= release_start
        ),
        key=lambda event: float(event["start_s"]),
        default=None,
    )
    if prior is None or prior["kind"] != "hold":
        return {"status": "no_preceding_hold"}
    hold_end = float(prior["end_s"])
    gap = release_start - hold_end
    if gap < -FLOAT_TOLERANCE:
        status = "hold_overlaps_release"
    elif any(
        hold_end <= float(row.get("start_mark_s", release_start)) < release_start
        for row in rejected
    ):
        status = "intervening_rejected_opportunity"
    elif prior["airflow_verified"] is not True:
        status = "preceding_hold_unverified"
    else:
        status = "after_verified_hold"
    return {
        "status": status,
        "hold_label": prior["label"],
        "hold_end_s": hold_end,
        "gap_s": gap,
    }


def hold(time, reference, estimate):
    result = waveform(reference, estimate)
    pair = np.isfinite(reference) & np.isfinite(estimate)
    ref, pred = reference[pair], estimate[pair]
    if len(pred) < 3:
        return result
    clock = time[pair]
    early = clock <= time[0] + 0.5
    late = clock >= time[-1] - 0.5
    drift = {}
    if early.any() and late.any():
        drift = {
            "signed_drift": float(np.median(pred[late]) - np.median(pred[early])),
            "reference_signed_drift": float(
                np.median(ref[late]) - np.median(ref[early])
            ),
        }
    errors = pred - ref
    return {
        **result,
        "mean_signed_level_error": float(np.mean(errors)),
        "level_mae": float(np.mean(np.abs(errors))),
        **drift,
        "reference_motion_range": float(np.ptp(np.quantile(ref, [0.05, 0.95]))),
        "output_motion_range": float(np.ptp(np.quantile(pred, [0.05, 0.95]))),
        "tracking_error_range": float(np.ptp(np.quantile(errors, [0.05, 0.95]))),
    }


def interval(record, time, within=None):
    start, end = float(record["start_s"]), float(record["end_s"])
    if not np.isfinite([start, end]).all() or start >= end:
        raise ValueError("Each interval needs finite, increasing bounds")
    if within and (start < within[0] or end > within[1]):
        raise ValueError("Event lies outside its block")
    return (start, end), (time >= start - FLOAT_TOLERANCE) & (
        time <= end + FLOAT_TOLERANCE
    )


def depth_order(events, source, min_excursion):
    """Count when a larger belt move produces a larger same-direction output."""
    groups = {"rise": [], "fall": []}
    for event in events:
        if event["kind"] != "transition":
            continue
        measurement = event["outputs"][source]
        if "direction" in measurement:
            groups[measurement["direction"]].append(measurement)
    summary = {}
    for direction, moves in groups.items():
        counts = {"eligible_pairs": 0, "ordered_pairs": 0, "unavailable_pairs": 0}
        moves.sort(key=lambda row: abs(row["reference_change"]))
        for small, large in combinations(moves, 2):
            low, high = abs(small["reference_change"]), abs(large["reference_change"])
            if high - low < min_excursion:
                continue
            counts["eligible_pairs"] += 1
            if "control_gain" not in small or "control_gain" not in large:
                counts["unavailable_pairs"] += 1
            elif (
                large["control_gain"] * high > small["control_gain"] * low
                and small["control_gain"] > 0
            ):
                counts["ordered_pairs"] += 1
        summary[direction] = counts
    return summary


def continuous_output(raw, start, end, max_age, *, include_end=True):
    """Include blank emissions and stale gaps even between two Vernier ticks."""
    stamp = raw[:, 0]
    first = np.searchsorted(stamp, start, side="right") - 1
    stop = np.searchsorted(stamp, end, side="right" if include_end else "left")
    if first < 0:
        return False
    selected = raw[first:stop]
    return bool(
        np.isfinite(selected[:, 1]).all()
        and np.all(np.diff(np.r_[selected[:, 0], end]) <= max_age + FLOAT_TOLERANCE)
    )


def reference_complete(time, reference, start, end):
    return bool(
        len(time) >= 3
        and np.isfinite(reference).all()
        and np.max(np.diff(np.r_[start, time, end]))
        <= REFERENCE_GAP_S + FLOAT_TOLERANCE
    )


def beyond_setup(time, reference, samples, output, start, end, max_age, min_excursion):
    complete = reference_complete(time, reference, start, end)
    changes = []
    if not complete:
        return {"reference_complete": False, "changes": changes}

    for side, anchor, sign in (("low", 0.0, -1), ("high", 1.0, 1)):
        outside = np.flatnonzero(sign * (reference - anchor) >= -FLOAT_TOLERANCE)
        cuts = np.flatnonzero(np.diff(outside) != 1) + 1
        for region in np.split(outside, cuts):
            if len(region) < 3:
                continue
            first, last = region[[0, -1]]
            change = reference[last] - reference[first]
            if abs(change) < min_excursion - FLOAT_TOLERANCE:
                continue
            begin, finish = float(time[first]), float(time[last])
            extreme = last if sign * change > 0 else first
            responses = {}
            for name, estimate in output.items():
                raw = samples[name]
                available = continuous_output(raw, begin, finish, max_age) and bool(
                    np.isfinite(estimate[region]).all()
                )
                response = {
                    "continuous": available,
                    "signed_gain": float((estimate[last] - estimate[first]) / change)
                    if available
                    else None,
                    "level_at_reference_extreme": float(estimate[extreme])
                    if available
                    else None,
                    "crossed_anchor_at_reference_extreme": bool(
                        sign * (estimate[extreme] - anchor) > FLOAT_TOLERANCE
                    )
                    if available
                    else None,
                }
                if name == "display":
                    before, stop = np.searchsorted(
                        raw[:, 0], (begin, finish), side="right"
                    )
                    response["logged_clipped_frames"] = int(
                        np.count_nonzero(raw[max(0, before - 1) : stop, 2])
                    )
                responses[name] = response
            changes.append(
                {
                    "side": side,
                    "direction": "rise" if change > 0 else "fall",
                    "start_s": begin,
                    "end_s": finish,
                    "reference_change": float(change),
                    "reference_extreme": float(reference[extreme]),
                    "outputs": responses,
                }
            )
    return {"reference_complete": True, "changes": changes}


def hold_seconds(start, time, reference, output, samples, max_age):
    """Score the first and fourth seconds without including the following movement."""
    windows = {}
    for label, offset in (("first_second", 0), ("last_second", SIGNED_HOLD_S - 1)):
        begin, end = start + offset, start + offset + 1
        lo, hi = np.searchsorted(time, (begin, end))
        take = slice(lo, hi)
        ref = reference[take]
        valid = np.isfinite(ref)
        reference_samples = int(valid.sum())
        complete_reference = reference_complete(time[take], ref, begin, end)
        outputs = {}
        for name, estimate in output.items():
            values = estimate[take]
            matched = int(np.sum(np.isfinite(values) & valid))
            complete = (
                complete_reference
                and matched == reference_samples
                and continuous_output(
                    samples[name], begin, end, max_age, include_end=False
                )
            )
            reading = {
                "matched_samples": matched,
                "coverage": matched / reference_samples if reference_samples else None,
                "complete": complete,
                "median_level": float(np.median(values)) if complete else None,
                "absolute_error_p95": float(np.quantile(abs(values - ref), 0.95))
                if complete
                else None,
                "signed_error_median": float(np.median(values - ref))
                if complete
                else None,
            }
            if name == "display":
                raw = samples[name]
                first, stop = np.searchsorted(raw[:, 0], (begin, end))
                reading["logged_clipped_frames"] = int(
                    np.count_nonzero(raw[first:stop, 2])
                )
            outputs[name] = reading
        windows[label] = {
            "start_s": begin,
            "end_s": end,
            "reference_samples": reference_samples,
            "reference_complete": complete_reference,
            "reference_median_level": float(np.median(ref))
            if complete_reference
            else None,
            "outputs": outputs,
        }
    return windows


def plateau_reading(values, complete):
    valid = np.isfinite(values)
    return {
        "finite_samples": int(valid.sum()),
        "complete": bool(complete),
        "level": float(np.median(values)) if complete else None,
        "motion_range": float(np.ptp(np.quantile(values, [0.05, 0.95])))
        if complete
        else None,
    }


def signed_plateau_contrast(
    events, samples, time, reference, output, settle, max_age, min_excursion
):
    """Compare equally weighted, airflow-verified high and low hold levels within one block."""
    holds = []
    for event in events:
        label = event["label"]
        match = re.fullmatch(r"(high|low)(?:-[0-9]+)?", str(label).strip().lower())
        if event["kind"] != "hold" or match is None:
            continue
        begin, finish = event["start_s"], event["end_s"]
        row = {
            "state": match[1],
            "label": label,
            "start_s": begin,
            "end_s": finish,
            "airflow_verified": event["airflow_verified"],
        }
        holds.append(row)
        if not event["airflow_verified"]:
            row["status"] = "airflow_unverified"
            continue
        if finish - begin < SIGNED_HOLD_S - FLOAT_TOLERANCE:
            row["status"] = "shorter_than_four_seconds"
            continue
        end = begin + SIGNED_HOLD_S
        start = min(begin + settle, end)
        row.update(window_start_s=start, window_end_s=end)
        first, stop = np.searchsorted(time, (start, end))
        selected = slice(first, stop)
        clock, ref = time[selected], reference[selected]
        complete = reference_complete(clock, ref, start, end)
        row["status"] = "eligible"
        row["reference_ticks"] = len(clock)
        row["vernier"] = plateau_reading(ref, complete)
        for name, estimate in output.items():
            values = estimate[selected]
            covered = bool(
                complete
                and np.isfinite(values).all()
                and continuous_output(
                    samples[name], start, end, max_age, include_end=False
                )
            )
            row[name] = plateau_reading(values, covered)

    eligible = [row for row in holds if row["status"] == "eligible"]
    # Never count the same measured time twice if reviewed holds overlap.
    ordered = sorted(row["start_s"] for row in eligible)
    overlap = any(b - a < SIGNED_HOLD_S - FLOAT_TOLERANCE for a, b in pairwise(ordered))
    sources = {}
    for name in ("vernier", *output):
        states = {}
        for state in ("high", "low"):
            annotated = [row for row in holds if row["state"] == state]
            bouts = [row for row in eligible if row["state"] == state]
            complete = [row[name] for row in bouts if row[name]["complete"]]
            states[state] = {
                "annotated": len(annotated),
                "airflow_verified": sum(row["airflow_verified"] for row in annotated),
                "eligible": len(bouts),
                "complete": len(complete),
                "median_level": float(np.median([r["level"] for r in complete]))
                if complete
                else None,
                "median_motion_range": float(
                    np.median([r["motion_range"] for r in complete])
                )
                if complete
                else None,
            }
        reason = None
        separation = None
        if any(s["eligible"] == 0 for s in states.values()):
            reason = "missing_eligible_state"
        elif settle >= SIGNED_HOLD_S:
            reason = "settling_consumes_four_seconds"
        elif overlap:
            reason = "overlapping_hold_windows"
        elif any(s["complete"] < s["eligible"] for s in states.values()):
            reason = (
                "reference_coverage_incomplete"
                if name == "vernier"
                else "output_coverage_incomplete"
            )
        else:
            separation = states["high"]["median_level"] - states["low"]["median_level"]
        if name == "vernier" and separation is not None:
            if separation < 0:
                reason = "reference_separation_reversed"
            elif separation < min_excursion:
                reason = "reference_separation_below_minimum"
        reading = {
            "states": states,
            "high_minus_low": separation,
            "unavailable_reason": reason,
        }
        if name != "vernier":
            ref = sources["vernier"]
            reading["unavailable_reason"] = ref["unavailable_reason"] or reason
            reading["signed_gain"] = (
                separation / ref["high_minus_low"]
                if reading["unavailable_reason"] is None
                else None
            )
        sources[name] = reading
    return {"holds": holds, "sources": sources}


def box_hold_sources(result, cue, rest):
    contrast = result["signed_plateau_contrast"]
    holds = sorted(
        (row for row in contrast["holds"] if row["status"] == "eligible"),
        key=lambda row: row["start_s"],
    )
    if [row["state"] for row in holds] != ["high", "low"] or not all(
        cue - FLOAT_TOLERANCE <= row["start_s"] < rest for row in holds
    ):
        return {}
    return contrast["sources"]


def reference_depth_status(smaller, larger, extra, min_excursion):
    if extra is None:
        return "reference_holds_unavailable"
    if min(smaller, larger) < 0:
        return "reference_hold_order_reversed"
    if extra <= -min_excursion:
        return "larger_request_reversed"
    if extra < min_excursion:
        return "reference_depth_difference_below_minimum"
    return "reference_depth_increased"


def paired_held_depth(smaller, larger, sources, min_excursion):
    held = {}
    for source in ("vernier", *sources):
        first, second = smaller.get(source, {}), larger.get(source, {})
        first_depth, second_depth = (
            first.get("high_minus_low"),
            second.get("high_minus_low"),
        )
        complete = first_depth is not None and second_depth is not None
        row = held[source] = {
            f"{name}_change": second["states"][name]["median_level"]
            - first["states"][name]["median_level"]
            if complete
            else None
            for name in ("high", "low")
        }
        extra = row["extra_excursion"] = (
            second_depth - first_depth if complete else None
        )
        if source == "vernier":
            row["status"] = reference_depth_status(
                first_depth, second_depth, extra, min_excursion
            )
            continue
        ref = held["vernier"]
        row["status"] = ref["status"]
        eligible = complete and ref["status"] == "reference_depth_increased"
        gain = extra / ref["extra_excursion"] if eligible else None
        row["signed_gain"] = gain
        for name in ("high", "low"):
            key = f"{name}_change"
            row[f"{name}_signed_gain"] = (
                row[key] / ref[key]
                if eligible and abs(ref[key]) >= min_excursion
                else None
            )
        if ref["status"] != "reference_depth_increased":
            continue
        if not complete:
            row["status"] = "output_holds_unavailable"
        elif gain < 0:
            row["status"] = "reversed"
        elif gain < ARRIVAL_FRACTION - FLOAT_TOLERANCE:
            row["status"] = "missed"
        else:
            row["status"] = "same_direction"
    return held


def box_phase_edges(block):
    depth = block["box_depth"]
    cue = depth["cue_s"]
    if "phase_times_s" not in depth:
        return np.array([cue, cue + BOX_SEQUENCE_S])
    phases = depth["phase_times_s"]
    recorded = BOX_PHASES[:-1]  # The rest cue ends the active box.
    if not isinstance(phases, dict) or set(phases) != set(recorded):
        raise ValueError("An automatic box needs all five recorded phase times")
    stamps = np.array([phases[phase] for phase in recorded], dtype=float)
    if (
        not np.isfinite(stamps).all()
        or abs(stamps[0] - cue) > FLOAT_TOLERANCE
        or not (np.diff(stamps) > 0).all()
    ):
        raise ValueError(
            "Recorded box phase times must start at the box cue and increase"
        )
    return stamps


def score_box_pair(attempts, samples, max_age, min_excursion):
    ordered = sorted(attempts, key=lambda a: a[0]["box_depth"]["cue_s"])
    blocks, results = zip(*ordered, strict=True)
    depth = [block["box_depth"] for block in blocks]
    requests = [item["requested_depth"] for item in depth]
    pair = {
        "pair_id": depth[0]["pair_id"],
        "first_requested_depth": requests[0],
        "attempts": [
            {"block": block["name"], **label}
            for block, label in zip(blocks, depth, strict=True)
        ],
    }
    if len(set(requests)) != len(requests):
        return dict(pair, status="duplicate_requested_depth")
    if len(requests) != 2:
        return dict(pair, status="attempt_missing")
    if blocks[0]["condition"] != blocks[1]["condition"]:
        return dict(pair, status="condition_changed")
    if blocks[0]["end_s"] > blocks[1]["start_s"] + FLOAT_TOLERANCE:
        return dict(pair, status="overlapping_attempts")
    if any("unscored_reason" in result for result in results) or (
        results[0].get("rest_gain_calibration_revision")
        != results[1].get("rest_gain_calibration_revision")
    ):
        return dict(pair, status="calibration_changed")
    observed = ["phase_times_s" in item for item in depth]
    if any(observed) and not all(observed):
        return dict(pair, status="phase_cues_missing_from_one_attempt")
    edges = [box_phase_edges(block) for block in blocks]
    if any(
        stamps[-1] > block["end_s"] + FLOAT_TOLERANCE
        for stamps, block in zip(edges, blocks, strict=True)
    ):
        return dict(pair, status="incomplete_box_window")

    small, large = (requests.index(label) for label in ("smaller", "larger"))
    time = samples["vernier"][:, 0]
    common_seconds = np.minimum(np.diff(edges[small]), np.diff(edges[large]))
    windows = [
        list(zip(stamps[:-1], stamps[:-1] + common_seconds, strict=True))
        for stamps in edges
    ]

    def clock(start, stop):
        return time[(time >= start - FLOAT_TOLERANCE) & (time < stop - FLOAT_TOLERANCE)]

    earlier = [clock(*window) for window in windows[small]]
    at_smaller = np.concatenate(earlier)
    at_larger = np.concatenate(
        [
            ticks + (larger_start - smaller_start) + FLOAT_TOLERANCE
            for ticks, (smaller_start, _), (larger_start, _) in zip(
                earlier, windows[small], windows[large], strict=True
            )
        ]
    )
    reference = samples["vernier"]
    reference_delta = observed_at(reference, at_larger, REFERENCE_GAP_S) - observed_at(
        reference, at_smaller, REFERENCE_GAP_S
    )
    matched = {}
    for source in results[small]["waveforms"]:
        signal = samples[source]
        delta = observed_at(signal, at_larger, max_age) - observed_at(
            signal, at_smaller, max_age
        )
        matched[source] = waveform(reference_delta, delta)
        matched[source]["continuous_output"] = all(
            continuous_output(signal, start, stop, max_age, include_end=False)
            for attempt in windows
            for start, stop in attempt
        )

    smaller = box_hold_sources(results[small], edges[small][0], edges[small][-1])
    larger = box_hold_sources(results[large], edges[large][0], edges[large][-1])
    reference_complete_pair = True
    for attempt in windows:
        for start, stop in attempt:
            ticks = clock(start, stop)
            observations = observed_at(reference, ticks, REFERENCE_GAP_S)
            reference_complete_pair &= reference_complete(
                ticks, observations, start, stop
            )
    phase_names = BOX_PHASES[:4] if all(observed) else ("box",)
    return dict(
        pair,
        status="scored",
        reference_complete=reference_complete_pair,
        comparison_ticks=len(at_smaller),
        cue_alignment="observed_phase_cues"
        if all(observed)
        else "elapsed_from_first_cue",
        common_phase_seconds=dict(
            zip(phase_names, common_seconds.tolist(), strict=True)
        ),
        matched_waveforms=matched,
        held_depth=paired_held_depth(smaller, larger, matched, min_excursion),
    )


def score(samples, blocks, *, settle, max_age, min_excursion):
    if (
        not np.isfinite([settle, max_age, min_excursion]).all()
        or settle < 0
        or max_age <= 0
        or min_excursion <= 0
    ):
        raise ValueError("Invalid settling time, age limit or minimum excursion")
    time, reference, _ = samples["vernier"].T
    if len(time) < 3 or not blocks:
        raise ValueError(
            "Expected Vernier observations and at least one annotated block"
        )
    comparisons = tuple(source for source in COMPARISON_SOURCES if source in samples)
    mode = next(
        (
            name
            for name, labels in COMPARISON_MODES.items()
            if comparisons == tuple(label for label in labels if label != POSE_STEP_SIDE)
        ),
        None,
    )
    if comparisons and (
        mode is None
        or any(
            not np.array_equal(samples[source][:, 0], samples["polar"][:, 0])
            for source in comparisons
        )
    ):
        raise ValueError(
            "The comparison estimates need the same emission times as the displayed Polar mapping"
        )
    rotor_sources = tuple(name for name in ROTOR_COMPARISON_SOURCES if name in samples)
    if rotor_sources and (
        rotor_sources != ROTOR_COMPARISON_SOURCES
        or comparisons
        or any(
            not np.array_equal(samples[name][:, 0], samples["polar"][:, 0])
            for name in rotor_sources
        )
    ):
        raise ValueError("Both rotor comparisons need the paired Polar emission ticks")
    if UNCORRECTED_SENSOR_SOURCE in samples:
        if (
            mode not in PACKET_MODES
            or rotor_sources
            or not np.array_equal(
                samples[UNCORRECTED_SENSOR_SOURCE][:, 0], samples["polar"][:, 0]
            )
        ):
            raise ValueError(
                "The uncorrected rotor needs the single-H10 packet emission ticks"
            )
        rotor_sources = (UNCORRECTED_SENSOR_SOURCE,)
    epochs = samples.get(REST_GAIN_EPOCH)
    if mode in REST_GAIN_MODES:
        if epochs is None or not len(epochs) or not len(samples["polar"]):
            raise ValueError(
                "Rest-gain scoring needs the recorded calibration revisions"
            )
        t, revision, _ = epochs.T
        emitted = samples["polar"][:, 0]
        if (
            t[0] != emitted[0]
            or not np.isin(t, emitted).all()
            or not (np.diff(t) > 0).all()
            or not np.isfinite(revision).all()
            or not (revision >= 0).all()
            or not np.equal(revision, np.floor(revision)).all()
        ):
            raise ValueError("Invalid recorded rest-gain calibration revisions")
        # A partial recording may start while disarmed or at any positive
        # revision. Within the recording every recenter must pass through zero.
        armed = revision > 0
        if np.any(armed[1:] == armed[:-1]) or np.any(np.diff(revision[armed]) != 1):
            raise ValueError(
                "Invalid sequence of recorded rest-gain calibration revisions"
            )
        epoch_at_tick = np.searchsorted(t, emitted, side="right") - 1
        parent, adjusted = (samples[name][:, 1] for name in comparisons[:2])
        if not np.array_equal(
            np.isfinite(adjusted), armed[epoch_at_tick] & np.isfinite(parent)
        ):
            raise ValueError(
                "Rest-gain calibration revisions disagree with paired output coverage"
            )
        if mode in ("vibration", POSTURE_MODE, *POSE_STEP_MODES) and np.any(
            np.isfinite(samples[comparisons[2]][:, 1]) & ~np.isfinite(adjusted)
        ):
            raise ValueError(
                "Vibration feedback requires a current, armed rest-gain estimate"
            )
        if mode == POSTURE_MODE:
            check_posture_levels(*(samples[name][:, 1] for name in comparisons[2:]))
        if mode in POSE_STEP_MODES and not np.array_equal(
            np.isfinite(samples[comparisons[2]][:, 1]), np.isfinite(samples[comparisons[3]][:, 1])
        ):
            raise ValueError("Sideways-step feedback must share vibration readout coverage")
        if mode == POSE_MIDPOINT_MODE:
            base, centered = (samples[name][:, 1] for name in comparisons[3:])
            finite = np.isfinite(base)
            if not np.array_equal(finite, np.isfinite(centered)) or (
                finite.any() and np.ptp(centered[finite] - base[finite]) > FLOAT_TOLERANCE
            ):
                raise ValueError("Midpoint-shifted feedback must retain its fixed offset")
    elif epochs is not None:
        raise ValueError(
            "Unexpected rest-gain calibration revisions without the paired readouts"
        )
    output = {
        source: observed_at(samples[source], time, max_age)
        for source in (*SOURCES[1:], *comparisons, *rotor_sources)
    }
    results = []
    for block in blocks:
        bounds, within = interval(block, time)
        result = {
            "name": block["name"],
            "condition": block["condition"],
            "waveforms": {},
            "events": [],
        }
        if "rejected_opportunities" in block:
            result["rejected_opportunities"] = block["rejected_opportunities"]
        if mode in REST_GAIN_MODES:
            # Keep a recalibration jump, or a gap while the operator marks rest,
            # from being counted as movement chosen by the wearer.
            indexes = np.searchsorted(t, bounds, side="right") - 1
            first, last = indexes
            if last < 0 or first != last or revision[max(first, 0)] == 0:
                result["unscored_reason"] = (
                    "block_outside_one_armed_rest_gain_calibration"
                )
                results.append(result)
                continue
            result["rest_gain_calibration_revision"] = int(revision[first])
        score_cycles = block.get("score_cycles", False)
        if score_cycles:
            cycle_time = time[within]
            reference_cycles = cycle_intervals(
                cycle_time, reference[within], min_excursion, REFERENCE_GAP_S
            )
            native_support = {}
        for source, estimate in output.items():
            values = estimate[within]
            summary = waveform(reference[within], values)
            # Report what the actual output log emitted, even if a clipped display
            # frame fell between two Vernier observations.
            raw = samples[source]
            logged = raw[(raw[:, 0] >= bounds[0]) & (raw[:, 0] <= bounds[1])]
            summary["logged_samples_below_setup"] = int(
                np.count_nonzero(logged[:, 1] < 0)
            )
            summary["logged_samples_above_setup"] = int(
                np.count_nonzero(logged[:, 1] > 1)
            )
            if source == "display":
                summary["logged_clipped_frames"] = int(np.count_nonzero(logged[:, 2]))
            if score_cycles:
                # A blank or stale native output between Vernier ticks also breaks the cycle.
                between = native_support[source] = np.array(
                    [
                        continuous_output(raw, start, end, max_age)
                        for start, end in pairwise(cycle_time)
                    ],
                    dtype=bool,
                )
                cycles = summary["cycle_scoring"] = cycle_score(
                    cycle_time,
                    reference[within],
                    values,
                    min_excursion,
                    between=between,
                )
                summary["cycle_depth"] = cycle_depth_agreement(
                    reference[within],
                    values,
                    reference_cycles,
                    min_excursion,
                    between=between,
                )
                cycles["pace_changes"] = native_pace_changes(
                    cycle_time, reference_cycles, logged, min_excursion, max_age
                )
            result["waveforms"][source] = summary
        if rotor_sources:
            levels = {
                source: output[source][within] for source in ("polar", *rotor_sources)
            }
            common = np.isfinite(list(levels.values())).all(axis=0)
            if score_cycles:
                shared_support = np.all(
                    [native_support[source] for source in levels], axis=0
                )
            paired_reference = reference[within]
            matched = result["common_rotor_waveforms"] = {}
            for source, values in levels.items():
                on_shared_ticks = np.where(common, values, np.nan)
                matched[source] = waveform(paired_reference, on_shared_ticks)
                if score_cycles:
                    matched[source]["cycle_scoring"] = cycle_score(
                        cycle_time,
                        paired_reference,
                        on_shared_ticks,
                        min_excursion,
                        between=shared_support,
                    )
                    matched[source]["cycle_depth"] = cycle_depth_agreement(
                        paired_reference,
                        on_shared_ticks,
                        reference_cycles,
                        min_excursion,
                        between=shared_support,
                    )
        events = block.get("events", [])
        for event in events:
            event_bounds, selected = interval(event, time, bounds)
            kind = event["kind"]
            detail = {
                "kind": kind,
                "label": event["label"],
                "start_s": event_bounds[0],
                "end_s": event_bounds[1],
            }
            if kind == "hold":
                if not isinstance(event["airflow_verified"], bool):
                    raise ValueError("airflow_verified must be boolean")
                detail["airflow_verified"] = event["airflow_verified"]
                if "airflow_coverage" in event:
                    detail["airflow_coverage"] = event["airflow_coverage"]
                if event_bounds[1] - event_bounds[0] >= SIGNED_HOLD_S - FLOAT_TOLERANCE:
                    detail["four_second_windows"] = hold_seconds(
                        event_bounds[0], time, reference, output, samples, max_age
                    )
                selected &= time >= event_bounds[0] + settle
                detail["outputs"] = {
                    name: hold(time[selected], reference[selected], values[selected])
                    for name, values in output.items()
                }
            elif kind == "transition":
                detail["after_hold"] = event.get("after_hold", False)
                if detail["after_hold"]:
                    detail["hold_release"] = preceding_hold(
                        events, block.get("rejected_opportunities", []), event
                    )
                detail["beyond_setup"] = beyond_setup(
                    time[selected],
                    reference[selected],
                    samples,
                    {name: values[selected] for name, values in output.items()},
                    *event_bounds,
                    max_age,
                    min_excursion,
                )
                detail["outputs"] = {
                    name: transition(
                        time[selected],
                        reference[selected],
                        values[selected],
                        min_excursion,
                        raw=samples[name],
                        max_age=max_age,
                    )
                    for name, values in output.items()
                }
            elif kind == "posture_match":
                detail["scored_by"] = "score_matched_posture.py"
            else:
                raise ValueError(f"Unknown event kind {kind!r}")
            if kind == "hold" and comparisons:
                direct, corrected = (output[name] for name in comparisons[-2:])
                common = (
                    selected
                    & np.isfinite(reference)
                    & np.isfinite(direct)
                    & np.isfinite(corrected)
                )
                if np.count_nonzero(common) >= 3:
                    target = reference[common]
                    key = {
                        "packet_averages": "packet_60ms_minus_30ms_mae",
                        "packet_hold": "packet_120ms_minus_60ms_mae",
                        UPRIGHT_COMPARISON_MODE: "repeated_minus_first_upright_hold_mae",
                        ORDER_BALANCED_MODE: "endpoint_minus_middle_checked_hold_mae",
                    }.get(mode, f"{mode}_corrected_minus_direct_mae")
                    detail[key] = float(
                        np.mean(
                            np.abs(corrected[common] - target)
                            - np.abs(direct[common] - target)
                        )
                    )
            result["events"].append(detail)
        result["signed_plateau_contrast"] = signed_plateau_contrast(
            result["events"],
            samples,
            time,
            reference,
            output,
            settle,
            max_age,
            min_excursion,
        )
        for source in output:
            result["waveforms"][source]["depth_order"] = depth_order(
                result["events"], source, min_excursion
            )
        results.append(result)
    grouped = defaultdict(list)
    for block, result in zip(blocks, results, strict=True):
        if "box_depth" not in block:
            continue
        label = block["box_depth"]
        cue = label["cue_s"]
        if (
            not isinstance(label["pair_id"], str)
            or not label["pair_id"].strip()
            or label["requested_depth"] not in ("smaller", "larger")
            or not np.isfinite(cue)
            or not block["start_s"] <= cue < block["end_s"]
        ):
            raise ValueError(
                "A box attempt needs a pair ID, a depth request and a cue within its block"
            )
        grouped[label["pair_id"]].append((block, result))
    report = {
        "settle_s": settle,
        "max_age_s": max_age,
        "min_excursion": min_excursion,
        "blocks": results,
    }
    if grouped:
        report["paired_box_depth"] = [
            score_box_pair(attempts, samples, max_age, min_excursion)
            for attempts in grouped.values()
        ]
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("samples", type=Path)
    cli.add_argument("annotations", type=Path)
    cli.add_argument("--settle-s", type=float, required=True)
    cli.add_argument("--max-age-s", type=float, required=True)
    cli.add_argument("--min-excursion", type=float, required=True)
    cli.add_argument(
        "--export-audit", type=Path, help="verify the review and samples share an XDF"
    )
    args = cli.parse_args()
    annotations = json.loads(args.annotations.read_bytes())
    recording = None
    if args.export_audit is not None:
        try:
            recording = verify_scoring_recording(
                args.samples, annotations, json.loads(args.export_audit.read_bytes())
            )
        except (OSError, ValueError) as error:
            cli.exit(1, f"{error}\n")
    report = score(
        load_samples(args.samples),
        annotations["blocks"],
        settle=args.settle_s,
        max_age=args.max_age_s,
        min_excursion=args.min_excursion,
    )
    if recording is not None:
        report["recording"] = recording
    print(json.dumps(report, indent=2, allow_nan=False))
