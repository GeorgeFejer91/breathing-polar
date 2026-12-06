# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///
"""Measure the two-input chest linkage and its Polar output on an independent bench."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from check_polar_linkage import (
    EDGE_S,
    HOLD_S,
    fixture_emissions,
    fixture_packet_comparison,
    level_to_mm,
    load_fixture_streams,
)
from combiner_tape_geometry import CHEST_FRACTIONS, DEFAULT_CHEST_FRACTION, stage_gains
from export_wearer_control import recorded_stream
from score_wearer_control import cycle_intervals, cycle_score, observed_at, waveform
from stream_combiner_gauges import CAPSTAN_LABELS, TRAVEL_LABELS, TRAVEL_TYPE


def intervals(protocol, key, setup_end, minimum):
    rows = protocol[key]
    last = setup_end
    for row in rows:
        start, stop = float(row["start_s"]), float(row["end_s"])
        if (
            not np.isfinite([start, stop]).all()
            or start < last
            or stop <= start
            or stop - start < minimum - 1e-9
            or not isinstance(row["condition"], str)
            or not row["condition"].strip()
        ):
            raise ValueError(
                f"{key} must be ordered, labelled and long enough after setup"
            )
        yield row["condition"], start, stop
        last = stop


def observations(time, values, start, stop, max_gap):
    mask = (time >= start) & (time < stop) & np.isfinite(values).all(axis=1)
    stamps, values = time[mask], values[mask]
    gap = float(np.max(np.diff(np.r_[start, stamps, stop])))
    early, late = values[stamps < start + EDGE_S], values[stamps >= stop - EDGE_S]
    complete = gap <= max_gap and min(len(early), len(late)) >= 3
    coverage = {"samples": len(stamps), "max_gap_s": gap, "usable": complete}
    if not complete:
        return coverage, None
    return coverage, {
        "early": np.median(early, axis=0),
        "late": np.median(late, axis=0),
        "range": np.ptp(values, axis=0),
    }


def plateaus(windows, time, travel, emitted, polar, settle, max_gap):
    results = []
    for condition, start, stop in windows:
        gauge_coverage, gauge = observations(
            time, travel, start + settle, stop, max_gap
        )
        polar_coverage, measured = observations(
            emitted, polar, start + settle, stop, max_gap
        )
        row = {
            "condition": condition,
            "start_s": start,
            "end_s": stop,
            "gauge_coverage": gauge_coverage,
            "polar_coverage": polar_coverage,
        }
        if gauge is not None:
            a, b, carriage, mean = gauge["late"]
            row.update(
                input_a_mm=float(a),
                input_b_mm=float(b),
                expected_mm=float(mean),
                input_mean_range_mm=float(gauge["range"][3]),
                carriage_mm=float(carriage),
                mechanical_error_mm=float(carriage - mean),
                carriage_drift_mm=float(carriage - gauge["early"][2]),
            )
        if measured is not None:
            level = measured["late"][0]
            row.update(
                polar_mm=float(level),
                polar_drift_mm=float(level - measured["early"][0]),
                polar_range_mm=float(measured["range"][0]),
            )
            if gauge is not None:
                row["tracking_error_mm"] = float(level - carriage)
                row["overall_error_mm"] = float(level - mean)
        results.append(row)
    return results


def input_steps(rows, repeat_mm):
    steps = []
    for previous, current in pairwise(rows):
        if (
            previous["condition"] != current["condition"]
            or "carriage_mm" not in previous
            or "carriage_mm" not in current
        ):
            continue
        a = current["input_a_mm"] - previous["input_a_mm"]
        b = current["input_b_mm"] - previous["input_b_mm"]
        if (abs(a) > repeat_mm) == (abs(b) > repeat_mm):
            continue
        baseline = a if abs(a) > repeat_mm else b
        carriage_gain = (current["carriage_mm"] - previous["carriage_mm"]) / baseline
        polar_gain = (
            (current["polar_mm"] - previous["polar_mm"]) / baseline
            if "polar_mm" in previous and "polar_mm" in current
            else None
        )
        steps.append(
            {
                "condition": current["condition"],
                "from_start_s": previous["start_s"],
                "to_start_s": current["start_s"],
                "input": "A" if abs(a) > repeat_mm else "B",
                "input_step_mm": baseline,
                "carriage_gain_mm_per_mm": carriage_gain,
                "polar_gain_mm_per_mm": polar_gain,
            }
        )
    return steps


def input_motion(previous, current, repeat_mm):
    a = current["input_a_mm"] - previous["input_a_mm"]
    b = current["input_b_mm"] - previous["input_b_mm"]
    changing = (abs(a) > repeat_mm, abs(b) > repeat_mm)
    if all(changing) and a * b <= 0:
        return None
    return {(True, False): "A", (False, True): "B", (True, True): "both"}.get(changing)


def reversal_scores(rows, specifications, repeat_mm):
    results = []
    for spec in specifications:
        a, b, c = (spec[key] for key in ("approach", "from", "to"))
        if (
            any(type(index) is not int for index in (a, b, c))
            or not 0 <= a < b < c < len(rows)
            or (b - a, c - b) != (1, 1)
            or spec["direction"] not in (-1, 1)
            or spec["input"] not in ("A", "B", "both")
        ):
            raise ValueError(
                "Reversals must identify three adjacent plateaus, inputs and direction"
            )
        target = (
            float(spec["target_mean_step_mm"])
            if "target_mean_step_mm" in spec
            else None
        )
        if target is not None and (not np.isfinite(target) or target <= 0):
            raise ValueError("Give reversal target step sizes as positive millimeters")
        approach, start, end = rows[a], rows[b], rows[c]
        result = {
            **spec,
            "verified_reversal": False,
            "status": "unobserved_input",
            "actual_input_change_mm": None,
            "carriage_gain": None,
            "polar_gain": None,
            "tracking_gain": None,
        }
        results.append(result)
        if any(row.get("input_steady") is False for row in (approach, start, end)):
            result["status"] = "unstable_input_plateau"
            continue
        if any("expected_mm" not in row for row in (approach, start, end)):
            continue
        initial = start["expected_mm"] - approach["expected_mm"]
        final = end["expected_mm"] - start["expected_mm"]
        direction = spec["direction"]
        result["actual_input_change_mm"] = final
        if initial * direction >= -repeat_mm or final * direction <= repeat_mm:
            result["status"] = "expected_reversal_missing"
            continue
        if target is not None and abs(abs(final) - target) > repeat_mm:
            result["status"] = "wrong_step_size"
            continue
        if any(
            input_motion(x, y, repeat_mm) != spec["input"]
            for x, y in ((approach, start), (start, end))
        ):
            result["status"] = "wrong_input_motion"
            continue
        result.update(verified_reversal=True, status="verified")
        carriage = None
        if "carriage_mm" in start and "carriage_mm" in end:
            carriage = end["carriage_mm"] - start["carriage_mm"]
            result["carriage_gain"] = carriage / final
        if "polar_mm" in start and "polar_mm" in end:
            output = end["polar_mm"] - start["polar_mm"]
            result["polar_gain"] = output / final
            if carriage is not None and abs(carriage) > repeat_mm:
                result["tracking_gain"] = output / carriage
    return results


def redistributions(
    windows, time, travel, emitted, polar, max_gap, repeat_mm, quiet_mm
):
    results = []
    for condition, start, stop in windows:
        gauge_coverage, gauge = observations(time, travel, start, stop, max_gap)
        polar_coverage, measured = observations(emitted, polar, start, stop, max_gap)
        row = {
            "condition": condition,
            "start_s": start,
            "end_s": stop,
            "gauge_coverage": gauge_coverage,
            "polar_coverage": polar_coverage,
            "verified_constant_mean": False,
            "mean_range_mm": None,
            "carriage_range_mm": None,
            "polar_range_mm": None,
            "carriage_steady": None,
            "polar_steady": None,
        }
        if measured is not None:
            row["polar_range_mm"] = float(measured["range"][0])
        if gauge is not None:
            a, b = gauge["late"][:2] - gauge["early"][:2]
            carriage_range, mean_range = (float(v) for v in gauge["range"][2:])
            verified = bool(
                a * b < 0 and min(abs(a), abs(b)) > repeat_mm and mean_range <= quiet_mm
            )
            row.update(
                input_a_change_mm=float(a),
                input_b_change_mm=float(b),
                verified_constant_mean=verified,
                mean_range_mm=mean_range,
                carriage_range_mm=carriage_range,
            )
            if verified:
                row["carriage_steady"] = carriage_range <= quiet_mm
                if measured is not None:
                    row["polar_steady"] = row["polar_range_mm"] <= quiet_mm
        results.append(row)
    return results


def cycle_transfer(time, reference, estimate, min_excursion, max_gap):
    detected = cycle_intervals(time, estimate, min_excursion, max_gap)
    starts, peaks, ends = detected.T
    cycles = []
    for left, peak, right in cycle_intervals(time, reference, min_excursion, max_gap):
        rise, fall = reference[peak] - reference[[left, right]]
        row = {
            "start_s": float(time[left]),
            "end_s": float(time[right]),
            "reference_period_s": float(time[right] - time[left]),
            "reference_rise_mm": float(rise),
            "reference_fall_mm": float(fall),
            "rise_gain": None,
            "fall_gain": None,
            "estimate_period_s": None,
            "estimate_peak_delay_s": None,
        }
        cycles.append(row)
        if not np.isfinite(estimate[left : right + 1]).all():
            continue
        if rise >= min_excursion:
            row["rise_gain"] = float((estimate[peak] - estimate[left]) / rise)
        if fall >= min_excursion:
            row["fall_gain"] = float((estimate[peak] - estimate[right]) / fall)

        matching = detected[
            (left < peaks) & (peaks < right) & (starts < peak) & (peak < ends)
        ]
        if len(matching):
            a, b, c = matching[0]
            if np.isfinite(reference[a : c + 1]).all():
                row["estimate_period_s"] = float(time[c] - time[a])
                row["estimate_peak_delay_s"] = float(time[b] - time[peak])
    return cycles


def waveform_transfer(time, reference, estimate, start, stop, min_excursion, max_gap):
    scores = waveform(reference, estimate)
    phase = cycle_score(time, reference, estimate, min_excursion, max_gap=max_gap)
    paired = np.isfinite(reference) & np.isfinite(estimate)
    return {
        "level_rmse_mm": scores.pop("level_rmse"),
        "peak_mae_mm": phase.pop("peak_mae"),
        "trough_mae_mm": phase.pop("trough_mae"),
        **scores,
        **phase,
        "max_paired_gap_s": float(np.max(np.diff(np.r_[start, time[paired], stop]))),
        "cycles": cycle_transfer(time, reference, estimate, min_excursion, max_gap),
    }


def waveform_windows(windows, time, readings, polar, min_excursion, max_gap):
    results = []
    for condition, start, stop in windows:
        inside = (start <= time) & (time < stop)
        carriage, expected = readings[inside, 2:].T
        output = polar[inside]
        stages = {
            "mechanical": (expected, carriage),
            "tracking": (carriage, output),
            "overall": (expected, output),
        }
        results.append(
            {
                "condition": condition,
                "start_s": start,
                "end_s": stop,
                "gauge_samples": int(inside.sum()),
                **{
                    name: waveform_transfer(
                        time[inside],
                        reference,
                        estimate,
                        start,
                        stop,
                        min_excursion,
                        max_gap,
                    )
                    for name, (reference, estimate) in stages.items()
                },
            }
        )
    return results


def tracking_error_p95(time, error, start, stop, max_gap):
    selected = (time >= start) & (time < stop) & np.isfinite(error)
    if (
        selected.sum() < 3
        or np.max(np.diff(np.r_[start, time[selected], stop])) > max_gap
    ):
        return None
    return float(np.quantile(np.abs(error[selected]), 0.95))


def capstan_windows(windows, transfers, time, settle, max_gap, quiet_mm):
    results = []
    for window in windows:
        start, stop = window["start_s"], window["end_s"]
        row = {"condition": window["condition"], "start_s": start, "end_s": stop}
        for name, pair in transfers.items():
            coverage, gauge = observations(time, pair, start + settle, stop, max_gap)
            score = row[name] = {"coverage": coverage}
            if gauge is None:
                continue
            reference, measured = (float(value) for value in gauge["late"])
            reference_drift, measured_drift = (
                float(value) for value in gauge["late"] - gauge["early"]
            )
            span = float(gauge["range"][0])
            score.update(
                reference_mm=reference,
                measured_mm=measured,
                level_error_mm=measured - reference,
                reference_range_mm=span,
                reference_steady=span <= quiet_mm,
                reference_drift_mm=reference_drift,
                measured_drift_mm=measured_drift,
                error_drift_mm=measured_drift - reference_drift,
            )
        results.append(row)
    return results


def capstan_reversals(plateaus, reversals, names, repeat_mm):
    results = []
    for reversal in reversals:
        approach, start, end = (
            plateaus[reversal[key]] for key in ("approach", "from", "to")
        )
        row = {
            key: reversal[key]
            for key in ("input", "direction", "approach", "from", "to")
        }
        row["condition"] = end["condition"]
        direction = row["direction"]
        for name in names:
            first, before, after = (state[name] for state in (approach, start, end))
            score = row[name] = {
                "reference_reversed": None,
                "reference_step_mm": None,
                "measured_step_mm": None,
                "gain": None,
            }
            if not all(state["coverage"]["usable"] for state in (first, before, after)):
                continue
            incoming = before["reference_mm"] - first["reference_mm"]
            step = after["reference_mm"] - before["reference_mm"]
            measured = after["measured_mm"] - before["measured_mm"]
            reversed_direction = (
                incoming * direction < -repeat_mm and step * direction > repeat_mm
            )
            score.update(
                reference_reversed=reversed_direction,
                reference_step_mm=step,
                measured_step_mm=measured,
                gain=measured / step if reversed_direction else None,
            )
        results.append(row)
    return results


def capstan_diagnostics(
    time,
    travel,
    ratio,
    bench,
    *,
    chest_fraction=DEFAULT_CHEST_FRACTION,
    raw_feedback=None,
):
    a, b, carriage, chest, waist = travel.T
    a_gain, b_gain = stage_gains(ratio, chest_fraction)
    expected_a, expected_b = -a_gain * chest, -b_gain * waist
    center = bench["setup_mm"][1]
    raw_mean = center + (expected_a + expected_b) / 2
    transfers = {
        "chest_to_a": np.column_stack((expected_a, a)),
        "waist_to_b": np.column_stack((expected_b, b)),
        "raw_to_stage_mean": np.column_stack((raw_mean, center + (a + b) / 2)),
        "raw_to_carriage": np.column_stack((raw_mean, carriage)),
    }
    max_gap = bench["max_gap_s"]
    quiet = bench["redistribution_tolerance_mm"]
    plateaus = capstan_windows(
        bench["plateaus"], transfers, time, bench["settle_s"], max_gap, quiet
    )
    result = {"ratio": ratio, "chest_fraction": chest_fraction, "plateaus": plateaus}
    if "reversals" in bench:
        result["reversals"] = capstan_reversals(
            plateaus, bench["reversals"], transfers, bench["repeat_tolerance_mm"]
        )
    if "box_holds" in bench:
        result["box_holds"] = capstan_windows(
            bench["box_holds"], transfers, time, 0, max_gap, quiet
        )
    if raw_feedback is not None:
        raw_inputs = np.column_stack((expected_a, expected_b, raw_mean))
        score_raw_tape_reversals(
            time,
            raw_inputs,
            carriage,
            raw_feedback,
            ratio,
            bench,
            result,
            (a_gain, b_gain),
        )
    return result


def reversal_timing(
    time, raw, emitted, polar, before, interval, direction, threshold, max_gap
):
    start, stop = interval
    raw_onset = response = passed = None
    raw_rows = (time >= start) & (time < stop) & np.isfinite(raw)
    polar_rows = (emitted >= start) & (emitted < stop)
    raw_time, polar_time = time[raw_rows], emitted[polar_rows]
    raw_motion = direction * (raw[raw_rows] - before["expected_mm"])
    if np.max(np.diff(np.r_[start, raw_time, stop])) <= max_gap:
        onsets = np.flatnonzero(raw_motion >= 0.2 * threshold)
        if len(onsets):
            raw_onset = float(raw_time[onsets[0]])
    output = polar[polar_rows]
    visible = polar_time[np.isfinite(output)]
    if (
        raw_onset is not None
        and "polar_mm" in before
        and np.max(np.diff(np.r_[start, visible, stop])) <= max_gap
    ):
        movement = direction * (output - before["polar_mm"])
        indices = np.flatnonzero(movement >= threshold)
        runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        for run in runs:
            if len(run) < 3:
                continue
            stamps = polar_time[run]
            detected = max(2, np.searchsorted(stamps, stamps[0] + 0.20 - 1e-8))
            if detected < len(stamps):
                response = float(stamps[detected] - raw_onset)
                passed = bool(stamps[0] >= raw_onset - 1e-8 and response <= 1 + 1e-8)
                break
        if response is None and stop - raw_onset >= 1 + max_gap:
            passed = False
    return {
        "raw_onset_s": raw_onset,
        "response_delay_s": response,
        "detected_within_1_s": passed,
    }


def score_raw_tape_reversals(
    time, raw_inputs, carriage, feedback, ratio, bench, capstans, feed_gains
):
    emitted, polar = feedback
    max_gap = bench["max_gap_s"]
    repeat_mm = bench["repeat_tolerance_mm"]
    quiet_mm = bench["redistribution_tolerance_mm"]
    raw_a, raw_b, raw_mean = raw_inputs.T
    rows = []
    for window, feeds in zip(bench["plateaus"], capstans["plateaus"], strict=True):
        start, stop = window["start_s"], window["end_s"]
        _, measured = observations(
            time, raw_inputs, start + bench["settle_s"], stop, max_gap
        )
        row = {}
        if measured is not None:
            x, y, mean = measured["late"]
            row.update(
                input_a_mm=float(x),
                input_b_mm=float(y),
                expected_mm=float(mean),
                input_steady=bool(np.max(measured["range"]) <= quiet_mm),
            )
        if "measured_mm" in feeds["raw_to_carriage"]:
            row["carriage_mm"] = feeds["raw_to_carriage"]["measured_mm"]
        if "polar_mm" in window:
            row["polar_mm"] = window["polar_mm"]
        rows.append(row)

    reversals = reversal_scores(rows, bench["reversals"], repeat_mm)
    for stroke, feed in zip(reversals, capstans["reversals"], strict=True):
        direction = stroke["direction"]
        valid = stroke["verified_reversal"]
        raw = direction * ratio * stroke["actual_input_change_mm"] if valid else None
        carriage_change = (
            raw * stroke["carriage_gain"]
            if stroke["carriage_gain"] is not None
            else None
        )
        polar_change = (
            raw * stroke["polar_gain"] if stroke["polar_gain"] is not None else None
        )
        stage_motion = feed["raw_to_stage_mean"]["measured_step_mm"] if valid else None
        stage_change = (
            direction * ratio * stage_motion if stage_motion is not None else None
        )
        stroke.update(
            raw_change_mm=raw,
            stage_change_equivalent_mm=stage_change,
            carriage_change_equivalent_mm=carriage_change,
            polar_change_equivalent_mm=polar_change,
            carriage_shortfall_mm=(stage_change - carriage_change) / ratio
            if stage_change is not None and carriage_change is not None
            else None,
            polar_shortfall_equivalent_mm=carriage_change - polar_change
            if carriage_change is not None and polar_change is not None
            else None,
            retained_at_least_half=polar_change >= raw / 2
            if polar_change is not None
            else None,
        )
        timing = {
            "raw_onset_s": None,
            "response_delay_s": None,
            "detected_within_1_s": None,
        }
        if valid:
            start = bench["plateaus"][stroke["from"]]["end_s"] - EDGE_S
            stop = bench["plateaus"][stroke["to"]]["end_s"]
            timing = reversal_timing(
                time,
                raw_mean,
                emitted,
                polar[:, 0],
                rows[stroke["from"]],
                (start, stop),
                direction,
                raw / (2 * ratio),
                max_gap,
            )
        stroke.update(timing)
        for key, name, gain in (
            ("chest_feed", "chest_to_a", feed_gains[0]),
            ("waist_feed", "waist_to_b", feed_gains[1]),
        ):
            step = feed[name]
            stroke[f"{key}_shortfall_mm"] = (
                direction
                * (step["reference_step_mm"] - step["measured_step_mm"])
                / gain
                if valid and step["reference_reversed"]
                else None
            )
    capstans["raw_reversals"] = reversals
    capstans["raw_redistributions"] = redistributions(
        (
            (window["condition"], window["start_s"], window["end_s"])
            for window in bench["redistributions"]
        ),
        time,
        np.column_stack((raw_a, raw_b, carriage, raw_mean)),
        emitted,
        polar,
        max_gap,
        repeat_mm,
        quiet_mm,
    )


def score_combiner(
    time,
    travel,
    emitted,
    level,
    protocol,
    setup_end,
    *,
    settle,
    max_gap,
    repeat_mm,
    quiet_mm,
):
    anchors = np.asarray(protocol["setup_mm"], dtype=float)
    if (
        anchors.shape != (3,)
        or not np.isfinite(anchors).all()
        or np.any(np.diff(anchors) <= 0)
        or not np.isfinite([settle, max_gap, repeat_mm, quiet_mm]).all()
        or settle < 0
        or min(max_gap, repeat_mm, quiet_mm) <= 0
    ):
        raise ValueError("Invalid fixture scale or measurement tolerance")
    if len(protocol["plateaus"]) < 3 or not protocol["redistributions"]:
        raise ValueError(
            "Provide at least three plateaus and one redistribution window"
        )
    expected_mean = anchors[1] + travel[:, :2].mean(axis=1)
    readings = np.column_stack((travel, expected_mean))
    polar = level_to_mm(level, anchors)[:, None]
    settled = plateaus(
        intervals(protocol, "plateaus", setup_end, settle + HOLD_S),
        time,
        readings,
        emitted,
        polar,
        settle,
        max_gap,
    )
    sweeps = redistributions(
        intervals(protocol, "redistributions", setup_end, 2 * EDGE_S),
        time,
        readings,
        emitted,
        polar,
        max_gap,
        repeat_mm,
        quiet_mm,
    )
    result = {
        "setup_mm": anchors.tolist(),
        "settle_s": settle,
        "max_gap_s": max_gap,
        "repeat_tolerance_mm": repeat_mm,
        "redistribution_tolerance_mm": quiet_mm,
        "plateaus": settled,
        "single_input_steps": input_steps(settled, repeat_mm),
        "redistributions": sweeps,
    }
    if "reversals" in protocol:
        result["reversals"] = reversal_scores(settled, protocol["reversals"], repeat_mm)
    if "box_holds" in protocol or "waveforms" in protocol:
        observed = observed_at(np.column_stack((emitted, polar)), time, max_gap)
    if "box_holds" in protocol:
        holds = plateaus(
            intervals(protocol, "box_holds", setup_end, 0),
            time,
            readings,
            emitted,
            polar,
            0,
            max_gap,
        )
        error = observed - travel[:, 2]
        for hold in holds:
            start, end = hold["start_s"], hold["end_s"]
            hold["duration_s"] = end - start
            hold["verified_input_hold"] = (
                hold["duration_s"] >= HOLD_S - 1e-8
                and hold.get("input_mean_range_mm", np.inf) <= quiet_mm
            )
            if hold["verified_input_hold"]:
                hold["first_second_tracking_p95_mm"] = tracking_error_p95(
                    time, error, start, start + 1, max_gap
                )
                hold["last_second_tracking_p95_mm"] = tracking_error_p95(
                    time, error, end - 1, end, max_gap
                )
        result["box_holds"] = holds
    if "waveforms" in protocol:
        try:
            excursion = float(protocol["min_cycle_excursion_mm"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Set a positive min_cycle_excursion_mm") from error
        if not np.isfinite(excursion) or excursion <= 0:
            raise ValueError("Set a positive min_cycle_excursion_mm")
        if not protocol["waveforms"]:
            raise ValueError("Provide at least one waveform window")
        result["min_cycle_excursion_mm"] = excursion
        result["waveforms"] = waveform_windows(
            intervals(protocol, "waveforms", setup_end, 0),
            time,
            readings,
            observed,
            excursion,
            max_gap,
        )
    return result


def score_xdf(
    xdf,
    setup_path,
    protocol_path,
    source_id,
    tolerance,
    *,
    capstan_ratio=None,
    chest_fraction=None,
    **scoring,
):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Clock tolerance must be positive and finite")
    protocol = json.loads(protocol_path.read_bytes())
    if "capstan_ratio" in protocol:
        planned_ratio = protocol["capstan_ratio"]
        if planned_ratio not in (2, 3, 4) or capstan_ratio not in (None, planned_ratio):
            raise ValueError("Capstan ratio must match the feed play plan")
        if not protocol.get("reversals"):
            raise ValueError("Feed play plan needs marked reversals")
        planned_fraction = protocol.get("chest_fraction", DEFAULT_CHEST_FRACTION)
        if chest_fraction not in (None, planned_fraction):
            raise ValueError("Chest fraction must match the feed play plan")
        chest_fraction = planned_fraction
        capstan_ratio = planned_ratio
    if capstan_ratio is not None:
        chest_fraction = (
            DEFAULT_CHEST_FRACTION if chest_fraction is None else chest_fraction
        )
        stage_gains(capstan_ratio, chest_fraction)
    elif chest_fraction is not None or "chest_fraction" in protocol:
        raise ValueError("Chest fraction requires a capstan ratio")
    setup = json.loads(setup_path.read_bytes())
    streams = load_fixture_streams(xdf, setup, {"type": TRAVEL_TYPE})
    emitted, level, setup_end, calibration, metadata = fixture_emissions(
        streams, setup_path, tolerance
    )
    if not -np.pi / 2 < calibration.low_angle < 0 < calibration.high_angle < np.pi / 2:
        raise ValueError("Invalid Polar anchor angles for the fixture")
    labels = TRAVEL_LABELS if capstan_ratio is None else CAPSTAN_LABELS
    time, travel, _, residual = recorded_stream(
        streams, TRAVEL_TYPE, labels, tolerance, source_id
    )

    def score(branch):
        result = score_combiner(
            time, travel[:, :3], emitted, branch, protocol, setup_end, **scoring
        )
        if "capstan_ratio" in protocol:
            polar = level_to_mm(branch, result["setup_mm"])[:, None]
            result["capstans"] = capstan_diagnostics(
                time,
                travel,
                capstan_ratio,
                result,
                chest_fraction=chest_fraction,
                raw_feedback=(emitted, polar),
            )
        return result

    result = {
        **metadata,
        "travel_clock_fit_max_residual_s": residual,
        **score(level),
    }
    if capstan_ratio is not None and "capstan_ratio" not in protocol:
        result["capstans"] = capstan_diagnostics(
            time, travel, capstan_ratio, result, chest_fraction=chest_fraction
        )
    result.update(
        fixture_packet_comparison(
            streams, setup, emitted, level, tolerance, score, setup_path=setup_path
        )
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("xdf", type=Path)
    cli.add_argument("setup", type=Path)
    cli.add_argument("windows", type=Path)
    cli.add_argument("--travel-source-id")
    cli.add_argument("--capstan-ratio", type=int, choices=(2, 3, 4))
    cli.add_argument("--chest-fraction", type=float, choices=CHEST_FRACTIONS)
    cli.add_argument("--settle-s", type=float, required=True)
    cli.add_argument("--clock-tolerance-s", type=float, required=True)
    cli.add_argument("--repeat-tolerance-mm", type=float, required=True)
    cli.add_argument("--redistribution-tolerance-mm", type=float, required=True)
    cli.add_argument("--max-gap-s", type=float, default=0.25)
    args = cli.parse_args()
    report = score_xdf(
        args.xdf,
        args.setup,
        args.windows,
        args.travel_source_id,
        args.clock_tolerance_s,
        capstan_ratio=args.capstan_ratio,
        chest_fraction=args.chest_fraction,
        settle=args.settle_s,
        max_gap=args.max_gap_s,
        repeat_mm=args.repeat_tolerance_mm,
        quiet_mm=args.redistribution_tolerance_mm,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
