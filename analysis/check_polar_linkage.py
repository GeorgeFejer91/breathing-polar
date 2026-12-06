# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pyxdf==1.17.5"]
# ///
"""Check a Polar expansion-to-tilt mount against independently measured fixture positions."""

import argparse
import json
from pathlib import Path

import numpy as np
from export_wearer_control import (
    check_comparison,
    check_osc_receipts,
    paired_capture_audit,
    paired_raw_selectors,
    recorded_raw_acc,
    recorded_stream,
)
from packet_feedback_audit import (
    UNCORRECTED_PAIRED_SOURCE,
    audit_recorded_packet_feedback,
)
from polar_acc_capture import RAW_ACC_TYPE
from polar_packet_readout import (
    DIRECT_PACKET_MODES,
    HOLD_AVERAGE_S,
    TERMINAL_AVERAGE_S,
    UNCORRECTED_SENSOR_SOURCE,
)
from polar_voluntary_tracker import (
    COMPARISON_MODES,
    COMPARISON_TYPE,
    OUTLET_LABELS,
    PACKET_AVERAGE_LEVELS,
    PACKET_HOLD_LEVELS,
    ThreeLevelCalibration,
)
from pyxdf import load_xdf
from reconstruct_pilot_feedback import correct_clock
from score_wearer_control import hold

EDGE_S = 0.5
HOLD_S = 4.0
FULL_PACKET_AVERAGE = "polar_packet_mean_full"


def level_to_mm(level, anchors):
    """Use the measured width on each side of the middle anchor, without clipping."""
    low, middle, high = anchors
    values = np.asarray(level, dtype=float)
    scale = np.where(values >= 0.5, high - middle, middle - low)
    return middle + 2 * scale * (values - 0.5)


def bench_scores(time, level, protocol, calibration, settle, max_gap, repeat_mm):
    """Use one frozen scale through the entire recording, including refits and leans."""
    low, middle, high = anchors = np.asarray(protocol["setup_mm"], dtype=float)
    low_angle, high_angle = calibration.low_angle, calibration.high_angle
    radius = float(protocol["drum_radius_mm"])
    records = protocol["plateaus"]
    windows = np.asarray(
        [[row["start_s"], row["end_s"], row["position_mm"]] for row in records],
        dtype=float,
    )
    conditions = [row["condition"] for row in records]
    if (
        not np.isfinite(anchors).all()
        or not low < middle < high
        or not -np.pi / 2 < low_angle < 0 < high_angle < np.pi / 2
        or not np.isfinite([radius, settle, max_gap, repeat_mm]).all()
        or radius <= 0
        or settle < 0
        or max_gap <= 0
        or not 0 < repeat_mm < min(middle - low, high - middle)
    ):
        raise ValueError(
            "Invalid fixture scale, recorded calibration or scoring tolerance"
        )
    if (
        len(windows) < 3
        or not np.isfinite(windows).all()
        or np.any(windows[:, 1] - windows[:, 0] < settle + HOLD_S - 1e-9)
        or np.any(windows[1:, 0] < windows[:-1, 1])
        or any(not isinstance(label, str) or not label.strip() for label in conditions)
    ):
        raise ValueError(
            "Expected ordered fixture plateaus with condition labels and four settled seconds"
        )

    results = []
    for (start, stop, position), condition in zip(windows, conditions, strict=True):
        start += settle
        mask = (time >= start) & (time < stop)
        clock, output = time[mask], level[mask]
        finite = np.isfinite(output)
        longest_gap = float(np.max(np.diff(np.r_[start, clock[finite], stop])))
        early = output[finite & (clock < start + EDGE_S)]
        late = output[finite & (clock >= stop - EDGE_S)]
        valid = len(early) >= 3 and len(late) >= 3 and longest_gap <= max_gap
        span_mm = (high - middle) if position >= middle else (middle - low)
        expected = 0.5 + 0.5 * (position - middle) / span_mm
        row = {
            "condition": condition,
            "start_s": float(start - settle),
            "end_s": float(stop),
            "known_mm": float(position),
            "reference_level": float(expected),
            "finite_emissions": int(finite.sum()),
            "missing_emissions": int((~finite).sum()),
            "max_gap_s": longest_gap,
            "usable": valid,
            "late_level": None,
            "late_angle_degrees": None,
            "equivalent_displacement_error_mm": None,
            "angle_error_degrees": None,
            "level_drift": None,
            "hold_motion_range": None,
            "control_gain": None,
            "angle_gain_rad_per_mm": None,
            "step_direction": None,
        }
        prior = (
            results[-1] if results and results[-1]["condition"] == condition else None
        )
        change_mm = position - prior["known_mm"] if prior is not None else 0
        if abs(change_mm) > repeat_mm:
            row["step_direction"] = "rise" if change_mm > 0 else "fall"
        if valid:
            ending = float(np.median(late))
            angle_scale = high_angle if ending >= 0.5 else -low_angle
            late_angle = 2 * angle_scale * (ending - 0.5)
            details = hold(clock, np.full(len(clock), expected), output)
            row.update(
                late_level=ending,
                late_angle_degrees=float(np.rad2deg(late_angle)),
                equivalent_displacement_error_mm=float(
                    level_to_mm(ending, anchors) - position
                ),
                angle_error_degrees=float(
                    np.rad2deg(late_angle - (position - middle) / radius)
                ),
                level_drift=ending - float(np.median(early)),
                hold_motion_range=details["output_motion_range"],
            )
            if row["step_direction"] and prior["usable"]:
                row["control_gain"] = float(
                    (ending - prior["late_level"])
                    / (expected - prior["reference_level"])
                )
                row["angle_gain_rad_per_mm"] = float(
                    (late_angle - np.deg2rad(prior["late_angle_degrees"])) / change_mm
                )
        results.append(row)

    hysteresis = []
    for i, current in enumerate(results):
        for earlier in results[:i]:
            if (
                current["usable"]
                and earlier["usable"]
                and current["condition"] == earlier["condition"]
                and current["step_direction"] is not None
                and earlier["step_direction"] is not None
                and current["step_direction"] != earlier["step_direction"]
                and abs(current["known_mm"] - earlier["known_mm"]) <= repeat_mm
            ):
                rising, falling = (
                    (current, earlier)
                    if current["step_direction"] == "rise"
                    else (earlier, current)
                )
                hysteresis.append(
                    {
                        "condition": current["condition"],
                        "rise_start_s": rising["start_s"],
                        "fall_start_s": falling["start_s"],
                        "rise_mm": rising["known_mm"],
                        "fall_mm": falling["known_mm"],
                        "rise_minus_fall_error_mm": rising[
                            "equivalent_displacement_error_mm"
                        ]
                        - falling["equivalent_displacement_error_mm"],
                    }
                )
    return {
        "setup_mm": anchors.tolist(),
        "adjacent_angular_setup_gaps_degrees": calibration.anchor_gaps_degrees.tolist(),
        "drum_radius_mm": radius,
        "settle_s": settle,
        "max_gap_s": max_gap,
        "repeat_tolerance_mm": repeat_mm,
        "usable_plateaus": sum(row["usable"] for row in results),
        "plateaus": results,
        "directional_hysteresis": hysteresis,
    }


def fixture_emissions(streams, setup_path, tolerance):
    setup = json.loads(setup_path.read_bytes())
    time, readings, polar_clock, clock_error = recorded_stream(
        streams,
        "PolarControl",
        OUTLET_LABELS,
        tolerance,
        setup_path.name.removesuffix(".setup.json"),
    )
    setup_windows = np.array(
        [setup["windows_lsl_s"][name] for name in ("low", "middle", "high")],
        dtype=float,
    )
    if (
        setup_windows.shape != (3, 2)
        or not np.isfinite(setup_windows).all()
        or np.any(np.diff(setup_windows.ravel()) <= 0)
    ):
        raise ValueError("Expected one ordered low, middle and high Polar calibration")
    setup_end = setup_windows[-1, -1]
    if setup.get("feedback_mapping") == "paired_rotor":
        qualified_at = setup["paired_clock"]["confirmation_not_before_s"]
        if not np.isfinite(qualified_at):
            raise ValueError("Paired fixture needs a recorded clock qualification time")
        setup_end = max(setup_end, qualified_at)
    setup_end = correct_clock(setup_end, polar_clock)
    metadata = {
        "polar_clock_fit_max_residual_s": clock_error,
        "min_anchor_gap_deg": setup.get("min_anchor_gap_deg"),
    }
    return (
        time,
        readings[:, 0],
        setup_end,
        ThreeLevelCalibration(**setup["calibration"]),
        metadata,
    )


def fixture_packet_mode(setup):
    modes = [
        mode
        for mode in ("packet_short", *DIRECT_PACKET_MODES)
        if setup.get(f"{mode}_check") is not None
    ]
    if len(modes) > 1:
        raise ValueError("A fixture recording needs one declared packet comparison")
    return next(iter(modes), None)


def load_fixture_streams(xdf, setup, *gauge_selectors):
    selectors = [{"type": "PolarControl"}, *gauge_selectors]
    mode = fixture_packet_mode(setup)
    if setup.get("feedback_mapping") == "paired_rotor":
        selectors.extend(paired_raw_selectors(setup))
    elif mode is not None:
        packet_setup = setup[f"{mode}_check"]
        source_id = setup.get("comparison_source_id")
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("The Polar comparison requires its recorded source ID")
        selectors.append({"type": COMPARISON_TYPE, "source_id": source_id})
        if packet_setup.get("packet_inference_logged"):
            raw_id = setup.get("raw_osc_source_id")
            if not isinstance(raw_id, str) or not raw_id:
                raise ValueError(
                    "Exact packet replay requires its recorded OSC source ID"
                )
            selectors.append({"type": RAW_ACC_TYPE, "source_id": raw_id})
    streams, _ = load_xdf(
        str(xdf),
        synchronize_clocks=False,
        dejitter_timestamps=False,
        select_streams=selectors,
    )
    return streams


def fixture_packet_comparison(
    streams,
    setup,
    emitted,
    level,
    tolerance,
    score,
    *,
    setup_path,
    compare_offsets=False,
):
    if setup.get("feedback_mapping") == "paired_rotor":
        _, readings, clock, _ = recorded_stream(
            streams,
            "PolarControl",
            OUTLET_LABELS,
            tolerance,
            setup_path.name.removesuffix(".setup.json"),
        )
        capture, alternatives = paired_capture_audit(
            streams,
            setup,
            setup_path,
            readings,
            emitted,
            clock,
            tolerance,
            compare_offsets=compare_offsets,
        )
        comparison = {
            "alternatives": {
                name: score(branch) for name, branch in alternatives.items()
            }
        }
        if UNCORRECTED_PAIRED_SOURCE in alternatives:
            uncorrected = alternatives[UNCORRECTED_PAIRED_SOURCE]
            matched = np.isfinite(level) & np.isfinite(uncorrected)
            comparison["matched_offset_scores"] = {
                "shared_finite_ticks": int(matched.sum()),
                "offset_corrected": score(np.where(matched, level, np.nan)),
                "without_offset_correction": score(
                    np.where(matched, uncorrected, np.nan)
                ),
            }
        return {"paired_osc_capture": capture, "paired_comparison": comparison}
    mode = fixture_packet_mode(setup)
    if mode is None:
        return {}
    packet_setup = setup[f"{mode}_check"]
    labels = COMPARISON_MODES[mode]
    peer_time, peer, _, residual = recorded_stream(
        streams,
        COMPARISON_TYPE,
        labels,
        tolerance,
        setup["comparison_source_id"],
    )
    comparison = check_comparison(
        emitted, level, peer_time, peer, packet_setup, mode, tolerance
    )
    branches = {
        name: branch
        for name, branch in zip(labels, peer.T, strict=True)
        if name != comparison["feedback_mapping"]
    }
    if packet_setup.get("packet_inference_logged"):
        polar_id = setup_path.name.removesuffix(".setup.json")
        packet_name = f"{polar_id}.packets.csv"
        if packet_setup.get("packet_log") != packet_name:
            raise ValueError("Exact packet replay requires the matching packet log")
        _, readings, clock, _ = recorded_stream(
            streams, "PolarControl", OUTLET_LABELS, tolerance, polar_id
        )
        if np.any(correct_clock(readings[:, 3], clock) > emitted + tolerance):
            raise ValueError("A recorded Polar inference time follows its emission")
        receipts, decoded, capture = recorded_raw_acc(streams, setup, tolerance)
        check_osc_receipts(readings, clock, emitted, receipts, tolerance)
        sample_rate = setup["sample_rate_hz"]
        terminal_label = PACKET_AVERAGE_LEVELS[1]
        hold_label = PACKET_HOLD_LEVELS[-1]
        durations = {
            terminal_label: TERMINAL_AVERAGE_S,
            hold_label: HOLD_AVERAGE_S,
            FULL_PACKET_AVERAGE: None,
        }
        replay, averages = audit_recorded_packet_feedback(
            readings,
            peer,
            decoded,
            setup_path.with_name(packet_name),
            setup,
            labels.index(comparison["feedback_mapping"]),
            mode=mode,
            averages={
                name: width for name, width in durations.items() if name not in labels
            },
        )
        uncorrected = averages.pop(UNCORRECTED_SENSOR_SOURCE, None)
        if uncorrected is not None:
            shared = np.isfinite(level) & np.isfinite(uncorrected)
            comparison["matched_sensor_calibration_scores"] = {
                "shared_finite_ticks": int(shared.sum()),
                "with_sensor_calibration": score(np.where(shared, level, np.nan)),
                "without_sensor_calibration": score(
                    np.where(shared, uncorrected, np.nan)
                ),
            }
        branches.update(averages)
        terminal = (
            averages[terminal_label]
            if terminal_label in averages
            else peer[:, labels.index(terminal_label)]
        )
        hold = (
            averages[hold_label]
            if hold_label in averages
            else peer[:, labels.index(hold_label)]
        )
        direct = {
            PACKET_AVERAGE_LEVELS[0]: peer[:, labels.index(PACKET_AVERAGE_LEVELS[0])],
            terminal_label: terminal,
            hold_label: hold,
            FULL_PACKET_AVERAGE: averages[FULL_PACKET_AVERAGE],
        }
        matched = np.isfinite(np.column_stack(list(direct.values()))).all(axis=1)
        comparison["matched_average_scores"] = {
            "shared_finite_ticks": int(matched.sum()),
            "methods": {
                name: score(np.where(matched, branch, np.nan))
                for name, branch in direct.items()
            },
        }
        comparison["exact_replay"] = {
            **replay,
            "raw_osc_source_id": capture["source_id"],
            "terminal_average_samples": max(1, round(TERMINAL_AVERAGE_S * sample_rate)),
            "terminal_finite_ticks": int(np.isfinite(terminal).sum()),
            "hold_average_samples": max(1, round(HOLD_AVERAGE_S * sample_rate)),
            "hold_finite_ticks": int(np.isfinite(hold).sum()),
            "full_packet_finite_ticks": int(
                np.isfinite(averages[FULL_PACKET_AVERAGE]).sum()
            ),
        }
    return {
        "packet_comparison": {
            **comparison,
            "comparison_clock_fit_max_residual_s": residual,
            "alternatives": {name: score(branch) for name, branch in branches.items()},
        }
    }


def score_xdf(xdf, setup_path, protocol_path, settle, max_gap, repeat_mm, tolerance):
    protocol = json.loads(protocol_path.read_bytes())
    setup = json.loads(setup_path.read_bytes())
    paired = setup.get("feedback_mapping") == "paired_rotor"
    if paired:
        streams = load_fixture_streams(xdf, setup)
    else:
        streams, _ = load_xdf(
            str(xdf),
            synchronize_clocks=False,
            dejitter_timestamps=False,
            select_streams=[{"type": "PolarControl"}],
        )
    time, level, setup_end, calibration, metadata = fixture_emissions(
        streams, setup_path, tolerance
    )
    if any(row["start_s"] < setup_end for row in protocol["plateaus"]):
        raise ValueError("Score fixture plateaus after the independent Polar setup")

    def score(branch):
        return bench_scores(
            time,
            branch,
            protocol,
            calibration,
            settle,
            max_gap,
            repeat_mm,
        )

    comparison = (
        fixture_packet_comparison(
            streams, setup, time, level, tolerance, score, setup_path=setup_path
        )
        if paired
        else {}
    )
    return {**metadata, **score(level), **comparison}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xdf", type=Path)
    parser.add_argument("setup", type=Path)
    parser.add_argument("positions", type=Path)
    parser.add_argument("--settle-s", type=float, required=True)
    parser.add_argument("--clock-tolerance-s", type=float, required=True)
    parser.add_argument("--repeat-tolerance-mm", type=float, required=True)
    parser.add_argument("--max-gap-s", type=float, default=0.25)
    args = parser.parse_args()
    if not np.isfinite(args.clock_tolerance_s) or args.clock_tolerance_s <= 0:
        parser.error("--clock-tolerance-s must be positive and finite")
    report = score_xdf(
        args.xdf,
        args.setup,
        args.positions,
        args.settle_s,
        args.max_gap_s,
        args.repeat_tolerance_mm,
        args.clock_tolerance_s,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
