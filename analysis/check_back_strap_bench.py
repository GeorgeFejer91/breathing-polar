# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///
"""Score raw strap travel, drum travel and causal Polar output on the shared XDF clock."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_back_strap_play import (
    apply_strap_play,
    fit_midpoint_reversals,
    held_out_summary,
)
from check_polar_combiner import (
    intervals,
    observations,
    tracking_error_p95,
    waveform_windows,
)
from check_polar_linkage import (
    HOLD_S,
    fixture_emissions,
    fixture_packet_comparison,
    level_to_mm,
    load_fixture_streams,
)
from export_wearer_control import recorded_stream
from score_wearer_control import observed_at
from stream_combiner_gauges import TRAVEL_LABELS, TRAVEL_TYPE


def measured_window(
    condition,
    start,
    stop,
    time,
    input_mm,
    carriage,
    emitted,
    polar,
    max_gap,
    guide=None,
):
    row = {"condition": condition, "start_s": start, "end_s": stop}
    channels = [
        ("input", time, input_mm),
        ("carriage", time, carriage),
        ("polar", emitted, polar),
    ]
    if guide is not None:
        channels.append(("guide", time, guide))
    for name, clock, values in channels:
        coverage, result = observations(clock, values[:, None], start, stop, max_gap)
        row[f"{name}_coverage"] = coverage
        if result is not None:
            row[f"{name}_mm"] = float(result["late"][0])
            row[f"{name}_range_mm"] = float(result["range"][0])
            row[f"{name}_drift_mm"] = float(result["late"][0] - result["early"][0])
    return row


def measure_reversal(plateaus, check, ratio, repeat_mm, quiet_mm):
    indices = [check[key] for key in ("approach", "from", "to")]
    direction = check["direction"]
    target = float(check["target_input_step_mm"])
    if (
        not all(
            isinstance(index, int) and not isinstance(index, bool) for index in indices
        )
        or not 0 <= indices[0] < indices[1] < indices[2] < len(plateaus)
        or direction not in (-1, 1)
        or not np.isfinite(target)
        or target <= 0
    ):
        raise ValueError("Invalid back strap reversal specification")
    approach, start, stop = (plateaus[i] for i in indices)
    if any(row["condition"] != check["condition"] for row in (approach, start, stop)):
        raise ValueError("Reversal indices must belong to their labelled test")

    result = {
        "condition": check["condition"],
        "direction": direction,
        "target_input_step_mm": direction * target,
        "target_carriage_step_mm": direction * target / ratio,
        "actual_input_step_mm": None,
        "input_carriage_equivalent_mm": None,
        "input_command_loss_mm": None,
        "carriage_step_mm": None,
        "mechanical_gain": None,
        "mechanical_loss_mm": None,
        "polar_step_mm": None,
        "readout_gain": None,
        "readout_loss_mm": None,
        "overall_gain": None,
        "outcome": "input_unavailable",
    }
    if not all("input_mm" in row for row in (approach, start, stop)):
        return result
    approach_step = (start["input_mm"] - approach["input_mm"]) / ratio
    input_step = stop["input_mm"] - start["input_mm"]
    expected = input_step / ratio
    result.update(
        actual_input_step_mm=input_step,
        input_carriage_equivalent_mm=expected,
        input_command_loss_mm=target / ratio - direction * expected,
    )
    if direction * expected <= repeat_mm or -direction * approach_step <= repeat_mm:
        return {**result, "outcome": "unconfirmed_input_reversal"}
    if any(row["input_range_mm"] / ratio > quiet_mm for row in (approach, start, stop)):
        return {**result, "outcome": "input_not_steady"}
    if not all("carriage_mm" in row for row in (start, stop)):
        return {**result, "outcome": "carriage_unavailable"}
    drum_step = stop["carriage_mm"] - start["carriage_mm"]
    result.update(
        carriage_step_mm=drum_step,
        mechanical_gain=drum_step / expected,
        mechanical_loss_mm=direction * (expected - drum_step),
        outcome="polar_unavailable",
    )
    if all("polar_mm" in row for row in (start, stop)):
        polar_step = stop["polar_mm"] - start["polar_mm"]
        result.update(
            polar_step_mm=polar_step,
            readout_gain=polar_step / drum_step if abs(drum_step) > repeat_mm else None,
            readout_loss_mm=direction * (drum_step - polar_step),
            overall_gain=polar_step / expected,
            outcome="measured",
        )
    return result


def measure_guide_hold(plateaus, check, measure, ratio, quiet_mm, repeat_mm):
    indices = [check[key] for key in ("before", "during", "after")]
    target = float(check["target_guide_step_mm"])
    condition = check["condition"]
    if (
        any(type(index) is not int for index in indices)
        or not 0 <= indices[0] < indices[1] < indices[2] < len(plateaus)
        or indices[2] - indices[0] != 2
        or not np.isfinite(target)
        or target == 0
    ):
        raise ValueError("Invalid guide hold specification")
    before, during, after = rows = [plateaus[i] for i in indices]
    if any(row["condition"] != condition for row in rows):
        raise ValueError("Guide hold indices must belong to their labelled test")

    input_span = measure(condition, before["start_s"], after["end_s"])
    result = {
        "condition": condition,
        "target_guide_step_mm": target,
        "anchor_coverage": input_span["input_coverage"],
        "outcome": "anchor_unavailable",
    }
    if "input_range_mm" not in input_span or not all("input_mm" in row for row in rows):
        return result
    anchor_range = input_span["input_range_mm"] / ratio
    result["anchor_range_carriage_mm"] = anchor_range
    if anchor_range > quiet_mm:
        return {**result, "outcome": "anchor_moved"}
    if not all("guide_mm" in row for row in rows):
        return {**result, "outcome": "guide_unavailable"}
    guide_step = during["guide_mm"] - before["guide_mm"]
    guide_return = after["guide_mm"] - before["guide_mm"]
    result.update(guide_step_mm=guide_step, guide_return_mm=guide_return)
    if (
        np.sign(target) * guide_step <= repeat_mm
        or abs(guide_step - target) > quiet_mm + repeat_mm
        or abs(guide_return) > quiet_mm
        or any(row["guide_range_mm"] > quiet_mm for row in rows)
    ):
        return {**result, "outcome": "guide_motion_unconfirmed"}

    anchor_step = (during["input_mm"] - before["input_mm"]) / ratio
    anchor_return = (after["input_mm"] - before["input_mm"]) / ratio
    for channel in ("carriage", "polar"):
        key = f"{channel}_mm"
        if all(key in row for row in rows):
            result[f"{channel}_false_step_mm"] = during[key] - before[key] - anchor_step
            result[f"{channel}_return_error_mm"] = (
                after[key] - before[key] - anchor_return
            )
            result[f"{channel}_hold_range_mm"] = during[f"{channel}_range_mm"]
    if "carriage_false_step_mm" not in result:
        return {**result, "outcome": "carriage_unavailable"}
    if "polar_false_step_mm" not in result:
        return {**result, "outcome": "polar_unavailable"}
    result["readout_step_error_mm"] = (
        result["polar_false_step_mm"] - result["carriage_false_step_mm"]
    )
    result["outcome"] = "measured"
    return result


def score_back_strap(
    time,
    input_mm,
    carriage,
    emitted,
    level,
    protocol,
    setup_end,
    *,
    settle,
    max_gap,
    repeat_mm,
    quiet_mm,
    guide=None,
    play_fit=None,
):
    ratio = protocol.get("reduction")
    anchors = np.asarray(protocol["setup_mm"], dtype=float)
    min_excursion = float(protocol["min_cycle_excursion_mm"])
    if (
        protocol.get("mechanism") != "back_strap"
        or ratio not in (1, 1.5, 2, 3, 4)
        or anchors.shape != (3,)
        or not np.isfinite(
            [*anchors, setup_end, settle, max_gap, repeat_mm, quiet_mm, min_excursion]
        ).all()
        or np.any(np.diff(anchors) <= 0)
        or settle < 0
        or min(max_gap, repeat_mm, quiet_mm, min_excursion) <= 0
    ):
        raise ValueError(
            "Use a generated back strap protocol and positive measurement tolerances"
        )
    polar = level_to_mm(level, anchors)
    if play_fit is not None:
        polar = apply_strap_play(emitted, polar, *play_fit, max_gap)
    output = observed_at(np.column_stack((emitted, polar)), time, max_gap)
    expected = anchors[1] + input_mm / ratio
    errors = {"mechanical": carriage - expected, "readout": output - carriage}

    def measure(condition, start, stop):
        return measured_window(
            condition,
            start,
            stop,
            time,
            input_mm,
            carriage,
            emitted,
            polar,
            max_gap,
            guide,
        )

    plateaus = [
        {**measure(c, a + settle, b), "marked_start_s": a}
        for c, a, b in intervals(protocol, "plateaus", setup_end, settle + HOLD_S)
    ]
    holds = []
    for condition, start, stop in intervals(protocol, "box_holds", setup_end, 0):
        row = measure(condition, start, stop)
        duration = stop - start
        quiet_input = (
            duration >= HOLD_S - 1e-8
            and row.get("input_range_mm", np.inf) / ratio <= quiet_mm
        )
        quiet_drum = (
            duration >= HOLD_S - 1e-8
            and row.get("carriage_range_mm", np.inf) <= quiet_mm
        )
        row.update(
            duration_s=duration,
            verified_input_hold=quiet_input,
            verified_carriage_hold=quiet_drum,
        )
        if quiet_input:
            for name, error in errors.items():
                row[f"first_second_{name}_p95_mm"] = tracking_error_p95(
                    time, error, start, start + 1, max_gap
                )
                row[f"last_second_{name}_p95_mm"] = tracking_error_p95(
                    time, error, stop - 1, stop, max_gap
                )
        holds.append(row)
    readings = np.column_stack(
        (input_mm, np.full_like(input_mm, np.nan), carriage, expected)
    )
    report = {
        "mechanism": "back_strap",
        "reduction": ratio,
        "setup_mm": anchors.tolist(),
        "settle_s": settle,
        "max_gap_s": max_gap,
        "repeat_tolerance_mm": repeat_mm,
        "quiet_tolerance_mm": quiet_mm,
        "plateaus": plateaus,
        "reversals": [
            measure_reversal(plateaus, check, ratio, repeat_mm, quiet_mm)
            for check in protocol["reversals"]
        ],
        "box_holds": holds,
        "waveforms": waveform_windows(
            intervals(protocol, "waveforms", setup_end, 0),
            time,
            readings,
            output,
            min_excursion,
            max_gap,
        ),
    }
    if "guide_holds" in protocol:
        report["guide_holds"] = [
            measure_guide_hold(plateaus, check, measure, ratio, quiet_mm, repeat_mm)
            for check in protocol["guide_holds"]
        ]
    return report


def score_xdf(
    xdf,
    setup_path,
    windows_path,
    source_id,
    tolerance,
    *,
    check_strap_play=False,
    **scoring,
):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Clock tolerance must be positive and finite")
    protocol = json.loads(windows_path.read_bytes())
    setup = json.loads(setup_path.read_bytes())
    streams = load_fixture_streams(
        xdf, setup, {"type": TRAVEL_TYPE, "source_id": source_id}
    )
    emitted, level, setup_end, calibration, metadata = fixture_emissions(
        streams, setup_path, tolerance
    )
    if not -np.pi / 2 < calibration.low_angle < 0 < calibration.high_angle < np.pi / 2:
        raise ValueError("Invalid Polar anchor angles for the fixture")
    time, readings, _, residual = recorded_stream(
        streams, TRAVEL_TYPE, TRAVEL_LABELS, tolerance, source_id
    )

    def score(branch, *, play_fit=None):
        return score_back_strap(
            time,
            readings[:, 0],
            readings[:, 2],
            emitted,
            branch,
            protocol,
            setup_end,
            guide=readings[:, 1] if "guide_holds" in protocol else None,
            play_fit=play_fit,
            **scoring,
        )

    comparison = fixture_packet_comparison(
        streams,
        setup,
        emitted,
        level,
        tolerance,
        score,
        setup_path=setup_path,
        compare_offsets=True,
    )
    baseline = score(level)
    report = {
        **metadata,
        "travel_clock_fit_max_residual_s": residual,
        **baseline,
        **comparison,
    }
    if check_strap_play:
        fit = fit_midpoint_reversals(
            time, readings[:, 0], readings[:, 2], protocol, baseline
        )
        comparison = report["strap_play"] = {"fit": fit}
        if fit["status"] == "resolved":
            corrected = score(
                level, play_fit=(fit["radius_mm"], fit["direct_fraction"])
            )
            comparison["held_out"] = held_out_summary(
                corrected, protocol, fit["fit_end_s"]
            )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("xdf", type=Path)
    cli.add_argument("setup", type=Path)
    cli.add_argument("windows", type=Path)
    cli.add_argument("--travel-source-id", required=True)
    cli.add_argument("--settle-s", type=float, required=True)
    cli.add_argument("--clock-tolerance-s", type=float, required=True)
    cli.add_argument("--repeat-tolerance-mm", type=float, required=True)
    cli.add_argument("--quiet-tolerance-mm", type=float, required=True)
    cli.add_argument("--max-gap-s", type=float, default=0.25)
    cli.add_argument(
        "--check-strap-play",
        action="store_true",
        help="fit play from both middle reversals and score held-out correction",
    )
    args = cli.parse_args()
    report = score_xdf(
        args.xdf,
        args.setup,
        args.windows,
        args.travel_source_id,
        args.clock_tolerance_s,
        check_strap_play=args.check_strap_play,
        settle=args.settle_s,
        max_gap=args.max_gap_s,
        repeat_mm=args.repeat_tolerance_mm,
        quiet_mm=args.quiet_tolerance_mm,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
