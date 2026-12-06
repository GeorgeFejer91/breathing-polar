# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///
"""Score weighted-pivot reversals under measured cord load and optional slide motion."""

import argparse
import json
from dataclasses import asdict, dataclass

import numpy as np
from check_polar_combiner import observations
from check_polar_linkage import EDGE_S, HOLD_S
from check_support_tilt import (
    fixture_arguments,
    fixture_settings,
    score_fixture_recording,
)
from check_tilt_reversals import (
    DETECTION_MM,
    max_pair_mismatch,
    measure_pair,
    paired_windows,
    require_pair_tolerances,
    trace_window,
)

CONFIRM_S = 0.20
EARLY_S = 1.0


@dataclass(frozen=True)
class PivotLoad:
    lever_arm_mm: float
    target_mnm: float
    match_mnm: float

    def __post_init__(self):
        if not (
            np.isfinite((self.lever_arm_mm, self.target_mnm, self.match_mnm)).all()
            and self.lever_arm_mm > 0
            and self.match_mnm > 0
            and (self.target_mnm == 0 or self.match_mnm < self.target_mnm)
        ):
            raise ValueError(
                "Provide a positive lever arm and tolerance with a zero target or a target above tolerance"
            )


@dataclass(frozen=True)
class SlideCheck:
    source_id: str
    min_excursion_mm: float
    match_mm: float
    max_gap_s: float

    def __post_init__(self):
        values = (self.min_excursion_mm, self.match_mm, self.max_gap_s)
        if (
            not self.source_id.strip()
            or not np.isfinite(values).all()
            or not 0 < self.match_mm < self.min_excursion_mm
            or self.max_gap_s <= 0
        ):
            raise ValueError(
                "Set the slide source, positive gap, and matching tolerance below the minimum excursion"
            )


def observe(source, start, stop, max_gap):
    stamps, values = source
    return observations(stamps, values[:, None], start, stop, max_gap)


def load_trace(force, marks, settings, load, direction):
    change_start, change_end = marks["change"]
    start = marks["before"][0] + settings.settle_s
    after, stop = marks["after"]
    coverage, full = observe(force, start, stop, settings.max_gap_s)
    _, before = observe(force, start, change_start, settings.max_gap_s)
    _, settled = observe(force, after + settings.settle_s, stop, settings.max_gap_s)
    if full is None or before is None or settled is None:
        return coverage, None

    zero = float(before["late"][0])
    end = float(settled["late"][0])
    target = load.target_mnm - load.match_mnm
    time, values = trace_window(force, change_start, stop)
    signed_load = -direction * (values - zero)
    reaches = np.isfinite(values) & (signed_load >= target)
    onset = float(time[reaches][0]) if load.target_mnm > 0 and reaches.any() else None
    extreme = signed_load[np.isfinite(signed_load)]
    peak = float(np.max(extreme))
    return coverage, {
        "baseline_mnm": zero,
        "applied_mnm": end - zero,
        "peak_opposing_mnm": peak,
        "before_range_mnm": float(before["range"][0]),
        "after_range_mnm": float(settled["range"][0]),
        "target_reached_s": onset,
        "confirmed": bool(
            abs(-direction * (end - zero) - load.target_mnm) <= load.match_mnm
            and max(before["range"][0], settled["range"][0]) <= load.match_mnm
            and peak <= load.target_mnm + load.match_mnm
            and np.min(extreme) >= -load.match_mnm
            and (
                load.target_mnm == 0
                or (onset is not None and onset <= change_end + settings.max_gap_s)
            )
        ),
    }


def held_readout(marks, sources, settings):
    before, before_end = marks["before"]
    after = marks["after"][0]
    result = {}
    for channel in ("carrier", "drum", "polar"):
        _, initial = observe(
            sources[channel], before + settings.settle_s, before_end, settings.max_gap_s
        )
        coverage, hold = observe(
            sources[channel], after, after + HOLD_S, settings.max_gap_s
        )
        if initial is None or hold is None:
            return None
        result[channel] = {
            "coverage": coverage,
            "settled_change_deg": float(hold["late"][0] - initial["late"][0]),
            "range_deg": float(hold["range"][0]),
            "drift_deg": float(hold["late"][0] - hold["early"][0]),
        }
    return result


def slide_motion(encoder, move, control, slide):
    diagnostics = {}
    hold_offsets = []
    for role, marks in (("move", move), ("control", control)):
        change, after = marks["change"][0], marks["after"][0]
        stop = after + HOLD_S
        full_coverage, _ = observe(encoder, change - EARLY_S, stop, slide.max_gap_s)
        hold_coverage, hold = observe(encoder, after, stop, slide.max_gap_s)
        _, held_position = trace_window(encoder, after, stop)
        hold_offsets.append(after - change)
        diagnostics[role] = {
            "coverage": full_coverage,
            "hold_coverage": hold_coverage,
            "hold_excursion_mm": (
                None
                if hold is None
                else float(
                    np.ptp(
                        np.quantile(
                            held_position[np.isfinite(held_position)], [0.05, 0.95]
                        )
                    )
                )
            ),
        }
    if not all(
        row["coverage"]["usable"] and row["hold_coverage"]["usable"]
        for row in diagnostics.values()
    ):
        return diagnostics, "slide_unavailable"
    if (
        min(row["hold_excursion_mm"] for row in diagnostics.values())
        < slide.min_excursion_mm
    ):
        return diagnostics, "slide_unconfirmed"
    mismatch = max_pair_mismatch(
        encoder, move, control, before_s=EARLY_S, hold_s=HOLD_S
    )
    hold_difference = abs(hold_offsets[0] - hold_offsets[1])
    diagnostics.update(
        max_pair_mismatch_mm=mismatch, hold_onset_mismatch_s=hold_difference
    )
    if (
        mismatch is None
        or mismatch > slide.match_mm
        or hold_difference > slide.max_gap_s
    ):
        return diagnostics, "slide_mismatch"
    return diagnostics, None


def first_sustained(time, steps, max_gap, *, threshold=DETECTION_MM):
    qualified = np.flatnonzero(np.isfinite(steps) & (steps >= threshold))
    if len(qualified) < 2:
        return None
    breaks = (
        np.flatnonzero((np.diff(qualified) > 1) | (np.diff(time[qualified]) > max_gap))
        + 1
    )
    for run in np.split(time[qualified], breaks):
        ends = run[run >= run[0] + CONFIRM_S - 1e-8]
        if len(ends):
            return float(ends[0])
    return None


def hold_steps(source, marks, settings, mm_per_degree):
    before_end = marks["before"][1]
    hold_end = marks["after"][0] + HOLD_S
    _, before = trace_window(source, before_end - EDGE_S, before_end)
    _, final = trace_window(source, hold_end - EARLY_S, hold_end)
    change_start = marks["change"][0]
    time, after = trace_window(source, change_start, hold_end)
    baseline = np.median(before[np.isfinite(before)])
    return (
        time - change_start,
        (after - baseline) * mm_per_degree,
        float((np.median(final[np.isfinite(final)]) - baseline) * mm_per_degree),
    )


def paired_hold_result(polar, move, control, direction, settings, mm_per_degree):
    time, steps, final = hold_steps(polar, move, settings, mm_per_degree)
    confirmed = first_sustained(time, direction * steps, settings.max_gap_s)
    time, steps, control_final = hold_steps(polar, control, settings, mm_per_degree)
    responses = [
        first_sustained(time, sign * steps, settings.max_gap_s) for sign in (-1, 1)
    ]
    false_time = min((value for value in responses if value is not None), default=None)
    timely = confirmed is not None and confirmed <= EARLY_S + 1e-8
    retained = direction * final >= DETECTION_MM
    false_control = false_time is not None or abs(control_final) >= DETECTION_MM
    return {
        "confirmation_after_command_s": confirmed,
        "false_confirmation_after_command_s": false_time,
        "move_final_second_mm": final,
        "control_final_second_mm": control_final,
        "timely": timely,
        "retained": retained,
        "false_control": false_control,
        "late_false_control": false_time is not None and false_time > EARLY_S + 1e-8,
        "passed": timely and retained and not false_control,
    }


def score_pair(
    name,
    pair,
    sources,
    settings,
    load,
    step_tolerance,
    support_match,
    *,
    fixed_support,
    slide=None,
):
    row = measure_pair(
        name,
        pair,
        sources,
        settings,
        step_tolerance,
        support_match,
        fixed_support=fixed_support,
    )
    if row["outcome"] != "measured":
        return row
    direction, move = pair["move"]
    _, control = pair["control"]
    if slide is not None:
        row["slide"], failure = slide_motion(sources["slide"], move, control, slide)
        if failure is not None:
            return {**row, "outcome": failure}
    stamps, force = sources["force"]
    torque = stamps, force * load.lever_arm_mm
    row["load"] = {}
    conditions = {}
    for role, marks in (("move", move), ("control", control)):
        coverage, result = load_trace(torque, marks, settings, load, direction)
        row["load"][role] = {"coverage": coverage, "measurement": result}
        if result is None:
            return {**row, "outcome": "load_unavailable"}
        if not result["confirmed"]:
            return {**row, "outcome": "load_unconfirmed"}
        conditions[role] = result
    mismatch = max_pair_mismatch(torque, move, control)
    row["load"]["max_pair_mismatch_mnm"] = mismatch
    if (
        mismatch is None
        or mismatch > load.match_mnm
        or abs(
            conditions["move"]["baseline_mnm"] - conditions["control"]["baseline_mnm"]
        )
        > load.match_mnm
    ):
        return {**row, "outcome": "load_mismatch"}

    mm_per_degree = settings.ratio * settings.radius_mm * np.pi / 180
    row["four_second_holds"] = {}
    for role, marks in (("move", move), ("control", control)):
        hold = held_readout(marks, sources, settings)
        if hold is None:
            return {**row, "outcome": "hold_unavailable"}
        carrier = hold["carrier"]["settled_change_deg"] * mm_per_degree
        row["four_second_holds"][role] = {
            **hold,
            "carrier_equivalent_step_mm": carrier,
            "polar_range_mm": hold["polar"]["range_deg"] * mm_per_degree,
            "polar_drift_mm": hold["polar"]["drift_deg"] * mm_per_degree,
            "polar_residual_after_carrier_and_drum_mm": (
                hold["polar"]["settled_change_deg"]
                - hold["drum"]["settled_change_deg"]
                - hold["carrier"]["settled_change_deg"]
            )
            * mm_per_degree,
        }
    if slide is not None:
        row["full_hold_score"] = paired_hold_result(
            sources["polar"], move, control, direction, settings, mm_per_degree
        )
    return {
        **row,
        "outcome": "qualified_load",
        "hidden_reversal": not row["detected"] and not row["control_false_movement"],
        "settled_input_error_mm": row["move_polar_step_mm"] - row["input_step_mm"],
    }


def score_xdf(
    xdf,
    setup,
    travel_id,
    angle_id,
    load_id,
    marker_id,
    tolerance,
    settings,
    load,
    step_tolerance,
    support_match,
    *,
    fixed_support=False,
    slide=None,
):
    require_pair_tolerances(step_tolerance, support_match, settings)

    def evaluate(blocks, setup_end, sources, settings):
        pairs = paired_windows(blocks, setup_end, settings.settle_s)
        results = [
            score_pair(
                name,
                pair,
                sources,
                settings,
                load,
                step_tolerance,
                support_match,
                fixed_support=fixed_support,
                slide=slide,
            )
            for name, pair in pairs.items()
        ]
        qualified = [row for row in results if row["outcome"] == "qualified_load"]
        result = {
            "weighted_pivot_pairs": results,
            "summary": {
                "recorded_pairs": len(results),
                "qualified_pairs": len(qualified),
                "detected": sum(row["detected"] for row in qualified),
                "false_controls": sum(
                    row["control_false_movement"] for row in qualified
                ),
                "hidden_reversals": sum(row["hidden_reversal"] for row in qualified),
            },
        }
        if slide is not None:
            holds = [row["full_hold_score"] for row in qualified]
            result["summary"].update(
                full_hold_passes=sum(hold["passed"] for hold in holds),
                timely_reversals=sum(hold["timely"] for hold in holds),
                retained_reversals=sum(hold["retained"] for hold in holds),
                full_hold_false_controls=sum(hold["false_control"] for hold in holds),
                late_false_controls=sum(hold["late_false_control"] for hold in holds),
            )
        return result

    return {
        "load_settings": asdict(load),
        "fixed_support": fixed_support,
        **({"slide_settings": asdict(slide)} if slide is not None else {}),
        **score_fixture_recording(
            xdf,
            setup,
            travel_id,
            angle_id,
            marker_id,
            tolerance,
            settings,
            evaluate,
            load_id=load_id,
            slide_id=slide.source_id if slide is not None else None,
        ),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    fixture_arguments(cli)
    cli.add_argument("--load-source-id", required=True)
    cli.add_argument("--lever-arm-mm", type=float, required=True)
    cli.add_argument("--target-mnm", type=float, required=True)
    cli.add_argument("--load-tolerance-mnm", type=float, required=True)
    cli.add_argument("--step-tolerance-mm", type=float, required=True)
    cli.add_argument("--support-match-deg", type=float, required=True)
    cli.add_argument("--slide-source-id")
    cli.add_argument("--min-slide-excursion-mm", type=float)
    cli.add_argument("--slide-match-mm", type=float)
    cli.add_argument("--slide-max-gap-s", type=float)
    cli.add_argument(
        "--fixed-support",
        action="store_true",
        help="Require the chassis angle to stay fixed",
    )
    args = cli.parse_args()
    encoder = (
        args.slide_source_id,
        args.min_slide_excursion_mm,
        args.slide_match_mm,
        args.slide_max_gap_s,
    )
    if any(value is not None for value in encoder) and any(
        value is None for value in encoder
    ):
        cli.error(
            "Supply --slide-source-id, --min-slide-excursion-mm, --slide-match-mm, and --slide-max-gap-s together"
        )
    slide = SlideCheck(*encoder) if args.slide_source_id is not None else None
    report = score_xdf(
        args.xdf,
        args.setup,
        args.travel_source_id,
        args.angle_source_id,
        args.load_source_id,
        args.marker_source_id,
        args.clock_tolerance_s,
        fixture_settings(args),
        PivotLoad(args.lever_arm_mm, args.target_mnm, args.load_tolerance_mnm),
        args.step_tolerance_mm,
        args.support_match_deg,
        fixed_support=args.fixed_support,
        slide=slide,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
