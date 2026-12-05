# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///
"""Score weighted-pivot reversals and fixed-length controls with measured cord load."""

import argparse
import json
from dataclasses import asdict, dataclass

import numpy as np
from check_polar_combiner import observations
from check_polar_linkage import HOLD_S
from check_support_tilt import (
    fixture_arguments,
    fixture_settings,
    score_fixture_recording,
)
from check_tilt_reversals import (
    max_pair_mismatch,
    measure_pair,
    paired_windows,
    require_pair_tolerances,
    trace_window,
)


@dataclass(frozen=True)
class PivotLoad:
    lever_arm_mm: float
    target_mnm: float
    match_mnm: float

    def __post_init__(self):
        if not (
            np.isfinite((self.lever_arm_mm, self.target_mnm, self.match_mnm)).all()
            and self.lever_arm_mm > 0
            and 0 < self.match_mnm < self.target_mnm
        ):
            raise ValueError(
                "Provide a positive lever arm and load tolerance smaller than the target torque"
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
    onset = float(time[reaches][0]) if reaches.any() else None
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
            and onset is not None
            and onset <= change_end + settings.max_gap_s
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


def score_pair(
    name, pair, sources, settings, load, step_tolerance, support_match, *, fixed_support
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
            )
            for name, pair in pairs.items()
        ]
        qualified = [row for row in results if row["outcome"] == "qualified_load"]
        return {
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

    return {
        "load_settings": asdict(load),
        "fixed_support": fixed_support,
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
    cli.add_argument(
        "--fixed-support",
        action="store_true",
        help="Require the chassis angle to stay fixed",
    )
    args = cli.parse_args()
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
    )
    print(json.dumps(report, indent=2, allow_nan=False))
