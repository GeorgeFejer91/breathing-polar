# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///
"""Score paired strap reversals and fixed-length controls with measured support tilt."""

import argparse
import json
from collections import defaultdict

import numpy as np
from check_polar_combiner import observations
from check_polar_linkage import HOLD_S
from check_support_tilt import (
    fixture_arguments,
    fixture_settings,
    score_fixture_recording,
)

STEP_MM = 0.48
DETECTION_MM = STEP_MM / 2
WINDOWS = (
    ("hold", "approach"),
    ("hold", "before"),
    ("transition", "change"),
    ("hold", "after"),
)


def paired_windows(blocks, setup_end, settle):
    groups = defaultdict(dict)
    for block in blocks:
        label, name = block["condition"], block["name"]
        events = block["opportunities"]
        role = "control" if label == "still" else "move"
        if (
            label not in ("rise", "fall", "still")
            or role in groups[name]
            or block["score_cycles"]
            or block["cues"]
            or block["start_s"] < setup_end
            or tuple((row["kind"], row["label"]) for row in events) != WINDOWS
        ):
            raise ValueError(
                "Mark one rise or fall block and one still block with the same name and ordered dwells"
            )
        marks = {
            event["label"]: (event["start_mark_s"], event["end_mark_s"])
            for event in events
        }
        if marks["approach"][1] - marks["approach"][0] < settle + 0.5 - 1e-8 or any(
            marks[k][1] - marks[k][0] < HOLD_S - 1e-8 for k in ("before", "after")
        ):
            raise ValueError(
                "Mark a settled approach and four-second before and after dwells"
            )
        groups[name][role] = (1 if label == "rise" else -1, marks)
    if not groups or any(set(pair) != {"move", "control"} for pair in groups.values()):
        raise ValueError("Each reversal needs its own fixed-length control")
    return groups


def trace_window(source, start, stop):
    time, values = source
    inside = (time >= start) & (time < stop)
    return time[inside], values[inside]


def max_pair_mismatch(source, move, control, *, before_s=0, hold_s=None):
    traces = []
    for marks in (move, control):
        start = marks["change"][0]
        stop = marks["after"][1] if hold_s is None else marks["after"][0] + hold_s
        stamps, values = trace_window(source, start - before_s, stop)
        valid = np.isfinite(values)
        traces.append((stamps[valid] - start, values[valid]))
    (ta, a), (tb, b) = traces
    if not len(ta) or not len(tb):
        return None
    start, stop = max(ta[0], tb[0]), min(ta[-1], tb[-1])
    common = np.union1d(ta, tb)
    common = common[(common >= start) & (common <= stop)]
    if len(common) < 3:
        return None
    return float(np.max(abs(np.interp(common, ta, a) - np.interp(common, tb, b))))


def first_confirmed(time, levels, baseline, direction, max_gap):
    crosses = direction * (levels - baseline) >= DETECTION_MM
    adjacent = np.diff(time) <= max_gap
    confirmed = np.flatnonzero(
        crosses[:-2] & crosses[1:-1] & crosses[2:] & adjacent[:-1] & adjacent[1:]
    )
    return float(time[confirmed[0] + 2]) if len(confirmed) else None


def measure_pair(
    name, pair, sources, settings, step_tolerance, support_match, *, fixed_support=False
):
    direction, move = pair["move"]
    _, control = pair["control"]
    row = {"name": name, "direction": direction, "outcome": "anchor_unavailable"}

    def observe(channel, start, stop):
        time, values = sources[channel]
        return observations(time, values[:, None], start, stop, settings.max_gap_s)

    measured = {}
    for role, marks in (("move", move), ("control", control)):
        series = measured[role] = {}
        start = marks["before"][0] + settings.settle_s
        stop = marks["after"][1]
        for channel in ("anchor", "support", "drum", "polar"):
            coverage, full = observe(channel, start, stop)
            row[f"{role}_{channel}_coverage"] = coverage
            if full is None:
                return {**row, "outcome": f"{channel}_unavailable"}
            if (
                fixed_support
                and channel == "support"
                and full["range"][0] > settings.quiet_angle_deg
            ):
                return {**row, "outcome": "support_moved"}
            if (
                role == "control"
                and channel == "anchor"
                and full["range"][0] > settings.quiet_input_mm
            ):
                return {**row, "outcome": "control_anchor_moved"}
            steps = (
                ("approach", "before", "after")
                if channel == "anchor"
                else ("before", "after")
            )
            plateaus = [
                observe(channel, marks[k][0] + settings.settle_s, marks[k][1])[1]
                for k in steps
            ]
            if any(state is None for state in plateaus):
                return {**row, "outcome": f"{channel}_unavailable"}
            series[channel] = plateaus

    def level(state):
        return float(state["late"][0])

    def step(states):
        return level(states[-1]) - level(states[-2])

    a, b = measured["move"], measured["control"]
    anchor_step = step(a["anchor"])
    row["input_step_mm"] = anchor_step
    if (
        abs(direction * anchor_step - STEP_MM) > step_tolerance
        or any(
            state["range"][0] > settings.quiet_input_mm
            for state in (*a["anchor"], *b["anchor"])
        )
        or any(
            direction * (level(states[0]) - level(states[1])) < DETECTION_MM
            for states in (a["anchor"], b["anchor"])
        )
        or any(
            abs(level(x) - level(y)) > settings.quiet_input_mm
            for x, y in zip(a["anchor"][:2], b["anchor"][:2], strict=True)
        )
    ):
        return {**row, "outcome": "input_step_unconfirmed"}

    support_delta = (step(a["support"]), step(b["support"]))
    mismatch = max_pair_mismatch(sources["support"], move, control)
    row.update(support_steps_deg=support_delta, support_max_mismatch_deg=mismatch)
    if (
        mismatch is None
        or mismatch > support_match
        or (not fixed_support and min(map(abs, support_delta)) < settings.min_tilt_deg)
        or abs(level(a["support"][0]) - level(b["support"][0])) > support_match
        or any(
            state["range"][0] > settings.quiet_angle_deg
            for state in (*a["support"], *b["support"])
        )
    ):
        return {**row, "outcome": "support_mismatch"}

    strap_per_degree = settings.radius_mm * settings.ratio * np.pi / 180
    move_polar, control_polar = (
        step(series["polar"]) * strap_per_degree for series in (a, b)
    )
    move_drum, control_drum = (
        step(series["drum"]) * strap_per_degree for series in (a, b)
    )
    stamps, values = trace_window(
        sources["polar"], control["change"][0], control["after"][1]
    )
    control_peak = float(
        np.nanmax(abs(values - level(b["polar"][0]))) * strap_per_degree
    )
    times, inputs = trace_window(sources["anchor"], move["change"][0], move["after"][1])
    input_response = first_confirmed(
        times, inputs, level(a["anchor"][1]), direction, settings.max_gap_s
    )
    times, shown = trace_window(sources["polar"], move["change"][0], move["after"][1])
    output_response = first_confirmed(
        times,
        shown * strap_per_degree,
        level(a["polar"][0]) * strap_per_degree,
        direction,
        settings.max_gap_s,
    )
    matched = move_polar - control_polar
    return {
        **row,
        "outcome": "measured",
        "move_polar_step_mm": move_polar,
        "control_polar_step_mm": control_polar,
        "matched_polar_step_mm": matched,
        "matched_gain": matched / anchor_step,
        "move_drum_equivalent_mm": move_drum,
        "control_drum_equivalent_mm": control_drum,
        "control_peak_mm": control_peak,
        "move_hold_drift_mm": float(
            (a["polar"][-1]["late"][0] - a["polar"][-1]["early"][0]) * strap_per_degree
        ),
        "detected": bool(direction * move_polar >= DETECTION_MM),
        "control_false_movement": control_peak >= DETECTION_MM,
        "response_relative_to_input_s": round(output_response - input_response, 9)
        if output_response is not None and input_response is not None
        else None,
    }


def require_pair_tolerances(step_tolerance, support_match, settings):
    if not (
        np.isfinite(step_tolerance)
        and np.isfinite(support_match)
        and 0 < step_tolerance < DETECTION_MM
        and 0 < support_match < settings.min_tilt_deg
    ):
        raise ValueError(
            "Use positive matching tolerances below the required strap and support moves"
        )


def score_xdf(
    xdf,
    setup,
    travel_id,
    angle_id,
    marker_id,
    tolerance,
    settings,
    step_tolerance,
    support_match,
):
    require_pair_tolerances(step_tolerance, support_match, settings)

    def evaluate(blocks, setup_end, sources, settings):
        pairs = paired_windows(blocks, setup_end, settings.settle_s)
        return {
            "reversal_pairs": [
                measure_pair(
                    name, pair, sources, settings, step_tolerance, support_match
                )
                for name, pair in pairs.items()
            ]
        }

    return {
        "step_tolerance_mm": step_tolerance,
        "support_match_deg": support_match,
        **score_fixture_recording(
            xdf, setup, travel_id, angle_id, marker_id, tolerance, settings, evaluate
        ),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    fixture_arguments(cli)
    cli.add_argument("--step-tolerance-mm", type=float, required=True)
    cli.add_argument("--support-match-deg", type=float, required=True)
    args = cli.parse_args()
    print(
        json.dumps(
            score_xdf(
                args.xdf,
                args.setup,
                args.travel_source_id,
                args.angle_source_id,
                args.marker_source_id,
                args.clock_tolerance_s,
                fixture_settings(args),
                args.step_tolerance_mm,
                args.support_match_deg,
            ),
            indent=2,
            allow_nan=False,
        )
    )
