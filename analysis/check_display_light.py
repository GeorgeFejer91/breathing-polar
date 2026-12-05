# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pyxdf==1.17.5"]
# ///
"""Measure local display timing against independent photodiode samples in XDF."""

import argparse
import json
from pathlib import Path

import numpy as np
from export_wearer_control import check_display, recorded_stream
from polar_control_display import DISPLAY_CHANNELS, DisplayScale, photodiode_is_bright
from polar_voluntary_tracker import OUTLET_LABELS
from pyxdf import load_xdf
from reconstruct_pilot_feedback import correct_clock

LIGHT_TYPE = "PolarDisplayLight"
LIGHT_LABEL = ("light",)


def light_edges(light_time, light, dark_max, light_min):
    """Bracket threshold crossings with consecutive photodiode samples."""
    state = False
    for i, reading in enumerate(light[1:], 1):
        bright = reading > dark_max if state else reading >= light_min
        if bright != state:
            yield float(light_time[i - 1]), float(light_time[i]), bright
            state = bright


def compare_light(
    swap_time,
    displayed,
    emitted,
    light_time,
    light,
    *,
    dark_max,
    light_min,
    earliest_s,
    latest_s,
    max_sample_gap_s,
):
    """Associate each swap with a unique, direction-matched light edge."""
    limits = (dark_max, light_min, earliest_s, latest_s, max_sample_gap_s)
    if (
        not np.isfinite(limits).all()
        or dark_max >= light_min
        or earliest_s >= latest_s
        or max_sample_gap_s <= 0
    ):
        raise ValueError("Invalid photodiode thresholds or matching limits")
    if not np.isfinite(light).all():
        raise ValueError("The light stream contains missing readings")
    if (
        len(swap_time) < 2
        or len(light_time) < 2
        or not (light_time[0] <= swap_time[0] and light_time[-1] >= swap_time[-1])
    ):
        raise ValueError("Record the light signal before and after the timing display")
    states = np.array([photodiode_is_bright(v) for v in displayed])
    first = np.searchsorted(light_time, swap_time[0], side="right") - 1
    last = np.searchsorted(light_time, swap_time[-1])
    if states[0] or light[first] > dark_max:
        raise ValueError(
            "Start the timing run with the recorded patch and photodiode dark"
        )
    if states[-1] or light[last] > dark_max:
        raise ValueError(
            "End the timing run with the recorded patch and photodiode dark"
        )
    edges = list(
        light_edges(
            light_time[first : last + 1], light[first : last + 1], dark_max, light_min
        )
    )
    swaps = np.flatnonzero(states[1:] != states[:-1]) + 1
    if np.any(np.diff(swap_time[swaps]) <= latest_s - earliest_s):
        raise ValueError(
            "Software transitions are too close for the chosen match window"
        )
    candidates = {
        i: [
            j
            for j, (left, right, bright) in enumerate(edges)
            if bright == states[i]
            and left <= swap_time[i] + latest_s
            and right >= swap_time[i] + earliest_s
        ]
        for i in swaps
    }
    used = set()
    matched, missing = [], []
    for i in swaps:
        candidates_for_swap = candidates[i]
        swap = {"swap_s": float(swap_time[i]), "bright": bool(states[i])}
        if not candidates_for_swap:
            reason = "missing_light_edge"
        elif len(candidates_for_swap) > 1:
            reason = "multiple_light_edges"
        else:
            j = candidates_for_swap[0]
            left, right, _ = edges[j]
            if sum(j in possible for possible in candidates.values()) > 1:
                reason = "light_edge_matches_multiple_swaps"
            elif right - left > max_sample_gap_s:
                reason = "light_sampling_gap"
            elif left < swap_time[i] + earliest_s or right > swap_time[i] + latest_s:
                reason = "light_bracket_crosses_match_limit"
            else:
                used.add(j)
                matched.append(
                    {
                        **swap,
                        "light_edge_s": [left, right],
                        "swap_to_light_s": [left - swap_time[i], right - swap_time[i]],
                        "emission_to_light_s": (
                            [left - emitted[i], right - emitted[i]]
                            if np.isfinite(displayed[i])
                            else None
                        ),
                    }
                )
                continue
        missing.append({**swap, "reason": reason})
    extra = [
        {"light_edge_s": [left, right], "bright": bright}
        for j, (left, right, bright) in enumerate(edges)
        if j not in used
    ]
    max_gap = float(np.max(np.diff(light_time[first : last + 1])))
    return {
        "software_edge_count": len(swaps),
        "light_edge_count": len(edges),
        "max_light_sample_gap_s": max_gap,
        "matched": matched,
        "unmatched_swaps": missing,
        "unmatched_light_edges": extra,
        "all_edges_accounted_for": (
            len(matched) >= 2
            and not missing
            and not extra
            and max_gap <= max_sample_gap_s
        ),
    }


def check_recording(xdf, sidecar, tolerance, **limits):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Clock tolerance must be positive and finite")
    metadata = json.loads(sidecar.read_bytes())
    if metadata.get("photodiode_patch") is not True:
        raise ValueError("The display sidecar must record an enabled timing patch")
    display_id = sidecar.name.removesuffix(".display.json")
    polar_id = metadata["polar_source_id"]
    streams, _ = load_xdf(
        str(xdf),
        synchronize_clocks=False,
        dejitter_timestamps=False,
        select_streams=[
            {"type": "PolarControl", "source_id": polar_id},
            {"type": "PolarDisplay", "source_id": display_id},
            {"type": LIGHT_TYPE},
        ],
    )
    polar_time, polar, _, polar_error = recorded_stream(
        streams, "PolarControl", OUTLET_LABELS, tolerance, polar_id
    )
    swap_time, display, swap_clock, swap_error = recorded_stream(
        streams, "PolarDisplay", DISPLAY_CHANNELS, tolerance, display_id
    )
    light_time, light, _, light_error = recorded_stream(
        streams, LIGHT_TYPE, LIGHT_LABEL, tolerance
    )
    scale = DisplayScale(
        *metadata.get("linear_range", metadata["display_range"]),
        metadata["max_polar_age_s"],
        metadata.get("display_mapping", "clip"),
    )
    if list(scale.viewport) != metadata["display_range"]:
        raise ValueError("The display viewport disagrees with the declared mapping")
    check_display(
        polar_time, polar[:, 0], swap_time, display, swap_clock, scale, tolerance
    )
    levels, _, linked = display.T
    visible = np.isfinite(levels)
    emitted = np.full_like(levels, np.nan)
    emitted[visible] = polar_time[
        np.searchsorted(
            polar_time, correct_clock(linked[visible], swap_clock) - tolerance
        )
    ]
    return {
        "clock_fit_residual_s": {
            "polar": polar_error,
            "display": swap_error,
            "light": light_error,
        },
        "limits": limits,
        **compare_light(swap_time, levels, emitted, light_time, light[:, 0], **limits),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xdf", type=Path)
    parser.add_argument("display_sidecar", type=Path)
    parser.add_argument("--clock-tolerance-s", type=float, required=True)
    for name in ("dark-max", "light-min", "earliest-s", "latest-s", "max-sample-gap-s"):
        parser.add_argument("--" + name, type=float, required=True)
    args = vars(parser.parse_args())
    xdf, display, tolerance = (
        args.pop(name) for name in ("xdf", "display_sidecar", "clock_tolerance_s")
    )
    report = check_recording(xdf, display, tolerance, **args)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["all_edges_accounted_for"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
