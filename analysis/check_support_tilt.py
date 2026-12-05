# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///
"""Measure projected support tilt reaching Polar feedback during fixed-strap dwells."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from check_polar_combiner import observations
from check_polar_linkage import (
    HOLD_S,
    fixture_emissions,
    fixture_packet_comparison,
    load_fixture_streams,
)
from export_wearer_control import recorded_stream
from stream_combiner_gauges import (
    ANGLE_LABELS,
    ANGLE_TYPE,
    PIVOT_LOAD_LABELS,
    PIVOT_LOAD_TYPE,
    SLIDE_LABELS,
    SLIDE_TYPE,
    TRAVEL_LABELS,
    TRAVEL_TYPE,
)
from wearer_control_markers import STREAM_TYPE, recorded_blocks


@dataclass(frozen=True)
class BenchSettings:
    radius_mm: float
    ratio: float
    settle_s: float
    max_gap_s: float
    quiet_angle_deg: float
    quiet_input_mm: float
    min_tilt_deg: float

    def __post_init__(self):
        positive = (
            self.radius_mm,
            self.ratio,
            self.max_gap_s,
            self.quiet_angle_deg,
            self.quiet_input_mm,
            self.min_tilt_deg,
        )
        if (
            not np.isfinite((*positive, self.settle_s)).all()
            or min(positive) <= 0
            or not 0 <= self.settle_s <= HOLD_S - 1
            or self.min_tilt_deg <= self.quiet_angle_deg
        ):
            raise ValueError(
                "Set positive fixture tolerances and a tilt excursion above the quiet tolerance"
            )


def angular_output(level, calibration):
    delta = 2 * (level - 0.5)
    span = np.where(delta < 0, -calibration.low_angle, calibration.high_angle)
    return np.rad2deg(delta * span)


def tilt_windows(blocks, setup_end):
    windows = {}
    for block in blocks:
        name, trials = block["name"], block["opportunities"]
        if (
            block["condition"] != "tilt"
            or block["score_cycles"]
            or block["cues"]
            or name in windows
            or block["start_s"] < setup_end
            or [(row["kind"], row["label"]) for row in trials]
            != [("hold", state) for state in ("before", "tilted", "after")]
        ):
            raise ValueError(
                "Mark unique tilt blocks with ordered before, tilted and after holds following setup"
            )
        holds = [(row["start_mark_s"], row["end_mark_s"]) for row in trials]
        if any(end - start < HOLD_S - 1e-8 for start, end in holds):
            raise ValueError("Each marked tilt plateau needs a four-second dwell")
        windows[name] = holds
    return windows


def score_block(name, holds, sources, settings):
    def observe(channel, start, stop):
        clock, values = sources[channel]
        return observations(clock, values[:, None], start, stop, settings.max_gap_s)

    row = {"name": name, "holds_s": holds, "outcome": "anchor_unavailable"}
    full_start, full_end = holds[0][0], holds[-1][1]
    row["anchor_coverage"], anchor = observe("anchor", full_start, full_end)
    if anchor is None:
        return row
    row["anchor_range_mm"] = float(anchor["range"][0])
    if row["anchor_range_mm"] > settings.quiet_input_mm:
        return {**row, "outcome": "anchor_moved"}

    shifts = {}
    for channel in ("support", "drum", "polar"):
        series = [
            observe(channel, start + settings.settle_s, stop) for start, stop in holds
        ]
        row[f"{channel}_coverage"] = [coverage for coverage, _ in series]
        if any(result is None for _, result in series):
            return {**row, "outcome": f"{channel}_unavailable"}
        before, during, after = [result for _, result in series]
        baseline = float(before["late"][0])
        step = float(during["late"][0] - baseline)
        returned = float(after["late"][0] - baseline)
        drift = float(during["late"][0] - during["early"][0])
        width = float(during["range"][0])
        shifts[channel] = step
        row.update(
            {
                f"{channel}_baseline_deg": baseline,
                f"{channel}_step_deg": step,
                f"{channel}_return_deg": returned,
                f"{channel}_hold_drift_deg": drift,
                f"{channel}_hold_range_deg": width,
            }
        )
        if channel == "support" and (
            abs(step) < settings.min_tilt_deg
            or abs(returned) > settings.quiet_angle_deg
            or any(
                result["range"][0] > settings.quiet_angle_deg for _, result in series
            )
        ):
            return {**row, "outcome": "support_unconfirmed"}

    residual = shifts["polar"] - shifts["drum"]
    length_per_radian = settings.ratio * settings.radius_mm
    row["polar_full_coverage"], full = observe("polar", full_start, full_end)
    if full is not None:
        clock, trace = sources["polar"]
        inside = (clock >= full_start) & (clock < full_end) & np.isfinite(trace)
        peak = np.max(abs(trace[inside] - row["polar_baseline_deg"]))
        row["peak_apparent_strap_change_mm"] = float(
            length_per_radian * np.deg2rad(peak)
        )
    return {
        **row,
        "outcome": "measured",
        "residual_step_deg": residual,
        "total_transfer": shifts["polar"] / shifts["support"],
        "residual_transfer": residual / shifts["support"],
        "apparent_strap_step_mm": float(
            length_per_radian * np.deg2rad(shifts["polar"])
        ),
        "residual_strap_step_mm": float(length_per_radian * np.deg2rad(residual)),
    }


def score_fixture_recording(
    xdf,
    setup_path,
    travel_id,
    angle_id,
    marker_id,
    tolerance,
    settings,
    evaluate,
    *,
    load_id=None,
    slide_id=None,
):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Use a positive finite clock tolerance")
    setup = json.loads(setup_path.read_bytes())
    selectors = [
        {"type": TRAVEL_TYPE, "source_id": travel_id},
        {"type": ANGLE_TYPE, "source_id": angle_id},
        {"type": STREAM_TYPE, "source_id": marker_id},
    ]
    if load_id is not None:
        selectors.append({"type": PIVOT_LOAD_TYPE, "source_id": load_id})
    if slide_id is not None:
        selectors.append({"type": SLIDE_TYPE, "source_id": slide_id})
    streams = load_fixture_streams(xdf, setup, *selectors)
    emitted, level, setup_end, calibration, metadata = fixture_emissions(
        streams, setup_path, tolerance
    )
    if not -np.pi / 2 < calibration.low_angle < 0 < calibration.high_angle < np.pi / 2:
        raise ValueError("Invalid Polar anchor angles for the tilt fixture")
    time, travel, _, travel_error = recorded_stream(
        streams, TRAVEL_TYPE, TRAVEL_LABELS, tolerance, travel_id
    )
    tilt_time, tilt, _, tilt_error = recorded_stream(
        streams, ANGLE_TYPE, ANGLE_LABELS, tolerance, angle_id
    )
    blocks = recorded_blocks(streams, marker_id, tolerance)
    gauges = {
        "anchor": (time, travel[:, 0]),
        "support": (tilt_time, tilt[:, 0]),
        "drum": (time, np.rad2deg(travel[:, 2] / settings.radius_mm)),
    }
    if load_id is not None:
        load_time, load, _, residual = recorded_stream(
            streams, PIVOT_LOAD_TYPE, PIVOT_LOAD_LABELS, tolerance, load_id
        )
        gauges.update(carrier=(load_time, load[:, 0]), force=(load_time, load[:, 1]))
        metadata["load_clock_fit_max_residual_s"] = residual
    if slide_id is not None:
        slide_time, slide, _, residual = recorded_stream(
            streams, SLIDE_TYPE, SLIDE_LABELS, tolerance, slide_id
        )
        gauges["slide"] = (slide_time, slide[:, 0])
        metadata["slide_clock_fit_max_residual_s"] = residual

    def score(branch):
        sources = {**gauges, "polar": (emitted, angular_output(branch, calibration))}
        return evaluate(blocks, setup_end, sources, settings)

    return {
        **metadata,
        "settings": asdict(settings),
        "travel_clock_fit_max_residual_s": travel_error,
        "angle_clock_fit_max_residual_s": tilt_error,
        **score(level),
        **fixture_packet_comparison(
            streams, setup, emitted, level, tolerance, score, setup_path=setup_path
        ),
    }


def score_xdf(xdf, setup_path, travel_id, angle_id, marker_id, tolerance, settings):
    def evaluate(blocks, setup_end, sources, settings):
        windows = tilt_windows(blocks, setup_end)
        return {
            "tilt_blocks": [
                score_block(name, holds, sources, settings)
                for name, holds in windows.items()
            ]
        }

    return score_fixture_recording(
        xdf, setup_path, travel_id, angle_id, marker_id, tolerance, settings, evaluate
    )


def fixture_arguments(cli):
    cli.add_argument("xdf", type=Path)
    cli.add_argument("setup", type=Path)
    cli.add_argument("--travel-source-id", required=True)
    cli.add_argument("--angle-source-id", required=True)
    cli.add_argument("--marker-source-id", required=True)
    cli.add_argument("--clock-tolerance-s", type=float, required=True)
    cli.add_argument("--radius-mm", type=float, required=True)
    cli.add_argument("--ratio", type=float, required=True)
    cli.add_argument("--settle-s", type=float, default=0.5)
    cli.add_argument("--max-gap-s", type=float, default=0.25)
    cli.add_argument("--quiet-angle-deg", type=float, required=True)
    cli.add_argument("--quiet-input-mm", type=float, required=True)
    cli.add_argument("--min-tilt-deg", type=float, required=True)


def fixture_settings(args):
    return BenchSettings(
        args.radius_mm,
        args.ratio,
        args.settle_s,
        args.max_gap_s,
        args.quiet_angle_deg,
        args.quiet_input_mm,
        args.min_tilt_deg,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    fixture_arguments(cli)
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
            ),
            indent=2,
            allow_nan=False,
        )
    )
