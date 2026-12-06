# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "pyxdf==1.17.5"]
# ///
"""Qualify the independent torso angle stream on known steady fixture poses."""

import argparse
import json
from pathlib import Path

import numpy as np
from export_wearer_control import recorded_stream
from pyxdf import load_xdf
from score_wearer_control import FLOAT_TOLERANCE, SIGNED_HOLD_S
from wearer_control_identity import recording_fingerprint
from wearer_control_markers import POSTURE_LABELS, POSTURE_TYPE

MAX_HEIGHT_ERROR_SPANS = 0.10


def qualify(
    time, readings, dwells, *, setup_tilt_span_deg, fixture_angle_error_deg, max_gap_s
):
    """Reserve enough of the angular budget for the observed relative-angle error."""
    time, readings = np.asarray(time), np.asarray(readings)
    if not (
        np.isfinite([setup_tilt_span_deg, fixture_angle_error_deg, max_gap_s]).all()
        and setup_tilt_span_deg > 0
        and fixture_angle_error_deg >= 0
        and 0 < max_gap_s < SIGNED_HOLD_S
    ):
        raise ValueError(
            "Supply a positive setup span and gap limit, and a fixture error bound"
        )
    if not (
        time.ndim == 1
        and len(time) >= 2
        and readings.shape == (len(time), 2)
        and np.isfinite(time).all()
        and (np.diff(time) > 0).all()
    ):
        raise ValueError("Expected two angle readings on one increasing sample clock")
    expected = np.asarray(
        [
            [p["start_s"], p["end_s"], p["forward_deg"], p["lateral_deg"]]
            for p in dwells
        ],
        dtype=float,
    )
    if (
        len(expected) < 6
        or not np.isfinite(expected).all()
        or np.any(expected[:, 1] - expected[:, 0] < SIGNED_HOLD_S - FLOAT_TOLERANCE)
        or np.any(expected[1:, 0] < expected[:-1, 1])
        or np.any(expected[[0, -1], 2:] != 0)
    ):
        raise ValueError(
            "Use ordered four-second or longer dwells, starting and ending at zero"
        )

    budget = MAX_HEIGHT_ERROR_SPANS * setup_tilt_span_deg
    poses = expected[:, 2:]
    for axis in (0, 1):
        separate = poses[np.abs(poses[:, 1 - axis]) <= fixture_angle_error_deg, axis]
        if not (np.any(separate >= budget) and np.any(separate <= -budget)):
            raise ValueError(
                "Exercise both directions on both axes at least as far as the posture budget"
            )

    residuals, scored = [], []
    for start, end, forward, lateral in expected:
        i, j = np.searchsorted(time, (start, end))
        finite = np.isfinite(readings[i:j]).all(axis=1)
        samples = time[i:j][finite]
        gap = float(np.max(np.diff(np.r_[start, samples, end])))
        covered = (
            finite.sum() >= 2 and finite.all() and gap <= max_gap_s + FLOAT_TOLERANCE
        )
        row = {
            "start_s": float(start),
            "end_s": float(end),
            "fixture_pose_deg": [float(forward), float(lateral)],
            "finite_samples": int(finite.sum()),
            "max_gap_s": gap,
            "covered": bool(covered),
            "median_measured_deg": np.median(readings[i:j][finite], axis=0).tolist()
            if len(samples)
            else None,
        }
        scored.append(row)
        if covered:
            residuals.append(readings[i:j] - [forward, lateral])

    result = {
        "status": "coverage_incomplete",
        "setup_tilt_span_deg": setup_tilt_span_deg,
        "modeled_in_plane_posture_budget_deg": budget,
        "fixture_angle_error_per_pose_deg": fixture_angle_error_deg,
        "max_gap_s": max_gap_s,
        "observed_relative_error_envelope_deg": None,
        "relative_error_bound_deg": None,
        "max_measured_stable_posture_deg": None,
        "dwells": scored,
    }
    if len(residuals) == len(expected):
        # A constant origin difference cancels. The diagonal of the residual
        # range bounds the measured change in error between any two poses.
        envelope = float(np.linalg.norm(np.ptp(np.concatenate(residuals), axis=0)))
        bound = envelope + 2 * fixture_angle_error_deg
        result.update(
            status="qualified_for_tested_dwells"
            if bound < budget
            else "resolution_insufficient",
            observed_relative_error_envelope_deg=envelope,
            relative_error_bound_deg=bound,
            max_measured_stable_posture_deg=budget - bound if bound < budget else None,
        )
    return result


def qualify_xdf(path, source_id, dwells, *, clock_tolerance_s, **settings):
    if not source_id or not np.isfinite(clock_tolerance_s) or clock_tolerance_s <= 0:
        raise ValueError("Supply the posture source ID and a positive clock tolerance")
    with recording_fingerprint(path) as sha:
        streams, _ = load_xdf(
            str(path),
            synchronize_clocks=False,
            dejitter_timestamps=False,
            select_streams=[{"type": POSTURE_TYPE, "source_id": source_id}],
        )
        time, readings, _, error = recorded_stream(
            streams, POSTURE_TYPE, POSTURE_LABELS, clock_tolerance_s, source_id
        )
    return {
        "fixture_source_id": source_id,
        "fixture_xdf_sha256": sha,
        "clock_fit_max_residual_s": error,
        **qualify(time, readings, dwells, **settings),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xdf", type=Path)
    parser.add_argument("fixture_dwells", type=Path)
    parser.add_argument("--posture-source-id", required=True)
    for name in (
        "setup-tilt-span-deg",
        "fixture-angle-error-deg",
        "max-gap-s",
        "clock-tolerance-s",
    ):
        parser.add_argument("--" + name, type=float, required=True)
    args = parser.parse_args()
    try:
        result = qualify_xdf(
            args.xdf,
            args.posture_source_id,
            json.loads(args.fixture_dwells.read_bytes())["dwells"],
            clock_tolerance_s=args.clock_tolerance_s,
            setup_tilt_span_deg=args.setup_tilt_span_deg,
            fixture_angle_error_deg=args.fixture_angle_error_deg,
            max_gap_s=args.max_gap_s,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
