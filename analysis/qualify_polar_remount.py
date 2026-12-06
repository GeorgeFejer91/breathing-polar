# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5", "scikit-learn==1.8.0", "matplotlib==3.10.8", "pandas==3.0.1", "threadpoolctl==3.6.0"]
# ///
"""Qualify a same-site Polar remount using recorded poses and reviewed holds."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from benchmark_polar_remount import angular_distance, pose_frame, registration
from benchmark_quiet_levels import PRIMARY as QUIET_LIMIT
from export_wearer_control import recorded_raw_acc, recorded_stream, reference_level
from polar_acc_capture import RAW_ACC_TYPE
from polar_packet_readout import AVERAGE_S, MAX_AGE_S, PacketCadence
from polar_stage_centers import packet_static_level
from pyxdf import load_xdf
from reconstruct_pilot_feedback import correct_clock
from score_wearer_control import (
    FLOAT_TOLERANCE,
    REFERENCE_GAP_S,
    SIGNED_HOLD_S,
    reference_complete,
)
from wearer_control_identity import recording_fingerprint
from wearer_control_markers import (
    REMOUNT_HOLDS as HOLD_LABELS,
)
from wearer_control_markers import (
    REMOUNT_MOUNTS as MOUNTS,
)
from wearer_control_markers import (
    REMOUNT_POSES as POSES,
)
from wearer_control_markers import STREAM_TYPE, recorded_blocks

METHODS = ("unregistered", "one_pose", "two_poses", "primary_exact")
POSE_S = 4
MIN_CHECK_SEPARATION_DEG = 10
MAX_POSE_SPREAD_DEG = 3
MAX_CHECK_ERROR_DEG = 2
HZ = 10


def original_static_model(setup):
    """Recreate the settled normal-midpoint level and the first marked rest gain."""
    for mode in ("vibration_check", "rest_gain_check", "posture_correction_check"):
        if mode in setup:
            break
    else:
        raise ValueError("Use an original live rest-and-gain or vibration setup")
    if setup.get("status") != "tracking":
        raise ValueError("The original Polar setup must have completed")
    capture = setup[mode]
    parameters = capture["parameters"]
    model = SimpleNamespace(
        axis=np.array(parameters["nuisance_axis"], dtype=float),
        radius=float(parameters["radius_g"]),
        tangent=np.array(parameters["tangent"], dtype=float),
        center=np.array(parameters["center"], dtype=float),
        scale=float(parameters["scale"]),
        direction=np.array([1.0, parameters["sideways_weight"]], dtype=float),
        pause_gain=float(parameters["pause_gain"]),
        pause_center=float(parameters["pause_center"]),
        normal_shift=float(parameters["normal_output_shift"]),
    )
    gain = float(capture["adjustment"]["gain"])
    rest = float(capture["adjustment"]["first_rest"]["median"])
    gain_stop = float(capture["adjustment"]["gain_setup"][1])
    arrays = (model.axis, model.tangent, model.center, model.direction)
    if (
        tuple(v.shape for v in arrays) != ((3,), (3, 2), (2,), (2,))
        or not all(np.isfinite(v).all() for v in arrays)
        or not np.isfinite(
            [
                model.radius,
                model.scale,
                model.pause_gain,
                model.pause_center,
                model.normal_shift,
                gain,
                rest,
                gain_stop,
            ]
        ).all()
        or min(model.radius, model.scale, model.pause_gain, gain) <= 0
    ):
        raise ValueError("Invalid frozen Polar projection, midpoint or gain")
    return model, gain, rest, gain_stop


def marked_windows(blocks, setup_stop):
    mounts = [block for block in blocks if block["condition"] == "remount"]
    if tuple(block["name"] for block in mounts) != MOUNTS:
        raise ValueError("Expected remount blocks named before and after in that order")
    if (
        not setup_stop
        <= mounts[0]["start_s"]
        < mounts[0]["end_s"]
        <= mounts[1]["start_s"]
    ):
        raise ValueError("Start the remount check after the original Polar setup")
    windows = {}
    for block in mounts:
        rows = block["opportunities"]
        if [(r["kind"], r["label"]) for r in rows] != [
            ("hold", name) for name in (*POSES, *HOLD_LABELS)
        ]:
            raise ValueError(
                "Mark primary, forward, side, high and low in each remount block"
            )
        windows[block["name"]] = {
            r["label"]: (r["start_mark_s"], r["end_mark_s"]) for r in rows
        }
    return windows


def completed_packet_means(decoded, rate):
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Expected a positive Polar sample rate from setup")
    cadence = PacketCadence(rate)
    count = round(rate * AVERAGE_S)
    if count < 1:
        raise ValueError("Unsupported Polar packet sample rate")
    means = np.full((len(decoded), 3), np.nan)
    delay = np.zeros(len(decoded))
    for i, (_, packet) in enumerate(decoded):
        state = cadence.check(packet)
        if state == "confirmed" and len(packet.xyz_mg) >= count:
            means[i] = packet.xyz_mg[-count:].mean(axis=0, dtype=np.float64) / 1000
        delay[i] = cadence.excess_delay
    return means, delay


def observed(ticks, receipts, xyz, delay):
    index = np.searchsorted(receipts, ticks, side="right") - 1
    found = np.maximum(0, index)
    fresh = (index >= 0) & (ticks - receipts[found] + delay[found] <= MAX_AGE_S)
    return np.where(fresh[:, None], xyz[found], np.nan)


def pose_vectors(receipts, xyz, delay, marks):
    orientations = []
    spreads = []
    for name in POSES:
        start, stop = marks[name]
        if stop - start < POSE_S - FLOAT_TOLERANCE:
            raise ValueError(f"{name}: mark at least four seconds of a stable pose")
        ticks = stop - POSE_S + np.arange(POSE_S * HZ) / HZ
        values = observed(ticks, receipts, xyz, delay)
        norms = np.linalg.norm(values, axis=1)
        if not np.isfinite(norms).all() or np.any(norms < 0.1):
            raise ValueError(
                f"{name}: the completed Polar pose lacks continuous packets"
            )
        unit = values / norms[:, None]
        middle = np.median(unit, axis=0)
        length = np.linalg.norm(middle)
        if length < 0.1:
            raise ValueError(f"{name}: no stable Polar gravity direction")
        middle /= length
        angles = np.rad2deg(np.arccos(np.clip(unit @ middle, -1, 1)))
        orientations.append(middle)
        spreads.append(float(np.quantile(angles, 0.95)))
    return np.array(orientations), spreads


def qualify_poses(before, after):
    a, spread_a = before
    b, spread_b = after
    report = {
        "accepted": False,
        "max_pose_spread_deg": MAX_POSE_SPREAD_DEG,
        "max_check_error_deg": MAX_CHECK_ERROR_DEG,
        "pose_spread_p95_deg": dict(zip(MOUNTS, [spread_a, spread_b], strict=True)),
        "setup_separation_deg": [angular_distance(*x[:2]) for x in (a, b)],
    }
    if max(*spread_a, *spread_b) > MAX_POSE_SPREAD_DEG:
        return {**report, "status": "pose_moving"}, ()
    transforms = registration(a[:2], b[:2])
    if transforms is None:
        return {**report, "status": "setup_poses_aligned"}, ()
    check_angles = [
        float(
            np.rad2deg(np.arcsin(np.clip(abs(p[2] @ pose_frame(*p[:2])[:, 2]), 0, 1)))
        )
        for p in (a, b)
    ]
    report["check_pose_out_of_plane_deg"] = check_angles
    if min(check_angles) < MIN_CHECK_SEPARATION_DEG:
        return {**report, "status": "check_pose_in_setup_plane"}, ()
    residuals = [angular_distance(a[2], b[2])]
    residuals.extend(angular_distance(a[2], fit.apply(b[2])) for fit in transforms)
    accepted = residuals[-1] <= MAX_CHECK_ERROR_DEG
    report.update(
        accepted=accepted,
        status="qualified" if accepted else "check_pose_mismatch",
        held_out_pose_error_deg=dict(zip(METHODS, residuals, strict=True)),
        rotation_deg=float(np.rad2deg(transforms[-1].magnitude())),
    )
    if accepted:
        report["rotation_to_original"] = transforms[-1].as_matrix().tolist()
    return report, transforms


def reviewed_hold(review, mount, label, mark):
    matches = [
        event
        for block in review["blocks"]
        if block["condition"] == "remount" and block["name"] == mount
        for event in block["events"]
        if event["kind"] == "hold" and event["label"] == label
    ]
    if len(matches) != 1 or matches[0].get("airflow_verified") is not True:
        return None
    event = matches[0]
    coverage = event.get("airflow_coverage", {})
    start, stop = event["start_s"], event["end_s"]
    if not (
        coverage.get("samples", 0) >= 2
        and 0
        < coverage.get("max_gap_s", np.inf)
        <= coverage.get("allowed_gap_s", 0) + FLOAT_TOLERANCE
        and np.isfinite([start, stop]).all()
        and mark[0] - FLOAT_TOLERANCE <= start <= stop - SIGNED_HOLD_S + FLOAT_TOLERANCE
        and stop <= mark[1] + FLOAT_TOLERANCE
    ):
        return None
    return start


def score_hold(start, calibration, samples, reference, transforms):
    if start is None:
        return {"status": "no_verified_four_second_hold"}
    model, gain, rest = calibration
    stop = start + SIGNED_HOLD_S
    time, levels = reference
    check = (time >= start) & (time < stop)
    if not reference_complete(time[check], levels[check], start, stop):
        return {"status": "vernier_coverage_missing"}
    ticks = start + np.arange(int(SIGNED_HOLD_S * HZ)) / HZ
    left = np.searchsorted(time, start, side="right") - 1
    right = np.searchsorted(time, ticks[-1])
    if (
        left < 0
        or right >= len(time)
        or not np.isfinite(levels[left : right + 1]).all()
        or np.any(np.diff(time[left : right + 1]) > REFERENCE_GAP_S + FLOAT_TOLERANCE)
    ):
        return {"status": "vernier_coverage_missing"}
    target = np.interp(ticks, time, levels)
    xyz = observed(ticks, *samples)
    if not np.isfinite(xyz).all():
        return {"status": "polar_coverage_missing"}
    waves = {"unregistered": xyz}
    for name, fit in zip(METHODS[1:], transforms):
        waves[name] = fit.apply(xyz)
    outputs = {}
    first, last = slice(0, HZ), slice(-HZ, None)
    for name, coords in waves.items():
        signal = rest + gain * (packet_static_level(model, coords) - rest)
        error = float(np.mean(abs(signal[last] - target[last])))
        width = float(np.ptp(np.quantile(signal[last], (0.05, 0.95))))
        outputs[name] = {
            "first_second_mae": float(np.mean(abs(signal[first] - target[first]))),
            "fourth_second_mae": error,
            "fourth_second_width": width,
            "fourth_second_height_and_steadiness_pass": error <= QUIET_LIMIT
            and width <= QUIET_LIMIT,
            "fourth_second_level": float(np.median(signal[last])),
            "drift_spans": float(np.median(signal[last]) - np.median(signal[first])),
        }
    return {
        "status": "scored",
        "vernier_fourth_second_level": float(np.median(target[last])),
        "outputs": outputs,
    }


def depth_gain(holds):
    high, low = (holds[label] for label in HOLD_LABELS)
    if high["status"] != "scored" or low["status"] != "scored":
        return None
    reference = high["vernier_fourth_second_level"] - low["vernier_fourth_second_level"]
    if reference < 0.10:
        return None
    return {
        name: (
            value["fourth_second_level"] - low["outputs"][name]["fourth_second_level"]
        )
        / reference
        for name, value in high["outputs"].items()
    }


def qualify_recording(xdf, setup_path, marker_id, review_path, tolerance):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Clock tolerance must be positive and finite")
    setup = json.loads(setup_path.read_bytes())
    review = json.loads(review_path.read_bytes())
    *calibration, setup_stop = original_static_model(setup)
    raw_id = setup["raw_osc_source_id"]
    selectors = [
        {"type": RAW_ACC_TYPE, "source_id": raw_id},
        {"type": STREAM_TYPE, "source_id": marker_id},
        {"type": "Respiration"},
    ]
    with recording_fingerprint(xdf) as digest:
        if review.get("recording", {}).get("xdf_sha256") != digest:
            raise ValueError("The hold review must be finalized from this XDF")
        streams, _ = load_xdf(
            str(xdf),
            synchronize_clocks=False,
            dejitter_timestamps=False,
            select_streams=selectors,
        )
    receipts, decoded, raw = recorded_raw_acc(streams, setup, tolerance)
    raw_stream = next(
        s
        for s in streams
        if s["info"]["type"] == [RAW_ACC_TYPE] and s["info"]["source_id"] == [raw_id]
    )
    points = list(
        zip(raw_stream["clock_times"], raw_stream["clock_values"], strict=True)
    )
    end_of_setup = float(correct_clock(np.array([setup_stop]), points)[0])
    marks = marked_windows(recorded_blocks(streams, marker_id, tolerance), end_of_setup)
    xyz, delay = completed_packet_means(decoded, float(setup["sample_rate_hz"]))
    samples = (receipts, xyz, delay)
    poses, fits = qualify_poses(
        *(pose_vectors(*samples, marks[phase]) for phase in MOUNTS)
    )
    time, force, _, _ = recorded_stream(streams, "Respiration", ("Force",), tolerance)
    reference, _, _ = reference_level(time, force[:, 0], setup["windows_lsl_s"], points)
    results = {}
    for phase in MOUNTS:
        if phase == "after" and not poses["accepted"]:
            results[phase] = {"status": "geometry_rejected"}
            continue
        holds = {
            label: score_hold(
                reviewed_hold(review, phase, label, marks[phase][label]),
                calibration,
                samples,
                (time, reference),
                fits if phase == "after" else (),
            )
            for label in HOLD_LABELS
        }
        results[phase] = {"holds": holds, "settled_depth_gain": depth_gain(holds)}
    return {
        "xdf_sha256": digest,
        "raw_capture": raw,
        "geometry": poses,
        "held_levels": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("xdf", type=Path)
    cli.add_argument("original_setup", type=Path)
    cli.add_argument("marker_source_id")
    cli.add_argument("finalized_review", type=Path)
    cli.add_argument("--clock-tolerance-s", required=True, type=float)
    args = cli.parse_args()
    try:
        report = qualify_recording(
            args.xdf,
            args.original_setup,
            args.marker_source_id,
            args.finalized_review,
            args.clock_tolerance_s,
        )
    except (OSError, ValueError, KeyError) as error:
        cli.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
