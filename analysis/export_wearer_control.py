# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pyxdf==1.17.5"]
# ///
"""Export synchronized Vernier, emitted Polar and displayed levels from LabRecorder."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from check_rest_gain_recording import verify_rest_gain
from convert_xdf_to_csv import channel_labels
from packet_feedback_audit import (
    audit_recorded_packet_feedback,
    verify_paired_feedback,
)
from polar_acc_capture import RAW_ACC_LABELS, RAW_ACC_TYPE, decode_capture
from polar_box_cues import CHANNEL as MARKER_CHANNEL
from polar_box_cues import STREAM_TYPE as MARKER_STREAM_TYPE
from polar_control_display import DISPLAY_CHANNELS, RULER_SPANS, DisplayScale
from polar_height_check import (
    HEIGHT_TRACE_LABELS,
    HEIGHT_TRACE_TYPE,
    audit_height_check,
)
from polar_packet_readout import LOWER_SITE_LEVELS, LOWER_SITE_MODE
from polar_paired_readout import (
    PAIRED_ROLES,
    paired_packet_logs,
)
from polar_pose_step import POSE_MIDPOINT_MODE, POSE_STEP_MODES, POSE_STEP_SIDE
from polar_posture_correction import (
    POSTURE_MODE,
    POSTURE_MODEL,
    REPLAY_CHEST_WEIGHTS,
    SMOOTH_S,
    check_posture_levels,
)
from polar_rest_adjustment import REST_GAIN_EPOCH, REST_GAIN_MODES
from polar_stage_centers import HOLD_RADIUS
from polar_upright_calibration import (
    ENDPOINT_FITS,
    EQUAL_CAPTURE_WEIGHTING,
    SAMPLE_WEIGHTING,
)
from polar_voluntary_tracker import (
    COMPARISON_MODES,
    COMPARISON_TYPE,
    ORDER_BALANCED_MODE,
    OSC_MODES,
    OUTLET_LABELS,
    PACKET_MODES,
    POSTURE_SETUP_MODES,
    TWO_LEAN_MODES,
    TWO_LEAN_SIZES_LEVELS,
    UPRIGHT_COMPARISON_MODE,
)
from pyxdf import load_xdf
from reconstruct_pilot_feedback import correct_clock
from wearer_control_identity import recording_fingerprint, sha256_file

ANCHORS = ("low", "middle", "high")


def recorded_stream(
    streams, kind, labels, tolerance, source_id=None, *, dtype=float, allow_ties=False
):
    matches = [
        stream
        for stream in streams
        if stream["info"]["type"] == [kind]
        and (source_id is None or stream["info"]["source_id"] == [source_id])
    ]
    if source_id is None and len(matches) > 1:
        matches = [
            stream
            for stream in matches
            if tuple(channel_labels(stream["info"])) == labels
        ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {kind} stream for {source_id or 'the reference'}"
        )
    stream = matches[0]
    if tuple(channel_labels(stream["info"])) != labels:
        raise ValueError(f"Unexpected {kind} channel labels")
    stamps = stream["time_stamps"]
    invalid_step = np.less if allow_ties else np.less_equal
    values = np.asarray(stream["time_series"], dtype=dtype)
    sample_count = (stream.get("footer") or {}).get("info", {}).get("sample_count")
    if (
        not len(stamps)
        or not np.isfinite(stamps).all()
        or np.any(invalid_step(np.diff(stamps), 0))
        or values.shape != (len(stamps), len(labels))
        or (sample_count and len(stamps) != int(sample_count[0]))
    ):
        raise ValueError(f"Invalid timestamps or sample count in {kind}")
    clock_t = np.asarray(stream["clock_times"])
    shifts = np.asarray(stream["clock_values"])
    if (
        len(clock_t) < 2
        or not np.isfinite([clock_t, shifts]).all()
        or np.any(np.diff(clock_t) <= 0)
    ):
        raise ValueError(f"Missing or non-increasing XDF clock offsets in {kind}")
    points = list(zip(clock_t, shifts, strict=True))
    clock_error = float(
        np.max(np.abs(correct_clock(clock_t, points) - clock_t - shifts))
    )
    synchronized = correct_clock(stamps, points)
    if clock_error > tolerance or np.any(invalid_step(np.diff(synchronized), 0)):
        raise ValueError(f"Clock fit for {kind} exceeds tolerance or reverses time")
    return synchronized, values, points, clock_error


def recorded_raw_acc(streams, setup, tolerance):
    source_id = setup["raw_osc_source_id"]
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("Expected a raw OSC capture source ID from the Polar setup")
    receipts, rows, _, residual = recorded_stream(
        streams,
        RAW_ACC_TYPE,
        RAW_ACC_LABELS,
        tolerance,
        source_id,
        dtype=str,
        allow_ties=True,
    )
    raw = next(
        stream
        for stream in streams
        if stream["info"]["type"] == [RAW_ACC_TYPE]
        and stream["info"]["source_id"] == [source_id]
    )
    decoded = decode_capture(raw["time_stamps"], rows, setup["axis_stream"])
    report = {
        "source_id": source_id,
        "first_receive_sequence": decoded[0][0],
        "last_receive_sequence": decoded[-1][0],
        "first_receipt_recorder_s": float(receipts[0]),
        "last_receipt_recorder_s": float(receipts[-1]),
        "packet_count": len(decoded),
        "sample_count": sum(len(packet.xyz_mg) for _, packet in decoded),
        "max_clock_fit_residual_s": residual,
    }
    if "uid" in raw["info"]:
        report["stream_uid"] = raw["info"]["uid"][0]
    return receipts, decoded, report


def check_osc_receipts(polar, clock, emitted, captured, tolerance):
    """Require a recorded receipt preceding inference for each finite live level."""
    finite = np.isfinite(polar[:, 0])
    sample, receipt, inference = polar[finite, 1:].T
    synchronized_inference = correct_clock(inference, clock)
    if (
        not np.isfinite([sample, receipt, inference]).all()
        or np.any(sample != receipt)
        or np.any(receipt > inference)
        or np.any(synchronized_inference > emitted[finite] + tolerance)
    ):
        raise ValueError("Invalid OSC receipt and inference times in Polar feedback")
    used = correct_clock(receipt, clock)
    left = np.searchsorted(captured, used - tolerance)
    right = np.searchsorted(captured, used + tolerance, side="right")
    if np.any(left == right):
        raise ValueError("A Polar feedback receipt is missing from the raw OSC capture")
    return int(finite.sum())


def vernier_force_scale(anchors):
    low, middle, high = anchors
    if not np.isfinite(anchors).all() or not (low < middle < high or low > middle > high):
        raise ValueError("Vernier setup medians must increase or decrease strictly")
    return middle, middle - low, high - middle


def vernier_level(force, anchors):
    middle, lower, upper = vernier_force_scale(anchors)
    span = np.where((force - middle) * (lower + upper) < 0, lower, upper)
    return 0.5 + 0.5 * (force - middle) / span


def reference_level(time, force, setup_windows, polar_clock):
    windows = np.array([setup_windows[name] for name in ANCHORS], dtype=float)
    if (
        windows.shape != (3, 2)
        or not np.isfinite(windows).all()
        or np.any(np.diff(windows.ravel()) <= 0)
    ):
        raise ValueError("Expected three ordered, disjoint setup windows")
    if polar_clock is not None:
        windows = correct_clock(windows, polar_clock)
    readings = [
        force[(time >= start) & (time <= end) & np.isfinite(force)]
        for start, end in windows
    ]
    if any(len(window) < 3 for window in readings):
        raise ValueError("Each setup window needs at least three Vernier samples")
    anchors = [float(np.median(window)) for window in readings]
    return vernier_level(force, anchors), anchors, windows


def check_display(
    polar_time, polar, display_time, display, display_clock, scale, tolerance
):
    levels, clipped, linked = display.T
    finite = np.isfinite(levels)
    if (
        np.any(~np.isnan(display[~finite]))
        or np.any(~np.isfinite(linked[finite]))
        or np.any(~np.isin(clipped[finite], [0, 1]))
    ):
        raise ValueError("Invalid display dropout, clipping or source timestamp")
    linked_time = (
        linked[finite]
        if display_clock is None
        else correct_clock(linked[finite], display_clock)
    )
    low = np.searchsorted(polar_time, linked_time - tolerance)
    high = np.searchsorted(polar_time, linked_time + tolerance, side="right")
    if np.any(high - low != 1):
        raise ValueError("Display frame did not link to one recorded Polar emission")
    age = display_time[finite] - polar_time[low]
    # Compare to the screen displacement in guide units, retaining any compression.
    expected = np.array([scale.shown_level(value) for value in polar])[low]
    hard_clipped = (expected != polar[low]) & (scale.mapping == "clip")
    if (
        np.any(age < -tolerance)
        or np.any(levels[finite] != expected)
        or np.any(clipped[finite] != hard_clipped)
    ):
        raise ValueError("A displayed frame disagrees with the linked Polar emission")
    return age


def verify_live_height_check(streams, setting, polar_id, base, emitted, time, tolerance):
    marker_id, trace_id = setting["marker_source_id"], setting["trace_source_id"]
    trace_time, trace, _, _ = recorded_stream(
        streams, HEIGHT_TRACE_TYPE, HEIGHT_TRACE_LABELS, tolerance, trace_id
    )
    _, payloads, _, _ = recorded_stream(
        streams, MARKER_STREAM_TYPE, (MARKER_CHANNEL,), tolerance, marker_id, dtype=str
    )

    def native_timestamps(kind, source_id):
        return next(
            s["time_stamps"] for s in streams
            if s["info"]["type"] == [kind] and s["info"]["source_id"] == [source_id]
        )

    native = native_timestamps("PolarControl", polar_id)
    if (
        trace.shape != (len(native), len(HEIGHT_TRACE_LABELS))
        or not np.array_equal(native, native_timestamps(HEIGHT_TRACE_TYPE, trace_id))
        or np.max(abs(trace_time - time)) > tolerance
    ):
        raise ValueError("The live height check must share every Polar emission tick")
    marks = list(zip(native_timestamps(MARKER_STREAM_TYPE, marker_id), payloads[:, 0], strict=True))
    return audit_height_check(
        setting["method"], native, base, emitted, marks, trace, plan=setting.get("plan")
    )


def robust_lean_status(setup, table_available):
    fallback = setup.get("robust_lean_fallback")
    if fallback is None:
        return None
    status = fallback["status"]
    if status == "selected" and (
        not table_available or fallback.get("validation", {}).get("repeat_constraints_passed") is not True
    ):
        raise ValueError("The robust lean fit must have a recorded table and pass the repeat check")
    return status


def check_comparison(polar_time, polar, peer_time, peer, setup, mode, tolerance):
    if len(peer_time) != len(polar_time) or np.any(
        np.abs(peer_time - polar_time) > tolerance
    ):
        raise ValueError("Polar comparison must share every original emission tick")
    labels = COMPARISON_MODES[mode]
    check_labels = (
        mode
        in (
            "projection_matched",
            "stage_centers",
            "pause_augmented",
            "normal_midpoint",
            "hold_stable",
            "rest_gain",
            "vibration",
            "packet_short",
            "packet_averages",
            "packet_hold",
            UPRIGHT_COMPARISON_MODE,
            ORDER_BALANCED_MODE,
        )
        or "comparison_channels" in setup
    )
    if check_labels and setup.get("comparison_channels") != list(labels):
        raise ValueError(
            "The sidecar comparison channels disagree with the recorded mode"
        )
    chosen = setup["feedback_mapping"]
    # Packet comparison modes publish all branches or mark the same tick missing in all.
    corrected = mode in OSC_MODES or setup["corrected_calibration"] is not None
    baseline_available = True
    posture_availability = {}
    if mode == ORDER_BALANCED_MODE:
        baseline = setup.get("baseline_calibration")
        selection = setup.get("endpoint_selection")
        weighting = setup.get("repeated_mark_weighting", SAMPLE_WEIGHTING)
        if (
            "baseline_calibration" not in setup
            or baseline is not None
            and not isinstance(baseline, dict)
            or corrected
            and (
                selection not in ENDPOINT_FITS
                or not isinstance(setup["corrected_calibration"], dict)
            )
            or not corrected
            and selection != "unqualified"
        ):
            raise ValueError(
                "Upright range qualification disagrees with its recorded calibration"
            )
        if weighting not in (EQUAL_CAPTURE_WEIGHTING, SAMPLE_WEIGHTING):
            raise ValueError(
                "Unknown repeated-mark weighting in the upright calibration"
            )
        baseline_available = baseline is not None
        posture_availability.update(
            endpoint_selection=selection,
            middle_checked_available=baseline_available,
            repeated_mark_weighting=weighting,
        )
    expected = np.isfinite(polar)
    if (
        chosen not in labels
        or chosen == POSE_STEP_SIDE
        or np.isinf(peer).any()
        or (
            mode not in REST_GAIN_MODES
            and (
                not np.array_equal(
                    np.isfinite(peer[:, 0]), expected & baseline_available
                )
                or not np.array_equal(np.isfinite(peer[:, 1]), expected & corrected)
            )
        )
        or (not baseline_available and chosen == labels[0])
        or (not corrected and (mode == "magnitude" or chosen == labels[1]))
        or (
            mode in PACKET_MODES
            and np.any(np.isfinite(peer[:, 2:]) != expected[:, None])
        )
        or not np.array_equal(peer[:, labels.index(chosen)], polar, equal_nan=True)
    ):
        raise ValueError(
            "Polar comparison disagrees with the active mapping or its dropout mask"
        )
    if mode in POSTURE_SETUP_MODES:
        fitted = ("depth", "table") if mode in TWO_LEAN_MODES else ("depth",)
        for index, name in enumerate(fitted, start=2):
            available = setup.get(f"{name}_calibration") is not None
            if (chosen == labels[index] and not available) or not np.array_equal(
                np.isfinite(peer[:, index]), expected & available
            ):
                raise ValueError(f"Posture comparison disagrees with its {name} calibration")
            posture_availability[f"{name}_correction_available"] = available
        if mode in TWO_LEAN_MODES:
            status = robust_lean_status(setup, posture_availability["table_correction_available"])
            if status is not None:
                posture_availability["robust_lean_fallback_status"] = status
    if mode == UPRIGHT_COMPARISON_MODE:
        first = setup.get("first_upright")
        if not isinstance(first, dict):
            raise ValueError("Missing first upright calibration in the comparison setup")
        first_available = isinstance(first.get("calibration"), dict)
        first_mapping = first.get("mapping")
        repeated_mapping = setup.get("repeated_upright_mapping")
        valid_mapping = first_mapping in TWO_LEAN_SIZES_LEVELS if first_available else first_mapping is None
        if (
            not valid_mapping
            or (chosen == labels[-2] and not first_available)
            or not np.array_equal(np.isfinite(peer[:, -2]), expected & first_available)
        ):
            raise ValueError("First upright feedback disagrees with its recorded calibration")
        if (
            repeated_mapping not in TWO_LEAN_SIZES_LEVELS
            or not np.array_equal(np.isfinite(peer[:, -1]), expected)
            or not np.array_equal(peer[:, labels.index(repeated_mapping)], peer[:, -1], equal_nan=True)
        ):
            raise ValueError("Repeated upright feedback disagrees with its recorded mapping")
        posture_availability.update(
            first_upright_available=first_available,
            first_upright_mapping=first_mapping,
            repeated_upright_mapping=repeated_mapping,
        )
        status = robust_lean_status(first, first_available and first_mapping == TWO_LEAN_SIZES_LEVELS[3])
        if status is not None:
            posture_availability["first_upright_robust_lean_fallback_status"] = status
    if mode in ("vibration", POSTURE_MODE, *POSE_STEP_MODES) and np.any(
        np.isfinite(peer[:, 2]) & ~np.isfinite(peer[:, 1])
    ):
        raise ValueError(
            "Vibration feedback requires a current, armed rest-gain estimate"
        )
    if mode in POSE_STEP_MODES and not np.array_equal(
        np.isfinite(peer[:, 3]), np.isfinite(peer[:, 2])
    ):
        raise ValueError("Sideways-step feedback must share vibration readout coverage")
    if mode == POSE_MIDPOINT_MODE:
        midpoint = setup.get("pose_midpoint", {})
        edges = np.asarray(midpoint.get("p10_p90") if isinstance(midpoint, dict) else None, dtype=float)
        shift = midpoint.get("shift") if isinstance(midpoint, dict) else None
        if (
            edges.shape != (2,)
            or not np.isfinite(edges).all()
            or edges[0] >= edges[1]
            or shift != 0.5 - edges.mean()
            or not np.array_equal(peer[:, 3] + shift, peer[:, 5], equal_nan=True)
        ):
            raise ValueError("Midpoint-shifted feedback disagrees with its fixed Polar offset")
    if mode == POSTURE_MODE:
        calibration = setup.get("posture_correction")
        if (
            not isinstance(calibration, dict)
            or calibration.get("model") != POSTURE_MODEL
            or calibration.get("weights") != list(REPLAY_CHEST_WEIGHTS)
            or calibration.get("smoothing_s") != SMOOTH_S
        ):
            raise ValueError(
                "The recorded posture calibration does not identify the frozen model"
            )
        check_posture_levels(*peer[:, 2:5].T)
    if mode == "normal_midpoint":
        shift = setup.get("parameters", {}).get("normal_output_shift")
        if (
            not isinstance(shift, (int, float))
            or not np.isfinite(shift)
            or not np.array_equal(peer[expected, 0] + shift, peer[expected, 1])
        ):
            raise ValueError(
                "Normal midpoint comparison disagrees with its fixed setup offset"
            )
    if mode == "hold_stable":
        shift = setup.get("parameters", {}).get("normal_output_shift")
        if (
            setup.get("static_level_radius_setup_spans") != HOLD_RADIUS
            or not isinstance(shift, (int, float))
            or not np.isfinite(shift)
        ):
            raise ValueError(
                "Hold-stable comparison needs its fixed radius and normal midpoint offset"
            )
    return {
        "feedback_mapping": chosen,
        f"{mode}_corrected_available": corrected,
        "max_clock_mismatch_s": float(np.max(np.abs(peer_time - polar_time))),
        **posture_availability,
    }


def paired_raw_selectors(setup):
    inputs = setup.get("paired_inputs")
    if (
        not isinstance(inputs, dict)
        or set(inputs) != set(PAIRED_ROLES)
        or setup.get("raw_osc_source_id")
        or setup.get("comparison_source_id")
    ):
        raise ValueError("Paired replay needs both raw inputs from its paired setup")
    ids = [inputs[role]["raw_osc_source_id"] for role in PAIRED_ROLES]
    if (
        any(not isinstance(value, str) or not value for value in ids)
        or len(set(ids)) != 2
    ):
        raise ValueError("Paired replay needs distinct raw source IDs")
    return [{"type": RAW_ACC_TYPE, "source_id": source} for source in ids]


def paired_capture_audit(
    streams,
    setup,
    setup_path,
    polar,
    polar_time,
    polar_clock,
    tolerance,
    *,
    compare_offsets=False,
):
    inference = polar[:, 3]
    if not np.isfinite(inference).all() or np.any(
        correct_clock(inference, polar_clock) > polar_time + tolerance
    ):
        raise ValueError("A paired inference time is missing or follows its emission")
    decoded, captures = {}, {}
    for role in PAIRED_ROLES:
        config = setup["paired_inputs"][role]
        qualified = setup["paired_clock"]["raw_acc"][role]
        receipts, decoded[role], metadata = recorded_raw_acc(streams, config, tolerance)
        if (
            metadata["source_id"] != qualified["source_id"]
            or not qualified.get("stream_uid")
            or metadata.get("stream_uid") != qualified["stream_uid"]
            or config["sample_rate_hz"] != qualified["sample_rate_hz"]
        ):
            raise ValueError(f"Expected the clock-qualified {role} raw stream")
        host_receipts = np.array([packet.received_s for _, packet in decoded[role]])
        if (
            np.max(abs(correct_clock(host_receipts, polar_clock) - receipts))
            > tolerance
        ):
            raise ValueError(
                f"The {role} raw stream disagrees with the paired host clock"
            )
        captures[role] = metadata
    logs = paired_packet_logs(
        setup_path.parent, setup_path.name.removesuffix(".setup.json")
    )
    verification, alternatives = verify_paired_feedback(
        polar, decoded, logs, setup, compare_offsets=compare_offsets
    )
    return {**captures, "feedback_replay": verification}, alternatives


def export_xdf(
    xdf, setup_path, display_path, destination, tolerance, *, reference_marker_id=None
):
    if not (np.isfinite(tolerance) and tolerance > 0):
        raise ValueError("The qualified clock tolerance must be positive and finite")
    setup = json.loads(setup_path.read_bytes())
    if setup.get("status") == "setup_failed":
        raise ValueError("Cannot export a recording with a failed Polar setup")
    display_meta = json.loads(display_path.read_bytes())
    polar_id = setup_path.name.removesuffix(".setup.json")
    display_id = display_path.name.removesuffix(".display.json")
    if display_meta["polar_source_id"] != polar_id:
        raise ValueError(
            "The Polar setup and display sidecars identify different sources"
        )
    scale = DisplayScale.from_metadata(display_meta)
    if list(scale.viewport) != display_meta["display_range"]:
        raise ValueError(
            "Display viewport disagrees with its linear interval and mapping"
        )
    ruler = display_meta.get("raw_ruler_spans")
    if ruler != (RULER_SPANS if scale.mapping == "compressed" else None):
        raise ValueError("Raw ruler span disagrees with the declared display mapping")
    compare_id = setup.get("comparison_source_id")
    modes = [
        mode
        for mode in COMPARISON_MODES
        if "feedback_mapping" in setup.get(f"{mode}_check", {})
    ]
    if modes and not compare_id:
        raise ValueError("The paired setup is missing its comparison stream ID")
    if compare_id is not None and len(modes) != 1:
        raise ValueError("The comparison stream needs one matching paired setup")
    selectors = [
        {"type": "Respiration"},
        {"type": "PolarControl", "source_id": polar_id},
        {"type": "PolarDisplay", "source_id": display_id},
    ]
    if compare_id is not None:
        selectors.append({"type": COMPARISON_TYPE, "source_id": compare_id})
    height_check = setup.get("live_height_check")
    if height_check is not None:
        if modes != [LOWER_SITE_MODE]:
            raise ValueError("Live height checks need the lower-site comparison")
        selectors.extend((
            {"type": HEIGHT_TRACE_TYPE, "source_id": height_check["trace_source_id"]},
            {"type": MARKER_STREAM_TYPE, "source_id": height_check["marker_source_id"]},
        ))
    raw_id = setup.get("raw_osc_source_id")
    if raw_id is not None:
        selectors.append({"type": RAW_ACC_TYPE, "source_id": raw_id})
    paired = setup.get("feedback_mapping") == "paired_rotor"
    if paired:
        selectors.extend(paired_raw_selectors(setup))
    if reference_marker_id:
        from polar_box_cues import STREAM_TYPE

        selectors.append({"type": STREAM_TYPE, "source_id": reference_marker_id})
    with recording_fingerprint(xdf) as recording_hash:
        streams, _ = load_xdf(
            str(xdf),
            synchronize_clocks=False,
            dejitter_timestamps=False,
            select_streams=selectors,
        )
    vernier_time, force, _, vernier_error = recorded_stream(
        streams, "Respiration", ("Force",), tolerance
    )
    polar_time, polar, polar_clock, polar_error = recorded_stream(
        streams, "PolarControl", OUTLET_LABELS, tolerance, polar_id
    )
    display_time, shown, display_clock, display_error = recorded_stream(
        streams, "PolarDisplay", DISPLAY_CHANNELS, tolerance, display_id
    )
    if np.isinf(force).any() or np.isinf(polar[:, 0]).any():
        raise ValueError("Force and Polar levels must be finite or missing")
    raw_capture = None
    if raw_id is not None:
        receipts, decoded, raw_capture = recorded_raw_acc(streams, setup, tolerance)
        raw_capture["linked_feedback_ticks"] = check_osc_receipts(
            polar, polar_clock, polar_time, receipts, tolerance
        )
    paired_capture = None
    if paired:
        paired_capture, rotor_alternatives = paired_capture_audit(
            streams, setup, setup_path, polar, polar_time, polar_clock, tolerance
        )
    if reference_marker_id:
        from wearer_control_markers import reference_mark_windows

        setup_windows = reference_mark_windows(streams, reference_marker_id, tolerance)
        reference_clock = None  # The marker stream is already on the recorder clock.
    else:
        setup_windows = setup["windows_lsl_s"]
        reference_clock = polar_clock
    vernier, anchors, windows = reference_level(
        vernier_time, force[:, 0], setup_windows, reference_clock
    )
    swap_age = check_display(
        polar_time, polar[:, 0], display_time, shown, display_clock, scale, tolerance
    )
    records = [
        ("vernier", vernier_time, vernier),
        ("polar", polar_time, polar[:, 0]),
        ("display", display_time, shown[:, 0]),
    ]
    if paired:
        records.extend(
            (source, polar_time, levels)
            for source, levels in rotor_alternatives.items()
        )
    clock_residuals = {
        "vernier": vernier_error,
        "polar": polar_error,
        "display": display_error,
    }
    comparison = None
    if compare_id is not None:
        mode = modes[0]
        labels = COMPARISON_MODES[mode]
        peer_time, peer, _, peer_error = recorded_stream(
            streams, COMPARISON_TYPE, labels, tolerance, compare_id
        )
        packet_output = polar
        height_audit = None
        if height_check is not None:
            if setup[f"{mode}_check"]["feedback_mapping"] != LOWER_SITE_LEVELS[-1]:
                raise ValueError("Live height checks need the 120 ms lead base mapping")
            packet_output = polar.copy()
            packet_output[:, 0] = peer[:, -1]
            height_audit = verify_live_height_check(
                streams, height_check, polar_id, packet_output[:, 0],
                polar[:, 0], polar_time, tolerance,
            )
        comparison = check_comparison(
            polar_time,
            packet_output[:, 0],
            peer_time,
            peer,
            setup[f"{mode}_check"],
            mode,
            tolerance,
        )
        if height_audit is not None:
            comparison["live_height_check"] = height_audit
        packet_setup = setup[f"{mode}_check"]
        if mode in PACKET_MODES and packet_setup.get("packet_inference_logged"):
            packet_name = f"{polar_id}.packets.csv"
            if raw_capture is None or packet_setup.get("packet_log") != packet_name:
                raise ValueError(
                    "Exact packet replay needs the recorded OSC capture and its matching packet log"
                )
            if np.any(correct_clock(polar[:, 3], polar_clock) > polar_time + tolerance):
                raise ValueError("A recorded Polar inference time follows its emission")
            replay, alternatives = audit_recorded_packet_feedback(
                packet_output,
                peer,
                decoded,
                setup_path.with_name(packet_name),
                setup,
                labels.index(packet_setup["feedback_mapping"]),
                mode=mode,
                averages={},
            )
            raw_capture["feedback_replay"] = replay
            records.extend(
                (source, polar_time, levels) for source, levels in alternatives.items()
            )
        if mode in REST_GAIN_MODES:
            rest_report, (epochs_time, epochs) = verify_rest_gain(
                setup[f"{mode}_check"],
                setup_path,
                polar,
                peer[:, :2],
                polar_clock,
                polar_time,
                tolerance,
                pose=peer[:, 2:5] if mode in POSE_STEP_MODES else None,
            )
            comparison.update(rest_report)
            # Zero marks a disarmed interval; each later successful recenter
            # assigns a new positive revision, even if its median is unchanged.
            records.append((REST_GAIN_EPOCH, epochs_time, epochs))
        clock_residuals[f"{mode}_comparison"] = peer_error
        # Both outlet samples were emitted on the same host clock at one tick.
        records.extend(
            (source, polar_time, levels)
            for source, levels in zip(labels, peer.T, strict=True)
            if source != POSE_STEP_SIDE
        )
    with destination.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("time_s", "source", "level", "clipped"))
        for source, timestamps, levels in records:
            for index, (stamp, level) in enumerate(
                zip(timestamps, levels, strict=True)
            ):
                valid = np.isfinite(level)
                clipped = int(shown[index, 1]) if valid and source == "display" else ""
                writer.writerow((stamp, source, level if valid else "", clipped))
    report = {
        "recording": {
            "xdf_sha256": recording_hash,
            "samples_sha256": sha256_file(destination),
            "polar_source_id": polar_id,
            "display_source_id": display_id,
        },
        "samples": {source: len(timestamps) for source, timestamps, _ in records},
        "linked_display_frames": len(swap_age),
        "max_polar_emission_to_swap_s": float(max(swap_age)) if len(swap_age) else None,
        "vernier_force_anchors": dict(zip(ANCHORS, anchors, strict=True)),
        "setup_windows_s": dict(zip(ANCHORS, windows.tolist(), strict=True)),
        "max_clock_fit_residual_s": clock_residuals,
        "clock_tolerance_s": tolerance,
        "display_mapping": scale.mapping,
        "max_polar_age_s": scale.max_age_s,
        "display_range": list(scale.viewport),
        "linear_range": [scale.lower, scale.upper],
        "raw_ruler_spans": ruler,
    }
    if scale.outer_margin_spans is not None:
        report["outer_margin_spans"] = scale.outer_margin_spans
    if comparison is not None:
        report[f"{mode}_comparison"] = comparison
    if raw_capture is not None:
        report["raw_osc_capture"] = raw_capture
    if paired_capture is not None:
        report["paired_osc_capture"] = paired_capture
    if reference_marker_id:
        report["vernier_reference_marker_id"] = reference_marker_id
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("xdf", "setup", "display", "samples"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--clock-tolerance-s", required=True, type=float)
    parser.add_argument(
        "--reference-marker-id",
        help="source ID of the dedicated Vernier reference marks",
    )
    args = parser.parse_args()
    try:
        report = export_xdf(
            args.xdf,
            args.setup,
            args.display,
            args.samples,
            args.clock_tolerance_s,
            reference_marker_id=args.reference_marker_id,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
