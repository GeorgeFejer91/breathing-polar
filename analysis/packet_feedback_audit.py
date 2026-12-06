"""Reproduce three-level Polar feedback from the recorded packets used at each tick."""

import csv
import hashlib
import io
from collections import defaultdict
from dataclasses import asdict

import numpy as np
from polar_packet_readout import (
    LOWER_SITE_LEVELS,
    LOWER_SITE_MODE,
    LOWER_SITE_WINDOWS_MS,
    PACKET_TICK_COLUMNS,
    SHORT_AVERAGE_S,
    UNCORRECTED_SENSOR_SOURCE,
    PacketReadout,
    SensorCalibration,
    packet_readouts,
)
from polar_paired_readout import (
    PAIRED_ROLES,
    ROTOR_COMPARISON_SOURCES,
    PairedPacketReadout,
)
from polar_voluntary_tracker import ThreeLevelCalibration, step_readouts

LEVEL_TOLERANCE = 1e-10
UNCORRECTED_PAIRED_SOURCE = "paired_without_sensor_offsets"


def recorded_packet_setup(setup):
    calibration = ThreeLevelCalibration(**setup["calibration"])
    correction = setup.get("rotor_sensor_calibration")
    if correction is None:
        return calibration, None
    anchors = setup.get("rotor_anchors_mg")
    if (
        setup.get("calibration_geometry") != "rotor_axis"
        or anchors is None
        or len(anchors) != 3
    ):
        raise ValueError(
            "Sensor-corrected replay needs the three raw rotor setup captures"
        )
    correction = SensorCalibration.from_report(correction)
    rebuilt = ThreeLevelCalibration.fit(
        *anchors, rotor_axis=True, sensor_calibration=correction
    )
    if any(
        np.shape(saved) != np.shape(value)
        or not np.allclose(saved, value, atol=LEVEL_TOLERANCE, rtol=0)
        for saved, value in zip(
            asdict(calibration).values(), asdict(rebuilt).values(), strict=True
        )
    ):
        raise ValueError(
            "Polar replay disagrees with the frozen sensor-corrected rotor scale"
        )
    return calibration, correction


def read_batches(payload, decoded, inference, *, contiguous=False):
    identities = defaultdict(list)
    for sequence, packet in decoded:
        identity = packet.received_s, packet.sensor_ns, len(packet.xyz_mg)
        identities[identity].append((sequence, packet))

    ticks = set(inference)
    batches = defaultdict(list)
    journal = csv.reader(io.StringIO(payload.decode("utf-8"), newline=""))
    if tuple(next(journal, ())) != PACKET_TICK_COLUMNS:
        raise ValueError("Expected the Polar packet log with inference times")
    previous_sequence = 0
    previous_tick = -np.inf
    for row in journal:
        if len(row) != len(PACKET_TICK_COLUMNS):
            raise ValueError("Invalid row in the Polar packet log")
        receipt, device, count, tick = row
        receipt, tick = float(receipt), float(tick)
        if tick not in ticks:
            raise ValueError(
                "A consumed packet refers to a missing Polar inference tick"
            )
        if receipt > tick:
            raise ValueError("A consumed packet has a receipt after inference")
        matches = identities.get((receipt, int(device), int(count)), ())
        if len(matches) != 1:
            raise ValueError(
                "A consumed packet does not identify a unique raw OSC packet"
            )
        sequence, packet = matches[0]
        if sequence <= previous_sequence or tick < previous_tick:
            raise ValueError(
                "The consumed packets in the Polar log are out of order or duplicated"
            )
        if contiguous and previous_sequence and sequence != previous_sequence + 1:
            raise ValueError("The live Polar packet log skipped a recorded receipt")
        batches[tick].append(packet)
        previous_sequence, previous_tick = sequence, tick
    return batches


def verify_paired_feedback(polar, decoded, logs, setup, *, compare_offsets=False):
    """Verify emitted levels and compute comparisons on the same inference ticks."""
    inference = polar[:, 3]
    if not np.isfinite(inference).all() or np.any(np.diff(inference) <= 0):
        raise ValueError("Expected finite, increasing paired inference times")
    timing = setup["paired_clock"]
    if inference[0] < timing["confirmation_not_before_s"]:
        raise ValueError("Paired inference began before clock qualification finished")
    rate = [setup["paired_inputs"][role]["sample_rate_hz"] for role in PAIRED_ROLES]
    offset_fit = setup.get("sensor_offset_fit")
    anchors = None if offset_fit is None else offset_fit["rotor_anchors_mg"]
    if offset_fit is not None and anchors is None:
        raise ValueError("Offset replay needs the original three rotor setup captures")
    readout = PairedPacketReadout.from_measurements(
        setup["calibration"],
        setup["locked_poses"],
        timing,
        *rate,
        window_s=setup.get("paired_window_s", SHORT_AVERAGE_S),
        rotor_anchors_mg=anchors,
    )
    calibration = readout.calibration
    if offset_fit is not None:
        recorded_offsets = np.asarray(offset_fit["offsets_mg"], dtype=float)
        if recorded_offsets.shape != (2, 3) or not np.allclose(
            calibration.sensor_offsets_mg,
            recorded_offsets,
            atol=LEVEL_TOLERANCE,
            rtol=0,
        ):
            raise ValueError("Paired replay disagrees with the frozen sensor offsets")
        if any(
            np.shape(value) != np.shape(setup["calibration"][name])
            or not np.allclose(
                value, setup["calibration"][name], atol=LEVEL_TOLERANCE, rtol=0
            )
            for name, value in asdict(calibration.rotor).items()
        ):
            raise ValueError(
                "Paired replay disagrees with the frozen offset-corrected rotor scale"
            )
    if not np.allclose(
        calibration.support_to_rotor,
        setup["support_to_rotor"],
        atol=LEVEL_TOLERANCE,
        rtol=0,
    ):
        raise ValueError("Paired replay disagrees with the frozen support rotation")
    payloads = {role: logs[role].read_bytes() for role in PAIRED_ROLES}
    batches = {
        role: read_batches(payloads[role], decoded[role], inference, contiguous=True)
        for role in PAIRED_ROLES
    }
    for role, journal in batches.items():
        floor = timing["raw_acc"][role]["last_device_endpoint_ns"]
        if any(
            packet.sensor_ns < floor for batch in journal.values() for packet in batch
        ):
            raise ValueError(f"A {role} packet predates the clock-qualified capture")
    replay = np.full((len(inference), 3), np.nan)
    alternatives = np.full((len(inference), len(ROTOR_COMPARISON_SOURCES)), np.nan)
    uncorrected = offset_comparison = None
    if compare_offsets and offset_fit is not None:
        try:
            rotor = ThreeLevelCalibration.fit(*anchors, rotor_axis=True)
            uncorrected = PairedPacketReadout.from_measurements(
                asdict(rotor),
                setup["locked_poses"],
                timing,
                *rate,
                window_s=readout.window_s,
            )
        except ValueError as error:
            offset_comparison = {"status": "setup_rejected", "reason": str(error)}
    uncorrected_levels = (
        np.full(len(inference), np.nan) if uncorrected is not None else None
    )
    for i, tick in enumerate(inference):
        for role in PAIRED_ROLES:
            for packet in batches[role].get(tick, ()):
                readout.observe(packet, support=role == "support")
                if uncorrected is not None:
                    uncorrected.observe(packet, support=role == "support")
        reading, alternatives[i] = readout.with_rotor_comparisons(tick)
        if reading is not None:
            replay[i] = reading
        if uncorrected is not None:
            value = uncorrected.step(tick)
            if value is not None:
                uncorrected_levels[i] = value.level
    for label, recorded, actual, tolerance in (
        ("level", polar[:, 0], replay[:, 0], LEVEL_TOLERANCE),
        ("capture and receipt times", polar[:, 1:3], replay[:, 1:3], 0.0),
    ):
        equal = np.isclose(recorded, actual, atol=tolerance, rtol=0, equal_nan=True)
        if not equal.all():
            mismatch = int(np.argwhere(~equal)[0, 0]) + 1
            raise ValueError(
                f"Paired packet replay disagrees with recorded {label} at tick {mismatch}"
            )
    finite = np.isfinite(replay[:, 0])
    report = {
        "window_s": readout.window_s,
        "verified_ticks": len(inference),
        "verified_finite_ticks": int(finite.sum()),
        "max_abs_level_error": float(np.max(abs(replay[finite, 0] - polar[finite, 0])))
        if finite.any()
        else None,
        "consumed_packets": {
            role: sum(len(batch) for batch in batches[role].values())
            for role in PAIRED_ROLES
        },
        "packet_log_sha256": {
            role: hashlib.sha256(payloads[role]).hexdigest() for role in PAIRED_ROLES
        },
        "rotor_comparison_finite_ticks": {
            name: int(count)
            for name, count in zip(
                ROTOR_COMPARISON_SOURCES,
                np.isfinite(alternatives).sum(axis=0),
                strict=True,
            )
        },
    }
    if offset_fit is not None:
        report["sensor_offsets_mg"] = calibration.sensor_offsets_mg.tolist()
    levels = dict(zip(ROTOR_COMPARISON_SOURCES, alternatives.T, strict=True))
    if uncorrected_levels is not None:
        levels[UNCORRECTED_PAIRED_SOURCE] = uncorrected_levels
        offset_comparison = {
            "status": "replayed",
            "finite_ticks": int(np.isfinite(uncorrected_levels).sum()),
        }
    if offset_comparison is not None:
        report["without_sensor_offsets"] = offset_comparison
    return report, levels


def verify_packet_feedback(
    polar,
    comparison,
    decoded,
    log_path,
    calibration,
    sample_rate,
    selected,
    *,
    mode=None,
    sensor_calibration=None,
):
    report, _ = audit_packet_feedback(
        polar,
        comparison,
        decoded,
        log_path,
        calibration,
        sample_rate,
        selected,
        mode=mode,
        sensor_calibration=sensor_calibration,
    )
    return report


def audit_packet_feedback(
    polar,
    comparison,
    decoded,
    log_path,
    calibration,
    sample_rate,
    selected,
    *,
    mode=None,
    terminal_average_s=None,
    sensor_calibration=None,
):
    """Verify recorded outputs and optionally compute a direct terminal average."""
    averages = (
        {"terminal": terminal_average_s} if terminal_average_s is not None else {}
    )
    report, levels = audit_packet_averages(
        polar,
        comparison,
        decoded,
        log_path,
        calibration,
        sample_rate,
        selected,
        mode=mode,
        averages=averages,
        sensor_calibration=sensor_calibration,
    )
    return report, levels.get("terminal")


def audit_recorded_packet_feedback(
    polar, comparison, decoded, log_path, setup, selected, *, mode, averages
):
    calibration, correction = recorded_packet_setup(setup)
    if mode == LOWER_SITE_MODE:
        metadata = setup[f"{mode}_check"]
        scales = metadata.get("calibrations", {})
        active = str(LOWER_SITE_WINDOWS_MS[selected // 2])
        if (
            correction is not None
            or not isinstance(scales, dict)
            or set(scales) != {str(width) for width in LOWER_SITE_WINDOWS_MS}
            or metadata["feedback_mapping"] != LOWER_SITE_LEVELS[selected]
            or scales[active] != setup["calibration"]
        ):
            raise ValueError(
                "Lower-site packet replay disagrees with the frozen calibration"
            )
        calibration = {
            key: ThreeLevelCalibration(**scale) for key, scale in scales.items()
        }
    raw_scale = raw_rejection = None
    if correction is not None:
        try:
            raw_scale = ThreeLevelCalibration.fit(
                *setup["rotor_anchors_mg"], rotor_axis=True
            )
            if np.min(raw_scale.anchor_gaps_degrees) < setup.get(
                "min_anchor_gap_deg", 0
            ):
                raise ValueError(
                    "The uncorrected marks fall below the recorded minimum angle"
                )
        except ValueError as error:
            raw_scale = None
            raw_rejection = {"status": "setup_rejected", "reason": str(error)}
    report, levels = audit_packet_averages(
        polar,
        comparison,
        decoded,
        log_path,
        calibration,
        setup["sample_rate_hz"],
        selected,
        mode=mode,
        averages=averages,
        sensor_calibration=correction,
        uncorrected_scale=raw_scale,
    )
    if raw_rejection is not None:
        report["without_sensor_calibration"] = raw_rejection
    return report, levels


def audit_packet_averages(
    polar,
    comparison,
    decoded,
    log_path,
    calibration,
    sample_rate,
    selected,
    *,
    mode,
    averages,
    sensor_calibration=None,
    uncorrected_scale=None,
):
    """Verify the original replay and compute named averages from its consumed packets."""
    inference = polar[:, 3]
    if not np.isfinite(inference).all() or np.any(np.diff(inference) <= 0):
        raise ValueError("Expected finite, increasing Polar inference times")
    payload = log_path.read_bytes()
    batches = read_batches(payload, decoded, inference)
    mode = mode or ("packet_short" if comparison.shape[1] == 4 else "packet")
    readouts = packet_readouts(calibration, sample_rate, mode)
    uncorrected_reader = (
        packet_readouts(uncorrected_scale, sample_rate, mode)[selected]
        if uncorrected_scale is not None
        else None
    )
    alternative_readouts = {
        name: PacketReadout(
            readouts[selected].calibration,
            sample_rate,
            lead=False,
            terminal_average_s=width,
            whole_packet=width is None,
        )
        for name, width in averages.items()
    }
    readers = (*readouts, *alternative_readouts.values())
    levels = np.full(comparison.shape, np.nan)
    receipts = np.full((len(inference), 2), np.nan)
    alternative_levels = {name: np.full(len(inference), np.nan) for name in averages}
    if uncorrected_reader is not None:
        uncorrected = alternative_levels[UNCORRECTED_SENSOR_SOURCE] = np.full(
            len(inference), np.nan
        )
    for i, tick in enumerate(inference):
        for packet in batches.get(tick, ()):
            if uncorrected_reader is not None:
                uncorrected_reader.observe_packet(packet)
            if sensor_calibration is not None:
                packet = sensor_calibration.correct_packet(packet)
            for readout in readers:
                readout.observe_packet(packet)
        levels[i] = step_readouts(readouts, tick)
        receipts[i] = readouts[selected].sample_time, readouts[selected].received
        for name, reader in alternative_readouts.items():
            alternative_levels[name][i] = reader.step(tick)
        if uncorrected_reader is not None:
            uncorrected[i] = uncorrected_reader.step(tick)

    for name, agrees in (
        (
            "comparison levels",
            np.isclose(
                levels, comparison, atol=LEVEL_TOLERANCE, rtol=0, equal_nan=True
            ).all(axis=1),
        ),
        (
            "selected level",
            np.isclose(
                levels[:, selected],
                polar[:, 0],
                atol=LEVEL_TOLERANCE,
                rtol=0,
                equal_nan=True,
            ),
        ),
        (
            "sample and receipt times",
            np.isclose(receipts, polar[:, 1:3], atol=0, rtol=0, equal_nan=True).all(
                axis=1
            ),
        ),
    ):
        if not agrees.all():
            first = int(np.flatnonzero(~agrees)[0]) + 1
            raise ValueError(
                f"Polar packet replay disagrees with recorded {name} at tick {first}"
            )
    finite = np.isfinite(levels)
    report = {
        "verified_ticks": len(inference),
        "verified_finite_ticks": int(finite[:, selected].sum()),
        "consumed_packets": sum(len(batch) for batch in batches.values()),
        "consumed_packet_sample_counts": sorted(
            {len(packet.xyz_mg) for batch in batches.values() for packet in batch}
        ),
        "max_abs_level_error": float(
            np.max(np.abs(levels[finite] - comparison[finite]))
        )
        if finite.any()
        else None,
        "packet_log_sha256": hashlib.sha256(payload).hexdigest(),
    }
    if sensor_calibration is not None:
        report["rotor_sensor_calibration"] = sensor_calibration.as_report()
    if uncorrected_reader is not None:
        observed = np.isfinite(uncorrected)
        report["without_sensor_calibration"] = {
            "status": "replayed",
            "finite_ticks": int(observed.sum()),
            "shared_finite_ticks": int((observed & finite[:, selected]).sum()),
        }
    return report, alternative_levels
