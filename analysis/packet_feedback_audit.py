"""Reproduce three-level Polar feedback from the recorded packets used at each tick."""

import csv
import hashlib
import io
from collections import defaultdict

import numpy as np
from polar_packet_readout import PACKET_TICK_COLUMNS, PacketReadout, packet_readouts
from polar_voluntary_tracker import step_readouts

LEVEL_TOLERANCE = 1e-10


def read_batches(payload, decoded, inference):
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
        batches[tick].append(packet)
        previous_sequence, previous_tick = sequence, tick
    return batches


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
):
    """Verify recorded outputs and optionally compute a direct terminal average."""
    inference = polar[:, 3]
    if not np.isfinite(inference).all() or np.any(np.diff(inference) <= 0):
        raise ValueError("Expected finite, increasing Polar inference times")
    payload = log_path.read_bytes()
    batches = read_batches(payload, decoded, inference)
    mode = mode or ("packet_short" if comparison.shape[1] == 4 else "packet")
    readouts = packet_readouts(calibration, sample_rate, mode)
    terminal = None
    if terminal_average_s is not None:
        terminal = PacketReadout(
            calibration, sample_rate, lead=False, terminal_average_s=terminal_average_s
        )
    readers = readouts if terminal is None else (*readouts, terminal)
    levels = np.full(comparison.shape, np.nan)
    receipts = np.full((len(inference), 2), np.nan)
    terminal_levels = np.full(len(inference), np.nan) if terminal is not None else None
    for i, tick in enumerate(inference):
        for packet in batches.get(tick, ()):
            for readout in readers:
                readout.observe_packet(packet)
        levels[i] = step_readouts(readouts, tick)
        receipts[i] = readouts[selected].sample_time, readouts[selected].received
        if terminal is not None:
            terminal_levels[i] = terminal.step(tick)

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
        "max_abs_level_error": float(
            np.max(np.abs(levels[finite] - comparison[finite]))
        )
        if finite.any()
        else None,
        "packet_log_sha256": hashlib.sha256(payload).hexdigest(),
    }
    return report, terminal_levels
