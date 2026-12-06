# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pylsl==1.18.2", "scipy==1.17.0"]
# ///

"""Publish paired Polar feedback from two ongoing, clock-qualified raw captures."""

import argparse
import csv
import json
import math
import socket
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import pylsl
from polar_acc_capture import RAW_ACC_LABELS, RAW_ACC_TYPE, decode_capture
from polar_packet_readout import PACKET_TICK_COLUMNS, SHORT_AVERAGE_S
from polar_paired_readout import (
    PAIRED_ROLES,
    PAIRED_WINDOW_MS,
    PairedPacketReadout,
    paired_packet_logs,
)
from polar_voluntary_tracker import OUTLET_LABELS, OUTLET_NAME

OUTPUT_HZ = 50


class RawInput:
    def __init__(self, setup, capture):
        source_id = setup["raw_osc_source_id"]
        if (
            capture["source_id"] != source_id
            or not capture["stream_uid"]
            or capture["sample_rate_hz"] != setup["sample_rate_hz"]
        ):
            raise ValueError(
                f"{source_id} needs a clock report from its current capture"
            )
        sources = pylsl.resolve_byprop("source_id", source_id, timeout=3.0)
        if (
            len(sources) != 1
            or sources[0].type() != RAW_ACC_TYPE
            or sources[0].channel_count() != len(RAW_ACC_LABELS)
            or sources[0].uid() != capture["stream_uid"]
            or sources[0].hostname().casefold() != socket.gethostname().casefold()
        ):
            raise ValueError(
                f"Expected the original local raw Polar stream {source_id}"
            )
        self.address = setup["axis_stream"]
        self.endpoint_floor = capture["last_device_endpoint_ns"]
        self.started_s = -math.inf
        self.sequence = None
        self.inlet = pylsl.StreamInlet(sources[0], max_buflen=1, recover=False)
        try:
            self.inlet.open_stream(timeout=3.0)
        except BaseException:
            self.inlet.close_stream()
            raise

    def packets(self):
        rows, stamps = self.inlet.pull_chunk(max_samples=256)
        if not stamps:
            return []
        decoded = decode_capture(stamps, rows, self.address)
        if self.sequence is not None and decoded[0][0] != self.sequence + 1:
            raise ValueError(
                "The live raw OSC receive sequence skipped or repeated a packet"
            )
        self.sequence = decoded[-1][0]
        packets = [
            packet for _, packet in decoded if packet.received_s >= self.started_s
        ]
        if any(packet.sensor_ns < self.endpoint_floor for packet in packets):
            raise ValueError("A device clock went behind the qualified capture")
        return packets


def publish(readout, raw_inputs, outlet, writer, journal, clock, duration):
    start = clock()
    while duration is None or clock() - start < duration:
        scheduled = clock()
        batches = [raw.packets() for raw in raw_inputs]
        for batch, support in zip(batches, (False, True), strict=True):
            for packet in batch:
                readout.observe(packet, support=support)
        inference = clock()
        reading = readout.step(inference)
        emitted = clock()
        values = (math.nan,) * 3 if reading is None else reading
        outlet.push_sample([*values, inference], timestamp=emitted)
        writer.writerow(
            (emitted, "polar", "" if reading is None else reading.level, "")
        )
        for log, batch in zip(journal, batches, strict=True):
            log.writerows(
                (packet.received_s, packet.sensor_ns, len(packet.xyz_mg), inference)
                for packet in batch
            )
        if readout.clock_reset:
            raise ValueError("A paired device clock reset. Repeat clock setup.")
        time.sleep(max(0.0, scheduled + 1 / OUTPUT_HZ - clock()))


def run(
    rotor,
    support,
    timing,
    poses,
    destination,
    duration,
    *,
    start_on_enter=False,
    window_s=SHORT_AVERAGE_S,
    fit_sensor_offsets=False,
):
    sidecar = destination.with_suffix(".setup.json")
    logs = paired_packet_logs(destination.parent, destination.stem)
    if any(path.exists() for path in (destination, sidecar, *logs.values())):
        raise ValueError("Use a new paired feedback CSV filename")
    if (
        not timing.get("qualified")
        or timing["confirmation_not_before_s"] > pylsl.local_clock()
    ):
        raise ValueError("Use a completed clock qualification on this recorder clock")
    if rotor.get("calibration_geometry") != "rotor_axis":
        raise ValueError("Use a Polar-only three-mark rotor-axis setup")
    if rotor["raw_osc_source_id"] == support["raw_osc_source_id"]:
        raise ValueError("The rotor and support need separate raw streams")
    anchors = rotor.get("rotor_anchors_mg") if fit_sensor_offsets else None
    if fit_sensor_offsets and anchors is None:
        raise ValueError(
            "Repeat the three-mark rotor setup to save its original XYZ captures"
        )
    readout = PairedPacketReadout.from_measurements(
        rotor["calibration"],
        poses,
        timing,
        rotor["sample_rate_hz"],
        support["sample_rate_hz"],
        window_s=window_s,
        rotor_anchors_mg=anchors,
    )
    calibration = readout.calibration
    if (
        fit_sensor_offsets
        and min(calibration.rotor.anchor_gaps_degrees) < rotor["min_anchor_gap_deg"]
    ):
        raise ValueError(
            "The offset-corrected rotor marks are closer than the configured setup minimum"
        )
    info = pylsl.StreamInfo(
        OUTLET_NAME,
        "PolarControl",
        len(OUTLET_LABELS),
        0,
        pylsl.cf_double64,
        destination.stem,
    )
    channels = info.desc().append_child("channels")
    for label in OUTLET_LABELS:
        channels.append_child("channel").append_child_value("label", label)
    with ExitStack() as stack:
        inputs = []
        paired_inputs = {}
        for role, setup in zip(PAIRED_ROLES, (rotor, support), strict=True):
            raw = RawInput(setup, timing["raw_acc"][role])
            stack.callback(raw.inlet.close_stream)
            inputs.append(raw)
            paired_inputs[role] = {
                key: setup[key]
                for key in ("raw_osc_source_id", "axis_stream", "sample_rate_hz")
            }
        metadata = {
            "calibration": asdict(calibration.rotor),
            "windows_lsl_s": rotor["windows_lsl_s"],
            "feedback_mapping": "paired_rotor",
            "output_hz": OUTPUT_HZ,
            "locked_poses": poses,
            "support_to_rotor": calibration.support_to_rotor.tolist(),
            "paired_clock": timing,
            "paired_inputs": paired_inputs,
            "paired_window_s": readout.window_s,
        }
        if fit_sensor_offsets:
            metadata["sensor_offset_fit"] = {
                "rotor_anchors_mg": anchors,
                "offsets_mg": calibration.sensor_offsets_mg.tolist(),
            }
        with sidecar.open("x", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, allow_nan=False)
        file = stack.enter_context(
            destination.open("x", newline="", encoding="utf-8", buffering=1)
        )
        writer = csv.writer(file)
        writer.writerow(("time_s", "source", "level", "clipped"))
        journal = []
        for path in logs.values():
            log_file = stack.enter_context(
                path.open("x", newline="", encoding="utf-8", buffering=1)
            )
            log = csv.writer(log_file)
            log.writerow(PACKET_TICK_COLUMNS)
            journal.append(log)
        outlet = pylsl.StreamOutlet(info)
        print(f"Paired feedback source ID: {destination.stem}", flush=True)
        if start_on_enter:
            input(
                "Start LabRecorder with both raw streams and paired feedback, then press Enter. "
            )
            start_s = pylsl.local_clock()
            for raw in inputs:
                raw.inlet.flush()
                raw.started_s = start_s
        publish(readout, inputs, outlet, writer, journal, pylsl.local_clock, duration)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rotor_setup", type=Path)
    cli.add_argument("support_setup", type=Path)
    cli.add_argument("clock_report", type=Path)
    cli.add_argument("locked_poses", type=Path)
    cli.add_argument("--csv", type=Path, required=True)
    cli.add_argument("--duration-s", type=float)
    cli.add_argument(
        "--fit-sensor-offsets",
        action="store_true",
        help="fit fixed XYZ offsets from six or more widely spread locked bench poses",
    )
    cli.add_argument(
        "--window-ms",
        type=int,
        choices=PAIRED_WINDOW_MS,
        default=round(1000 * SHORT_AVERAGE_S),
        help="shared trailing average in milliseconds (default 30)",
    )
    cli.add_argument(
        "--start-on-enter",
        action="store_true",
        help="wait for LabRecorder before using packets",
    )
    args = cli.parse_args()
    if args.duration_s is not None and (
        not math.isfinite(args.duration_s) or args.duration_s <= 0
    ):
        cli.error("--duration-s must be positive")
    try:
        run(
            *(
                json.loads(path.read_bytes())
                for path in (
                    args.rotor_setup,
                    args.support_setup,
                    args.clock_report,
                    args.locked_poses,
                )
            ),
            args.csv,
            args.duration_s,
            start_on_enter=args.start_on_enter,
            window_s=args.window_ms / 1000,
            fit_sensor_offsets=args.fit_sensor_offsets,
        )
    except KeyboardInterrupt:
        return 0
    except (
        OSError,
        EOFError,
        ValueError,
        KeyError,
        pylsl.util.LostError,
        pylsl.util.TimeoutError,
    ) as error:
        cli.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
