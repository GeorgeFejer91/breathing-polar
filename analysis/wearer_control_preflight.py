# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pylsl==1.18.2", "pyxdf==1.17.5"]
# ///
"""Check live inputs and feedback outlets before a wearer-control block."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree

import numpy as np
import pylsl
from polar_acc_capture import RAW_ACC_LABELS, RAW_ACC_TYPE, decode_capture
from polar_control_display import DISPLAY_CHANNELS
from polar_packet_readout import MAX_AGE_S
from polar_paired_readout import PAIRED_ROLES
from polar_voluntary_tracker import COMPARISON_MODES, COMPARISON_TYPE, OUTLET_LABELS
from pylsl.util import LostError, TimeoutError
from wearer_control_markers import CHANNEL, POSTURE_LABELS, POSTURE_TYPE, STREAM_TYPE


class RawCapture(NamedTuple):
    address: str
    uid: str | None = None
    endpoint_floor_ns: int | None = None


class Stream(NamedTuple):
    kind: str | None
    source_id: str | None
    labels: tuple[str, ...]
    raw: RawCapture | None = None


def stream_plan(
    setup,
    polar_id,
    display_id,
    marker_id,
    airflow_id,
    airflow_label,
    *,
    reference_marker_id=None,
    posture_id=None,
):
    raw_id = setup.get("raw_osc_source_id")
    comparison_id = setup.get("comparison_source_id")
    modes = [
        mode
        for mode in COMPARISON_MODES
        if "feedback_mapping" in setup.get(f"{mode}_check", {})
    ]
    if (comparison_id and len(modes) != 1) or (modes and not comparison_id):
        raise ValueError(
            "The Polar setup must identify its active comparison mode and stream"
        )
    specs = {
        "vernier": Stream("Respiration", None, ("Force",)),
        "airflow": Stream(None, airflow_id, (airflow_label,)),
        "polar": Stream("PolarControl", polar_id, OUTLET_LABELS),
        "display": Stream("PolarDisplay", display_id, DISPLAY_CHANNELS),
        "markers": Stream(STREAM_TYPE, marker_id, (CHANNEL,)),
    }
    if reference_marker_id:
        if marker_id == reference_marker_id:
            raise ValueError(
                "Use separate outlets for Vernier reference and study markers"
            )
        specs["reference_markers"] = Stream(
            STREAM_TYPE, reference_marker_id, (CHANNEL,)
        )
    if setup.get("feedback_mapping") == "paired_rotor":
        clock = setup["paired_clock"]
        inputs = setup["paired_inputs"]
        if (
            not clock.get("qualified")
            or set(inputs) != set(PAIRED_ROLES)
            or raw_id
            or comparison_id
        ):
            raise ValueError(
                "Use a completed paired setup with two clock-qualified raw captures"
            )
        for role in PAIRED_ROLES:
            capture = clock["raw_acc"][role]
            source = inputs[role]
            raw_id, address = source["raw_osc_source_id"], source["axis_stream"]
            if (
                not raw_id
                or not address.startswith("/")
                or raw_id != capture["source_id"]
                or not capture.get("stream_uid")
                or source["sample_rate_hz"] != capture["sample_rate_hz"]
            ):
                raise ValueError(f"Expected a clock-qualified {role} raw stream")
            raw = RawCapture(
                address, capture["stream_uid"], capture["last_device_endpoint_ns"]
            )
            specs[f"{role}_raw"] = Stream(RAW_ACC_TYPE, raw_id, RAW_ACC_LABELS, raw)
        if specs["rotor_raw"].source_id == specs["support_raw"].source_id:
            raise ValueError("The rotor and support need separate raw streams")
    else:
        address = setup.get("axis_stream", "")
        if not raw_id or not address.startswith("/"):
            raise ValueError(
                "This preflight requires a completed Polar OSC setup with raw packet capture"
            )
        specs["raw_packets"] = Stream(
            RAW_ACC_TYPE, raw_id, RAW_ACC_LABELS, RawCapture(address)
        )
    if comparison_id:
        specs["comparison"] = Stream(
            COMPARISON_TYPE, comparison_id, COMPARISON_MODES[modes[0]]
        )
    if posture_id:
        if posture_id in {spec.source_id for spec in specs.values()}:
            raise ValueError(
                "Use a separate posture source ID for the independent observation"
            )
        specs["posture"] = Stream(POSTURE_TYPE, posture_id, POSTURE_LABELS)
    return specs


def choose_stream(matches, *, required_uid=None):
    if len(matches) != 1:
        raise ValueError(
            "multiple matching LSL outlets" if matches else "no matching LSL outlet"
        )
    stream = matches[0]
    if required_uid and stream.uid() != required_uid:
        raise ValueError(
            "The live outlet is a different instance from the clock-qualified capture"
        )
    return stream


def timing(stamps, *, allow_ties=False):
    gaps = np.diff(stamps)
    if len(stamps) < 2:
        raise ValueError("fewer than two live samples received")
    invalid = gaps < 0 if allow_ties else gaps <= 0
    if not np.isfinite(stamps).all() or invalid.any() or sum(gaps) <= 0:
        raise ValueError("invalid or unordered native sample timestamps")
    return {
        "samples": len(stamps),
        "observed_hz": float(len(gaps) / sum(gaps)),
        "max_gap_s": float(max(gaps)),
    }


def check_samples(stamps, rows, columns):
    result = timing(stamps)
    observed = np.asarray(rows, dtype=float)[:, columns]
    finite = np.isfinite(observed)
    if np.min(finite.sum(axis=0)) < 2:
        raise ValueError("fewer than two finite values on a required channel")
    if np.isinf(observed).any():
        raise ValueError("infinite levels on a required channel")
    return dict(
        result,
        finite_samples=int(finite.all(axis=1).sum()),
        level_spans=[
            float(np.ptp(v[ok])) for v, ok in zip(observed.T, finite.T, strict=True)
        ],
    )


def check_paired_feedback(stamps, rows):
    stamp = np.asarray(stamps)
    rows = np.asarray(rows, dtype=float)
    level, capture, receipt, inference = rows.T
    available = np.isfinite(level)
    if (
        not np.isfinite(inference).all()
        or np.any(inference > stamp)
        or not np.isfinite(capture[available]).all()
        or not np.isfinite(receipt[available]).all()
        or np.any(capture[available] < inference[available] - MAX_AGE_S)
        or np.any(capture[available] > receipt[available])
        or np.any(receipt[available] > inference[available])
        or not np.isnan(rows[~available, :3]).all()
    ):
        raise ValueError(
            "Paired feedback timing violates its causal order or freshness bound"
        )
    age = stamp[available] - capture[available]
    return {
        "median_capture_age_upper_s": float(np.median(age)),
        "p95_capture_age_upper_s": float(np.quantile(age, 0.95)),
    }


def visible_span(stamps, levels, max_gap_s):
    stamps = np.asarray(stamps, dtype=float)
    finite = np.isfinite(levels)
    joined = finite[:-1] & finite[1:] & (np.diff(stamps) <= max_gap_s)
    boundaries = np.flatnonzero(np.r_[True, ~joined, True])
    return float(np.max(stamps[boundaries[1:] - 1] - stamps[boundaries[:-1]]))


def observe(
    specs,
    duration,
    max_airflow_gap,
    *,
    min_unclipped=None,
    max_display_gap=None,
    max_posture_gap=None,
):
    discovered = pylsl.resolve_streams(wait_time=2.0)
    problems, reports = {}, {}
    with ExitStack() as stack:
        subscriptions, selected = {}, {}
        for role, spec in specs.items():
            available = [
                info
                for info in discovered
                if (spec.kind is None or info.type() == spec.kind)
                and (spec.source_id is None or info.source_id() == spec.source_id)
            ]
            try:
                if spec.raw and spec.raw.uid:
                    choose_stream(available, required_uid=spec.raw.uid)
                options = []
                for info in available:
                    inlet = pylsl.StreamInlet(info, max_buflen=1, recover=False)
                    stack.callback(inlet.close_stream)
                    labels = tuple(
                        el.text
                        for el in ElementTree.fromstring(
                            inlet.info(timeout=3).as_xml()
                        ).findall("./desc/channels/channel/label")
                    )
                    if (
                        spec.labels[0] in labels and labels.count(spec.labels[0]) == 1
                        if role == "airflow"
                        else labels == spec.labels
                    ):
                        options.append((info, inlet, labels))
                if available and not options:
                    raise ValueError(
                        f"expected channel labels {', '.join(spec.labels)}"
                    )
                info, inlet, labels = choose_stream(options)
                if info.uid() in selected:
                    raise ValueError(f"reuses the {selected[info.uid()]} outlet")
                selected[info.uid()] = role
                inlet.open_stream(timeout=3)
                subscriptions[role] = inlet, labels, [], []
                reports[role] = {"name": info.name(), "source_id": info.source_id()}
            except (ValueError, TimeoutError, LostError) as error:
                problems[role] = str(error)
        for inlet, _, _, _ in subscriptions.values():
            inlet.flush()
        deadline = time.monotonic() + duration
        while subscriptions and time.monotonic() < deadline:
            for role, (inlet, _, rows, stamps) in subscriptions.items():
                if role in problems:
                    continue
                try:
                    chunk, times = inlet.pull_chunk(timeout=0, max_samples=512)
                    rows.extend(chunk)
                    stamps.extend(times)
                except LostError as error:
                    problems[role] = str(error)
            time.sleep(0.02)
        for role, (_, labels, rows, stamps) in subscriptions.items():
            if role in problems:
                continue
            try:
                spec = specs[role]
                if spec.kind == STREAM_TYPE:
                    reports[role]["samples"] = len(stamps)
                    continue
                if spec.raw:
                    reports[role].update(timing(stamps, allow_ties=True))
                    packets = decode_capture(stamps, rows, spec.raw.address)
                    floor = spec.raw.endpoint_floor_ns
                    if floor is not None:
                        device_ns = [packet.sensor_ns for _, packet in packets]
                        if device_ns[0] < floor or np.any(np.diff(device_ns) <= 0):
                            raise ValueError(
                                "The raw Polar device clock reset or did not advance"
                            )
                    reports[role]["xyz_samples"] = sum(
                        len(p.xyz_mg) for _, p in packets
                    )
                    continue
                columns = (
                    (labels.index(specs[role].labels[0]),)
                    if role == "airflow"
                    else tuple(range(len(labels)))
                    if role in ("comparison", "posture")
                    else (0,)
                )
                reports[role].update(check_samples(stamps, rows, columns))
                if role == "posture" and (
                    reports[role]["finite_samples"] != reports[role]["samples"]
                    or (
                        max_posture_gap is not None
                        and reports[role]["max_gap_s"] > max_posture_gap
                    )
                ):
                    problems[role] = (
                        "posture measurements contain blank or late samples"
                    )
                if role == "polar" and "rotor_raw" in specs:
                    reports[role].update(check_paired_feedback(stamps, rows))
                if role == "display":
                    reports[role]["clipped_frames"] = sum(row[1] == 1 for row in rows)
                    if max_display_gap is not None:
                        display = np.asarray(rows, dtype=float)
                        unclipped = np.where(display[:, 1] == 0, display[:, 0], np.nan)
                        span = visible_span(stamps, unclipped, max_display_gap)
                        reports[role]["longest_unclipped_span_s"] = span
                        if min_unclipped is not None and span < min_unclipped:
                            problems[role] = (
                                "No continuous visible, unclipped display interval of the requested length"
                            )
                if (
                    role == "airflow"
                    and max_airflow_gap is not None
                    and reports[role]["max_gap_s"] > max_airflow_gap
                ):
                    problems[role] = (
                        "observed sample gap exceeds the specified airflow limit"
                    )
            except ValueError as error:
                problems[role] = str(error)
    return {
        "ready_for_rehearsal": not problems,
        "outlets": reports,
        "problems": problems,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("setup", type=Path)
    cli.add_argument("display", type=Path)
    cli.add_argument("marker_source_id")
    cli.add_argument("--airflow-source-id", required=True)
    cli.add_argument("--airflow-channel", required=True)
    cli.add_argument("--duration-s", type=float, default=6.0)
    cli.add_argument("--max-airflow-gap-s", type=float)
    cli.add_argument("--posture-source-id")
    cli.add_argument("--max-posture-gap-s", type=float)
    cli.add_argument("--reference-marker-id")
    cli.add_argument("--min-unclipped-s", type=float)
    cli.add_argument("--max-display-gap-s", type=float)
    args = cli.parse_args()
    limits = [args.duration_s] + [
        value
        for value in (
            args.max_airflow_gap_s,
            args.max_posture_gap_s,
            args.max_display_gap_s,
            args.min_unclipped_s,
        )
        if value is not None
    ]
    if not np.isfinite(limits).all() or min(limits) <= 0:
        cli.error("time limits must be positive and finite")
    if args.min_unclipped_s is not None and (
        args.max_display_gap_s is None or args.min_unclipped_s >= args.duration_s
    ):
        cli.error("set --max-display-gap-s and monitor longer than --min-unclipped-s")
    if args.max_posture_gap_s is not None and not args.posture_source_id:
        cli.error("set --posture-source-id to check the posture gap limit")
    try:
        setup = json.loads(args.setup.read_bytes())
        display = json.loads(args.display.read_bytes())
        polar_id = args.setup.name.removesuffix(".setup.json")
        display_id = args.display.name.removesuffix(".display.json")
        if (
            setup.get("status") == "setup_failed"
            or display["polar_source_id"] != polar_id
        ):
            raise ValueError("the display must identify this successful Polar setup")
        specs = stream_plan(
            setup,
            polar_id,
            display_id,
            args.marker_source_id,
            args.airflow_source_id,
            args.airflow_channel,
            reference_marker_id=args.reference_marker_id,
            posture_id=args.posture_source_id,
        )
    except (OSError, KeyError, ValueError) as error:
        cli.error(str(error))
    result = observe(
        specs,
        args.duration_s,
        args.max_airflow_gap_s,
        min_unclipped=args.min_unclipped_s,
        max_display_gap=args.max_display_gap_s,
        max_posture_gap=args.max_posture_gap_s,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["ready_for_rehearsal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
