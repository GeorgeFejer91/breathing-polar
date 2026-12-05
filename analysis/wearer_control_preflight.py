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
from polar_voluntary_tracker import COMPARISON_MODES, COMPARISON_TYPE, OUTLET_LABELS
from pylsl.util import LostError, TimeoutError
from wearer_control_markers import CHANNEL, STREAM_TYPE


class Stream(NamedTuple):
    kind: str | None
    source_id: str | None
    labels: tuple[str, ...]


def stream_plan(setup, polar_id, display_id, marker_id, airflow_id, airflow_label):
    raw_id = setup.get("raw_osc_source_id")
    if not raw_id or not setup.get("axis_stream", "").startswith("/"):
        raise ValueError(
            "This preflight requires a completed Polar OSC setup with raw packet capture"
        )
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
        "raw_packets": Stream(RAW_ACC_TYPE, raw_id, RAW_ACC_LABELS),
        "polar": Stream("PolarControl", polar_id, OUTLET_LABELS),
        "display": Stream("PolarDisplay", display_id, DISPLAY_CHANNELS),
        "markers": Stream(STREAM_TYPE, marker_id, (CHANNEL,)),
    }
    if comparison_id:
        specs["comparison"] = Stream(
            COMPARISON_TYPE, comparison_id, COMPARISON_MODES[modes[0]]
        )
    return specs


def choose_stream(matches):
    if len(matches) != 1:
        raise ValueError(
            "multiple matching LSL outlets" if matches else "no matching LSL outlet"
        )
    return matches[0]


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


def observe(specs, axis_address, duration, max_airflow_gap):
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
                if role == "markers":
                    reports[role]["samples"] = len(stamps)
                    continue
                if role == "raw_packets":
                    reports[role].update(timing(stamps, allow_ties=True))
                    packets = decode_capture(stamps, rows, axis_address)
                    reports[role]["xyz_samples"] = sum(
                        len(p.xyz_mg) for _, p in packets
                    )
                    continue
                columns = (
                    (labels.index(specs[role].labels[0]),)
                    if role == "airflow"
                    else tuple(range(len(labels)))
                    if role == "comparison"
                    else (0,)
                )
                reports[role].update(check_samples(stamps, rows, columns))
                if role == "display":
                    reports[role]["clipped_frames"] = sum(row[1] == 1 for row in rows)
                if role == "airflow" and max_airflow_gap is not None:
                    if reports[role]["max_gap_s"] > max_airflow_gap:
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
    args = cli.parse_args()
    limits = [args.duration_s] + (
        [] if args.max_airflow_gap_s is None else [args.max_airflow_gap_s]
    )
    if not np.isfinite(limits).all() or min(limits) <= 0:
        cli.error("duration and airflow gap must be positive finite values")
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
        )
    except (OSError, KeyError, ValueError) as error:
        cli.error(str(error))
    result = observe(
        specs, setup["axis_stream"], args.duration_s, args.max_airflow_gap_s
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["ready_for_rehearsal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
