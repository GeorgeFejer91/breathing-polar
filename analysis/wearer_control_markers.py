# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pylsl==1.18.2", "pyxdf==1.17.5", "scipy==1.17.1"]
# ///
"""Mark wearer-directed opportunities and prepare a review without Polar outputs."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from convert_xdf_to_csv import channel_labels
from export_wearer_control import recorded_stream
from polar_acc_capture import RAW_ACC_TYPE
from polar_box_cues import BOX_PHASES, CHANNEL, STREAM_NAME, STREAM_TYPE
from polar_height_check import HEIGHT_CHECK_CONDITION
from polar_voluntary_tracker import COMPARISON_TYPE
from pyxdf import load_xdf
from wearer_control_identity import recording_fingerprint, sha256_file

REVIEW_SCHEMA = "wearer-control-review-v1"
POSTURE_TYPE = "WearerPostureReference"
POSTURE_LABELS = ("posture_forward_deg", "posture_lateral_deg")
ISOLATED_MATCH_ROLES = ("depth", "posture")
MATCH_ROLES = (*ISOLATED_MATCH_ROLES, "mixed")
REMOUNT_POSES = ("primary", "forward", "side")
REMOUNT_HOLDS = ("high", "low")
REMOUNT_MOUNTS = ("before", "after")
COMMANDS = (
    "block <condition> <name> | cycles <condition> <name> | "
    "box-start <pair-id> <smaller|larger> | match-start <pair-id> <depth|posture|mixed> | "
    "cue <label> | hold <label> | "
    "transition <label> | end | quit"
)


class MarkerProtocol:
    """Keep blocks and opportunities disjoint and preserve the original operator times."""

    def __init__(self):
        self.blocks = []
        self.block = None
        self.opportunity = None
        self.last_time = -np.inf
        self.sequence = 0
        self.complete = False
        self.presented_phase = None

    def start_block(self, stamp, condition, name, *, score_cycles=False):
        if self.block is not None or not name:
            raise ValueError(
                "Start a new block with a condition and name after ending the current block"
            )
        self.block = {
            "name": name,
            "condition": condition,
            "score_cycles": score_cycles,
            "start_s": stamp,
            "cues": [],
            "opportunities": [],
        }

    def start_opportunity(self, stamp, kind, label):
        if "matched_posture" in self.block and kind != "posture_match":
            raise ValueError(
                "A matched posture block already contains its review opportunity"
            )
        if self.opportunity is not None:
            raise ValueError("End the current opportunity before opening another")
        self.opportunity = {
            "kind": kind,
            "label": label,
            "start_mark_s": stamp,
            "review": None,
        }

    def end_interval(self, stamp):
        if self.opportunity is not None:
            self.opportunity["end_mark_s"] = stamp
            self.block["opportunities"].append(self.opportunity)
            self.opportunity = None
        else:
            self.block["end_s"] = stamp
            self.blocks.append(self.block)
            self.block = None

    def mark_box_start(self, stamp, pair, depth):
        self.block["box_depth"] = {
            "pair_id": pair,
            "requested_depth": depth,
            "cue_s": stamp,
        }

    def present_box_phase(self, stamp, phase):
        if (
            self.presented_phase is None
            or phase != BOX_PHASES[BOX_PHASES.index(self.presented_phase) + 1]
        ):
            raise ValueError("Expected the next displayed box phase")
        if self.opportunity is not None:
            self.end_interval(stamp)
        if phase == "end":
            self.block["box_depth"]["phase_times_s"] = {
                cue["label"]: cue["time_s"] for cue in self.block["cues"]
            }
            self.end_interval(stamp)
            self.presented_phase = None
            return
        self.block["cues"].append({"time_s": stamp, "label": phase})
        if phase in ("high", "low"):
            self.start_opportunity(stamp, "hold", phase)
        elif phase == "exhale":
            self.start_opportunity(stamp, "transition", phase)
            self.opportunity["after_hold"] = True
        self.presented_phase = phase

    def accept(self, stamp, line):
        if self.complete or not np.isfinite(stamp) or stamp <= self.last_time:
            raise ValueError("Marker times must increase on the recording clock")
        command, _, text = line.strip().partition(" ")
        text = text.strip()
        if command == "complete" and not text:
            if self.block is not None or not self.blocks:
                raise ValueError("End all blocks before closing the session")
            self.complete = True
        elif command == "box-phase":
            self.present_box_phase(stamp, text)
        elif self.presented_phase is not None:
            raise ValueError("Finish the displayed box before entering manual markers")
        elif command == "present-box":
            fields = text.split()
            if len(fields) != 2 or fields[1] not in ("smaller", "larger"):
                raise ValueError("Supply the box pair ID and smaller or larger")
            pair, depth = fields
            self.start_block(stamp, "box", f"Box breath {depth}")
            self.mark_box_start(stamp, pair, depth)
            self.block["cues"].append({"time_s": stamp, "label": "inhale"})
            self.start_opportunity(stamp, "transition", "inhale")
            self.presented_phase = "inhale"
        elif command in ("block", "cycles"):
            condition, _, name = text.partition(" ")
            self.start_block(
                stamp, condition, name.strip(), score_cycles=command == "cycles"
            )
        elif command == "match-start":
            fields = text.split()
            if len(fields) != 2 or fields[1] not in MATCH_ROLES:
                raise ValueError(
                    "Supply the matched pair ID and depth, posture or mixed"
                )
            pair, role = fields
            self.start_block(stamp, "matched-posture", f"{pair} {role}")
            self.block["matched_posture"] = {"pair_id": pair, "role": role}
            self.start_opportunity(stamp, "posture_match", role)
        elif self.block is None:
            raise ValueError("Start a block before marking an event or ending")
        elif command == "box-start":
            fields = text.split()
            if len(fields) != 2 or fields[1] not in ("smaller", "larger"):
                raise ValueError("Supply the box pair ID and smaller or larger")
            if "box_depth" in self.block:
                raise ValueError("Mark the box start only once per block")
            if self.opportunity is not None or self.block["opportunities"]:
                raise ValueError("Mark the box start before its opportunities")
            self.mark_box_start(stamp, *fields)
        elif command == "cue" and text:
            self.block["cues"].append({"time_s": stamp, "label": text})
        elif command in ("hold", "transition") and text:
            self.start_opportunity(stamp, command, text)
        elif command == "end" and not text:
            self.end_interval(stamp)
            if self.block is not None and "matched_posture" in self.block:
                self.end_interval(stamp)
        else:
            raise ValueError(COMMANDS)
        self.last_time = stamp
        self.sequence += 1
        return {"sequence": self.sequence, "command": line.strip()}

    def finished(self):
        if not self.complete:
            raise ValueError(
                "The recorder did not capture an explicit session completion marker"
            )
        return self.blocks


def remount_guidance():
    """Mark the same calibration and evaluation order around a same-site refit."""
    starts = (
        "Mark the before block once the original Polar setup finishes.",
        "Mark the after block once the Polar is refitted at the same marked site.",
    )
    prompts = (
        "Mark the stable neutral pose with ordinary breathing.",
        "Mark the stable forward lean with ordinary breathing.",
        "Mark the stable sideways verification pose with ordinary breathing.",
        "Mark the cue for a comfortable high four-second hold.",
        "Mark the cue for a comfortable low four-second hold.",
    )
    for phase, instruction in zip(REMOUNT_MOUNTS, starts, strict=True):
        yield instruction, f"block remount {phase}"
        for label, cue in zip((*REMOUNT_POSES, *REMOUNT_HOLDS), prompts, strict=True):
            yield cue, f"hold {label}"
            finish = (
                "End the pose after at least four seconds of stable measurement."
                if label in REMOUNT_POSES
                else "End the mark after breathing resumes."
            )
            yield finish, "end"
        yield f"End the {phase} block.", "end"
    yield "Finish the remount marker stream.", "quit"


def operator_commands(guidance):
    if guidance is None:
        while True:
            yield input("> ").strip()
    else:
        for label, command in guidance:
            while input(f"{label} [Enter] ").strip():
                print(
                    "Press Enter when the event occurs. Ctrl+C ends an incomplete run."
                )
            yield command


def record(path, guidance=None):
    import pylsl

    with path.open("x", encoding="utf-8", newline="") as file:
        info = pylsl.StreamInfo(
            STREAM_NAME, STREAM_TYPE, 1, 0, pylsl.cf_string, path.stem
        )
        channel = info.desc().append_child("channels").append_child("channel")
        channel.append_child_value("label", CHANNEL)
        outlet = pylsl.StreamOutlet(info)
        writer = csv.writer(file)
        writer.writerow(("lsl_timestamp_s", "marker"))
        file.flush()
        print(
            f"LSL output ready: {STREAM_NAME} ({path.stem}). Begin after LabRecorder is recording."
        )
        if guidance is None:
            print(COMMANDS)
        else:
            print("Waiting for the recorder to subscribe to the marker stream.")
            try:
                while not outlet.wait_for_consumers(0.5):
                    pass
            except KeyboardInterrupt:
                raise ValueError(
                    "Marker capture ended before the recorder subscribed"
                ) from None
        commands = operator_commands(guidance)
        protocol = MarkerProtocol()
        while True:
            try:
                line = next(commands)
            except (EOFError, KeyboardInterrupt, StopIteration):
                raise ValueError("Marker capture ended before quit") from None
            stamp = pylsl.local_clock()
            if not line:
                continue
            try:
                marker = protocol.accept(stamp, "complete" if line == "quit" else line)
            except ValueError as error:
                print(error)
                continue
            payload = json.dumps(marker, ensure_ascii=False)
            writer.writerow((stamp, payload))
            file.flush()
            outlet.push_sample([payload], timestamp=stamp)
            if protocol.complete:
                return


def recorded_blocks(streams, marker_id, tolerance):
    marker_time, markers, _, _ = recorded_stream(
        streams, STREAM_TYPE, (CHANNEL,), tolerance, marker_id, dtype=str
    )
    protocol = MarkerProtocol()
    for stamp, payload in zip(marker_time, markers[:, 0], strict=True):
        event = json.loads(payload)
        if event["sequence"] != protocol.sequence + 1:
            raise ValueError(
                "Recorder missed, duplicated or reordered an operator marker"
            )
        protocol.accept(float(stamp), event["command"])
    return protocol.finished()


def reference_mark_windows(streams, marker_id, tolerance):
    blocks = recorded_blocks(streams, marker_id, tolerance)
    if len(blocks) != 1 or blocks[0]["condition"] != "reference":
        raise ValueError("Use one dedicated reference block for Vernier scaling")
    opportunities = blocks[0]["opportunities"]
    if [(event["kind"], event["label"]) for event in opportunities] != [
        ("hold", "low"),
        ("hold", "middle"),
        ("hold", "high"),
    ]:
        raise ValueError("Mark Vernier reference holds in low, middle, high order")
    return {
        event["label"]: (event["start_mark_s"], event["end_mark_s"])
        for event in opportunities
    }


def draft_review(
    xdf,
    marker_id,
    destination,
    tolerance,
    airflow_id=None,
    airflow_channel=None,
    *,
    posture_id=None,
):
    if destination.exists():
        raise FileExistsError("Use a new review directory")
    selectors = [{"type": STREAM_TYPE, "source_id": marker_id}, {"type": "Respiration"}]
    if airflow_id:
        selectors.append({"source_id": airflow_id})
    if posture_id and posture_id != airflow_id:
        selectors.append({"type": POSTURE_TYPE, "source_id": posture_id})
    with recording_fingerprint(xdf) as recording_hash:
        streams, _ = load_xdf(
            str(xdf),
            synchronize_clocks=False,
            dejitter_timestamps=False,
            select_streams=selectors,
        )
    blocks = recorded_blocks(streams, marker_id, tolerance)
    belt_time, force, _, _ = recorded_stream(
        streams, "Respiration", ("Force",), tolerance
    )
    references = [("vernier_force_n", belt_time, force[:, 0])]
    if airflow_id:
        options = [
            stream["info"]
            for stream in streams
            if stream["info"]["source_id"] == [airflow_id]
        ]
        if (
            len(options) != 1
            or options[0]["type"][0]
            in {
                STREAM_TYPE,
                "Accelerometer",
                RAW_ACC_TYPE,
                "PolarControl",
                COMPARISON_TYPE,
                POSTURE_TYPE,
                "PolarDisplay",
                "stim",
            }
            or (options[0]["type"] == ["Respiration"] and airflow_channel == "Force")
        ):
            raise ValueError(
                "Choose one independent airflow source by its LSL source ID"
            )
        labels = tuple(channel_labels(options[0]))
        if airflow_channel not in labels:
            raise ValueError("The chosen airflow channel is absent")
        flow_time, flow, _, _ = recorded_stream(
            streams, options[0]["type"][0], labels, tolerance, airflow_id
        )
        references.append(
            ("airflow", flow_time, flow[:, labels.index(airflow_channel)])
        )
    if posture_id:
        posture_time, angles, _, _ = recorded_stream(
            streams, POSTURE_TYPE, POSTURE_LABELS, tolerance, posture_id
        )
        references.extend(
            (name, posture_time, values)
            for name, values in zip(POSTURE_LABELS, angles.T, strict=True)
        )
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "review"
        staged.mkdir()
        draft = {
            "schema": REVIEW_SCHEMA,
            "airflow": {"source_id": airflow_id, "channel": airflow_channel}
            if airflow_id
            else None,
            "review_blocks": blocks,
        }
        reference_path = staged / "reference.csv"
        with reference_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("time_s", "source", "value"))
            for name, time, values in references:
                writer.writerows(
                    (t, name, value if np.isfinite(value) else "")
                    for t, value in zip(time, values, strict=True)
                )
        draft["recording"] = {
            "xdf_sha256": recording_hash,
            "reference_sha256": sha256_file(reference_path),
        }
        if posture_id:
            draft["recording"]["posture_source_id"] = posture_id
        (staged / "review.json").write_text(
            json.dumps(draft, indent=2) + "\n", encoding="utf-8"
        )
        staged.rename(destination)


def finalized_events(draft, airflow_times, *, max_airflow_gap_s=None):
    if draft.get("schema") != REVIEW_SCHEMA or not draft["review_blocks"]:
        raise ValueError("Expected a wearer-control review with operator blocks")
    if max_airflow_gap_s is not None and not (
        np.isfinite(max_airflow_gap_s) and max_airflow_gap_s > 0
    ):
        raise ValueError(
            "The qualified maximum airflow gap must be positive and finite"
        )
    if not np.isfinite(airflow_times).all() or np.any(np.diff(airflow_times) <= 0):
        raise ValueError("Airflow sample times must be finite and strictly increasing")
    output = []
    for block in draft["review_blocks"]:
        scored = {
            key: block[key]
            for key in ("name", "condition", "start_s", "end_s", "score_cycles")
        }
        if "box_depth" in block:
            scored["box_depth"] = block["box_depth"]
        if "matched_posture" in block:
            scored["matched_posture"] = block["matched_posture"]
        scored["events"] = []
        scored["rejected_opportunities"] = []
        for opportunity in block["opportunities"]:
            review = opportunity["review"]
            if review is None or review.get("status") not in ("accepted", "rejected"):
                raise ValueError(
                    f"{opportunity['label']}: make an explicit review decision"
                )
            if review["status"] == "rejected":
                scored["rejected_opportunities"].append(
                    {
                        key: opportunity[key]
                        for key in ("kind", "label", "start_mark_s", "end_mark_s")
                    }
                )
                continue
            start, end = review["start_s"], review["end_s"]
            if not (
                np.isfinite([start, end]).all()
                and block["start_s"] <= start < end <= block["end_s"]
            ):
                raise ValueError(
                    f"{opportunity['label']}: observed interval lies outside its block"
                )
            event = {
                "kind": opportunity["kind"],
                "label": opportunity["label"],
                "start_s": start,
                "end_s": end,
            }
            if block["condition"] == HEIGHT_CHECK_CONDITION:
                event.update(
                    start_mark_s=opportunity["start_mark_s"],
                    end_mark_s=opportunity["end_mark_s"],
                )
            if event["kind"] in ("hold", "posture_match"):
                verified = review["airflow_verified"]
                if not isinstance(verified, bool):
                    raise ValueError("airflow_verified must be an explicit boolean")
                event["airflow_verified"] = verified
                if verified:
                    first = np.searchsorted(airflow_times, start)
                    stop = np.searchsorted(airflow_times, end, side="right")
                    observed = airflow_times[first:stop]
                    label = opportunity["label"]
                    if not draft["airflow"] or len(observed) < 2:
                        raise ValueError(
                            f"{label}: an airflow-verified interval needs recorded airflow"
                        )
                    if max_airflow_gap_s is None:
                        raise ValueError(
                            f"{label}: supply the qualified maximum airflow gap"
                        )
                    gap = float(np.max(np.diff(np.r_[start, observed, end])))
                    if gap > max_airflow_gap_s + 1e-9:
                        raise ValueError(
                            f"{label}: airflow gap {gap:.6g} s exceeds the qualified limit "
                            f"of {max_airflow_gap_s:.6g} s"
                        )
                    event["airflow_coverage"] = {
                        "samples": len(observed),
                        "max_gap_s": gap,
                        "allowed_gap_s": max_airflow_gap_s,
                    }
            elif event["kind"] == "transition":
                after_hold = review.get(
                    "after_hold", opportunity.get("after_hold", False)
                )
                if not isinstance(after_hold, bool):
                    raise ValueError("after_hold must be an explicit boolean")
                event["after_hold"] = after_hold
            else:
                raise ValueError(f"Unknown opportunity kind {event['kind']!r}")
            scored["events"].append(event)
        output.append(scored)
    result = {"blocks": output}
    if "recording" in draft:
        result["recording"] = draft["recording"]
    return result


def finalize(directory, destination, *, max_airflow_gap_s=None):
    draft = json.loads((directory / "review.json").read_bytes())
    reference = directory / "reference.csv"
    if (
        "recording" in draft
        and sha256_file(reference) != draft["recording"]["reference_sha256"]
    ):
        raise ValueError("The review reference CSV differs from the blinded export")
    with reference.open(encoding="utf-8", newline="") as file:
        stamps = np.array(
            [
                float(row["time_s"])
                for row in csv.DictReader(file)
                if row["source"] == "airflow"
                and row["value"]
                and np.isfinite(float(row["value"]))
            ]
        )
    result = finalized_events(draft, stamps, max_airflow_gap_s=max_airflow_gap_s)
    with destination.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    capture = mode.add_parser("record")
    capture.add_argument("marker_log", type=Path)
    capture.add_argument(
        "--guide-remount",
        action="store_true",
        help="prompt for the same-site remount comparison",
    )
    draft = mode.add_parser("draft")
    draft.add_argument("xdf", type=Path)
    draft.add_argument("marker_source_id")
    draft.add_argument("review_directory", type=Path)
    draft.add_argument("--clock-tolerance-s", required=True, type=float)
    draft.add_argument("--airflow-source-id")
    draft.add_argument("--airflow-channel")
    draft.add_argument(
        "--posture-source-id", help="independent orientation source in the XDF"
    )
    finish = mode.add_parser("finalize")
    finish.add_argument("review_directory", type=Path)
    finish.add_argument("events", type=Path)
    finish.add_argument(
        "--max-airflow-gap-s",
        type=float,
        help="Qualified gap limit for an airflow-verified hold",
    )
    args = parser.parse_args()
    try:
        if args.mode == "record":
            record(
                args.marker_log,
                guidance=remount_guidance() if args.guide_remount else None,
            )
        elif args.mode == "draft":
            if not np.isfinite(args.clock_tolerance_s) or args.clock_tolerance_s <= 0:
                raise ValueError("The clock tolerance must be positive and finite")
            if bool(args.airflow_source_id) != bool(args.airflow_channel):
                raise ValueError("Provide the airflow source ID and channel together")
            draft_review(
                args.xdf,
                args.marker_source_id,
                args.review_directory,
                args.clock_tolerance_s,
                args.airflow_source_id,
                args.airflow_channel,
                posture_id=args.posture_source_id,
            )
        else:
            finalize(
                args.review_directory,
                args.events,
                max_airflow_gap_s=args.max_airflow_gap_s,
            )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
