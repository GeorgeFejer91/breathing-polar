"""Timed two-breath calibration and 10 Hz Polar Stream Mini OSC readout."""

import csv
import json
import time
from contextlib import nullcontext

import numpy as np
from polar_packet_readout import AVERAGE_S, MAX_AGE_S, PacketCadence
from polar_pose_step import (
    POSE_MIDPOINT_LEVEL,
    POSE_MIDPOINT_MODE,
    POSE_STEP_LEVEL,
    POSE_STEP_MODE,
    POSE_STEP_MODES,
    POSE_STEP_SIDE,
    PoseStepCalibration,
    pose_midpoint_setup,
)
from polar_posture_correction import POSTURE_CHANNELS, POSTURE_MODE, PostureCorrection
from polar_rest_adjustment import (
    REST_GAIN_LEVELS,
    REST_GAIN_MODES,
    REST_SECONDS,
    RestGainAdjustment,
)
from polar_rest_operator import OperatorRests, listen_for_rests
from polar_stage_centers import (
    HOLD_RADIUS,
    HOLD_STABLE_LEVELS,
    NORMAL_LEVELS,
    PAUSE_LEVELS,
    STAGE_LEVELS,
    components,
    limit_timing_to_packet,
    packet_static_level,
)
from polar_vibration import VIBRATION_CHANNEL, VibrationCorrection

TWO_BREATH_LEVELS = ("polar_repeat_setup", "polar_repeat_setup_gain")
MATCHED_LEVELS = ("polar_repeat_setup_gain", "polar_projection_matched")
VIBRATION_LEVELS = (*REST_GAIN_LEVELS, VIBRATION_CHANNEL)
POSTURE_CORRECTION_LEVELS = (*VIBRATION_LEVELS, *POSTURE_CHANNELS)
POSE_STEP_LEVELS = (*VIBRATION_LEVELS, POSE_STEP_LEVEL, POSE_STEP_SIDE)
POSE_MIDPOINT_LEVELS = (*POSE_STEP_LEVELS, POSE_MIDPOINT_LEVEL)
TWO_BREATH_MODES = {
    "two_breath": TWO_BREATH_LEVELS,
    "projection_matched": MATCHED_LEVELS,
    "stage_centers": STAGE_LEVELS,
    "pause_augmented": PAUSE_LEVELS,
    "normal_midpoint": NORMAL_LEVELS,
    "hold_stable": HOLD_STABLE_LEVELS,
    "rest_gain": REST_GAIN_LEVELS,
    "vibration": VIBRATION_LEVELS,
    POSTURE_MODE: POSTURE_CORRECTION_LEVELS,
    POSE_STEP_MODE: POSE_STEP_LEVELS,
    POSE_MIDPOINT_MODE: POSE_MIDPOINT_LEVELS,
}
HZ = 10
PERIOD_S = 1 / HZ
RANGE_S = 30
REST_S = 180
CUE_S = 20
NORMAL_WARMUP_S = 6
CUES = (
    (0, "Paced setup started: inhale from middle."),
    (2.5, "Exhale from high."),
    (7.5, "Inhale from low."),
    (12.5, "Exhale from high."),
    (17.5, "Inhale from low."),
)


class PacketInput:
    """Reduce only complete, cadence-confirmed packets available at their local receipt."""

    def __init__(self, sample_rate, log, *, vibration=False):
        self.window = max(1, round(AVERAGE_S * sample_rate))
        self.cadence = PacketCadence(sample_rate)
        self.recent = np.empty((0, 3))
        self.xyz = self.received = None
        self.log = log
        self.vibration = VibrationCorrection() if vibration else None

    def observe(self, packet):
        status = self.cadence.check(packet)
        if status == "unconfirmed":
            self.recent = np.empty((0, 3))
            self.xyz = self.received = None
            if self.vibration is not None:
                self.vibration.clear_packets()
        elif status == "confirmed":
            self.recent = np.concatenate((self.recent, packet.xyz_mg))[-self.window :]
            self.received = packet.received_s
            self.xyz = (
                self.recent.mean(axis=0) / 1000
                if len(self.recent) == self.window
                else None
            )
            if self.vibration is not None:
                self.vibration.observe(packet)
        xyz = (
            self.xyz if status == "confirmed" and self.xyz is not None else ("", "", "")
        )
        self.log.writerow(
            (packet.received_s, packet.sensor_ns, len(packet.xyz_mg), status, *xyz)
        )
        return status

    def current(self, now):
        if (
            self.received is None
            or not 0 <= now - self.received <= MAX_AGE_S - self.cadence.excess_delay
        ):
            return None
        return self.xyz


def begin_capture(inlet, source, clock):
    inlet.flush()
    waiting = clock()
    while (
        source.received is None
        or source.received <= waiting
        or source.current(clock()) is None
    ):
        for packet in inlet.pull_packets(timeout=0.05):
            source.observe(packet)
        if clock() - waiting > 5:
            raise ValueError(
                "No fresh cadence-confirmed OSC packets to begin the setup capture"
            )
    return clock()


def collect_setup_ticks(
    inlet, source, clock, start, cue_start, transitions, announcements, tick_count,
    *,
    spectral_ticks=None,
):
    """Mark cues as they happen, then sample only packets that had arrived at each scheduled tick."""
    stop = cue_start + transitions[-1][0]
    receipts, xyz, delays = (
        [source.received],
        [source.xyz.copy()],
        [source.cadence.excess_delay],
    )
    snapshots = [source.vibration.snapshot()] if spectral_ticks is not None else None
    for offset, message in transitions:
        deadline = cue_start + offset
        now = clock()
        while now < deadline:
            for packet in inlet.pull_packets(timeout=min(0.05, deadline - now)):
                status = source.observe(packet)
                if packet.received_s >= stop:
                    continue
                if status == "unconfirmed":
                    raise ValueError("Lost packet cadence during Polar setup")
                if status == "confirmed" and source.xyz is not None:
                    receipts.append(packet.received_s)
                    xyz.append(source.xyz.copy())
                    delays.append(source.cadence.excess_delay)
                    if snapshots is not None:
                        snapshots.append(source.vibration.snapshot())
            now = clock()
            if source.current(now) is None:
                raise ValueError("Stale Polar packet during setup")
        if now - deadline >= PERIOD_S:
            raise ValueError("A paced cue missed its scheduled inference tick")
        print(message, flush=True)
        announcements.append(
            {"cue": message, "scheduled_lsl_s": deadline, "announced_lsl_s": now}
        )
    ticks = start + np.arange(tick_count) / HZ
    receipts, xyz = np.asarray(receipts), np.asarray(xyz)
    idx = np.searchsorted(receipts, ticks, side="right") - 1
    if np.any(idx < 0) or np.any(
        ticks - receipts[idx] + np.asarray(delays)[idx] > MAX_AGE_S
    ):
        raise ValueError(
            "A setup inference tick lacked a fresh, completed Polar packet"
        )
    if snapshots is not None:
        spectral_ticks.extend(np.asarray(snapshots)[idx])
    return ticks, receipts, xyz, idx


def capture_setup(
    inlet,
    source,
    clock,
    windows,
    announcements,
    *,
    projection_matched=False,
    rest_adjusted=False,
    pause_augmented=False,
    normal_midpoint=False,
    pose_rest=None,
):
    """Run cues on the acquisition clock and reconstruct setup ticks from actual arrivals."""
    from polar_repeat_setup import STRONG, RepeatSetupTracker

    pause_augmented = pause_augmented or normal_midpoint
    rest_adjusted = rest_adjusted or pause_augmented
    input(
        "Press Enter to begin 30 seconds of unpaced Polar range setup. "
        "Breathe through your comfortable range at your own pace. "
        + (
            "Next, breathe comfortably for three minutes without a cue. "
            if rest_adjusted
            else ""
        )
        + "Then follow two paced breaths, starting at middle level. "
    )
    start = begin_capture(inlet, source, clock)
    range_end = start + RANGE_S
    cue_start = range_end + (REST_S if rest_adjusted else 0)
    stop = cue_start + CUE_S
    windows.update(uncued_range=(start, range_end), paced_setup=(cue_start, stop))
    transitions = [*CUES, (CUE_S, "Paced setup complete.")]
    if rest_adjusted:
        windows["uncued_rest"] = (range_end, cue_start)
        transitions.insert(
            0,
            (
                -REST_S,
                "Rest setup started. Breathe comfortably without a cue for 180 seconds.",
            ),
        )
    print("Range setup started.", flush=True)
    tick_count = (RANGE_S + (REST_S if rest_adjusted else 0) + CUE_S) * HZ
    ticks, receipts, xyz, idx = collect_setup_ticks(
        inlet, source, clock, start, cue_start, transitions, announcements, tick_count
    )
    if rest_adjusted:
        from polar_stage_centers import (
            NormalCenterTracker,
            PauseSetupTracker,
            StageCenterTracker,
        )

        tracker_class = PauseSetupTracker if pause_augmented else StageCenterTracker
        if normal_midpoint:
            tracker_class = NormalCenterTracker
        tracker = tracker_class.fit(
            receipts,
            xyz,
            xyz[idx[: RANGE_S * HZ]],
            ticks,
            windows["uncued_rest"],
            cue_start,
        )
        if tracker.gain is None or not np.isfinite(tracker.gain) or tracker.gain <= 0:
            raise ValueError(
                "The paced setup did not resolve a positive rest-adjusted gain"
            )
        if pose_rest is not None:
            points, _ = components(tracker, receipts, xyz, ticks)
            take = slice(RANGE_S * HZ, (RANGE_S + REST_S) * HZ)
            rest_height = (points[take] @ tracker.direction) * tracker.pause_gain
            pose_rest.extend((rest_height, xyz[idx[take]]))
        return tracker, ticks[-1]
    tracker = RepeatSetupTracker.fit(
        receipts,
        xyz,
        xyz[idx[: RANGE_S * HZ]],
        ticks,
        cue_start,
        projection_matched=projection_matched,
    )
    gain = tracker.weights[STRONG + " cue gain"]
    if gain is None or not np.isfinite(gain) or gain <= 0:
        raise ValueError("The paced setup did not resolve a positive cue gain")
    if projection_matched:
        gain = tracker.projection_matched_parameters()["gain"]
        if gain is None or not np.isfinite(gain) or gain <= 0:
            raise ValueError(
                "The paced setup did not resolve a positive projection-matched gain"
            )
    return tracker, ticks[-1]


def capture_normal_midpoint(
    inlet, source, tracker, clock, previous, windows, announcements
):
    """Freeze a single height shift either from the original breaths or a designated normal-depth pair."""
    choice = (
        input(
            "If the original paced breaths were at normal depth, type same. "
            "Otherwise settle into the tracking posture and press Enter for two normal-depth breaths. "
        )
        .strip()
        .lower()
    )
    if choice == "same":
        windows["normal_paced_setup"] = windows["paced_setup"]
        tracker.normal_shift = 0.0
        return previous
    if choice:
        raise ValueError(
            "Expected Enter for a second setup or 'same' for the original breaths"
        )
    from polar_setup_tempo import normal_center_shift

    start = begin_capture(inlet, source, clock)
    cue_start = start + NORMAL_WARMUP_S
    windows["normal_paced_setup"] = (cue_start, cue_start + CUE_S)
    print("Normal setup starting. Breathe comfortably until the cue.", flush=True)
    transitions = [*CUES, (CUE_S, "Normal-depth setup complete.")]
    ticks, _, xyz, idx = collect_setup_ticks(
        inlet,
        source,
        clock,
        start,
        cue_start,
        transitions,
        announcements,
        (NORMAL_WARMUP_S + CUE_S) * HZ,
    )
    # Operator-controlled waiting is outside the continuous capture. Rebuild the
    # short history before the first normal breath using its actual preceding packets.
    tracker.step(None)
    parent = np.array([tracker.step(row)[0] for row in xyz[idx]])
    normal_ticks = ticks[NORMAL_WARMUP_S * HZ :]
    cue = 0.25 * np.sin(0.2 * np.pi * (normal_ticks - cue_start))
    tracker.normal_shift = normal_center_shift(parent[NORMAL_WARMUP_S * HZ :], cue)
    return ticks[-1]


def capture_rest_gain(inlet, source, tracker, clock, windows, announcements, *,
                      posture=None, pose_rest=None, center_pose=False):
    """Freeze first the resting reference, then the gain of two additional normal breaths."""
    adjustment = RestGainAdjustment()
    pose = None
    midpoint = None
    captures = (
        ("first_rest", REST_SECONDS, "Press Enter to mark the first 10-second resting level. ",
         [(0, "Reference rest started."), (REST_SECONDS, "Reference rest complete.")]),
        ("gain_setup", CUE_S, "Press Enter to start two more normal-depth breaths for gain setup. ",
         [(0, "Gain setup started: inhale from middle."), *CUES[1:], (CUE_S, "Gain setup complete.")]),
    )
    for label, duration, prompt, transitions in captures:
        input(prompt)
        start = begin_capture(inlet, source, clock)
        begin = start + NORMAL_WARMUP_S
        windows[label] = (begin, begin + duration)
        print("Breathe comfortably during six seconds of sensor warm-up.", flush=True)
        spectral_ticks = (
            [] if label == "gain_setup" and source.vibration is not None else None
        )
        ticks, receipts, xyz, idx = collect_setup_ticks(
            inlet, source, clock, start, begin, transitions, announcements,
            (NORMAL_WARMUP_S + duration) * HZ,
            spectral_ticks=spectral_ticks,
        )
        tracker.step(None)
        parent = np.array([tracker.step(row)[1] for row in xyz[idx]])
        ticks, parent = ticks[-duration * HZ:], parent[-duration * HZ:]
        if label == "first_rest":
            adjustment.begin_rest(begin)
            adjustment.finish_rest(ticks, parent, clock())
            if pose_rest is not None:
                first_xyz = xyz[idx[-duration * HZ:]]
        else:
            gain = adjustment.fit_gain(ticks, parent, begin)
            if spectral_ticks is not None:
                source.vibration.fit(spectral_ticks[-duration * HZ:], parent)
            if posture is not None:
                posture.fit(xyz[idx], gain * parent, tracker.tangent @ tracker.direction)
            if pose_rest is not None:
                take = (receipts >= begin) & (receipts < begin + duration)
                pose = PoseStepCalibration.fit(tracker, *pose_rest, xyz[take], first_xyz, gain)
            if center_pose:
                first = adjustment.parameters()["first_rest"]["median"]
                midpoint = pose_midpoint_setup(parent, first, gain)
    return adjustment, ticks[-1], pose, midpoint


def emit(levels, chosen, receipt, inference, outlet, peer, clock, writer, *, partial=False):
    missing = float("nan")
    if levels is None:
        levels = (missing, missing)
    elif partial:
        levels = tuple(v if v is not None and np.isfinite(v) else missing for v in levels)
    elif any(v is None or not np.isfinite(v) for v in levels):
        levels = (missing,) * len(levels)
    value = levels[chosen]
    timestamp = clock()
    local_proxy = missing if receipt is None else receipt
    outlet.push_sample(
        [value, local_proxy, local_proxy, inference], timestamp=timestamp
    )
    peer.push_sample(list(levels), timestamp=timestamp)
    writer.writerow((timestamp, "polar", value if np.isfinite(value) else "", ""))


def track(
    inlet,
    source,
    tracker,
    previous,
    chosen,
    outlet,
    peer,
    clock,
    writer,
    duration,
    *,
    sleep=time.sleep,
    projection_matched=False,
    hold_stable=False,
    operator_rests=None,
    vibration_gain=None,
    posture=None,
    pose=None,
    midpoint_shift=None,
):
    """Emit once per scheduled tick. A missed tick breaks the estimator's finite history."""
    start = clock()
    deadline = max(start, previous + PERIOD_S)
    while duration is None or deadline < start + duration:
        sleep(max(0, deadline - clock()))
        if duration is not None and clock() >= start + duration:
            break
        lost = False
        for packet in inlet.pull_packets():
            if source.observe(packet) == "unconfirmed":
                lost = True
        inference = clock()
        # A long scheduler pause must not compress old taps into a new output.
        skipped = inference - previous >= 2 * PERIOD_S
        reading = None if skipped or lost else source.current(inference)
        levels = tracker.step(reading)
        if projection_matched:
            levels = (levels[1], tracker.projection_matched_level())
        elif hold_stable:
            normal = levels[1]
            levels = (normal, limit_timing_to_packet(normal, packet_static_level(tracker, reading)))
        elif operator_rests is not None:
            normal = levels[1]
            sideways = pose.sideways(reading) if pose is not None else None
            levels = operator_rests.step(normal, inference, sideways=sideways)
            if vibration_gain is not None:
                delta = source.vibration.correction()
                corrected = levels[1] + vibration_gain * delta
                levels = (*levels, corrected)
                if posture is not None:
                    offset = posture.step(reading, vibration_gain * (normal + delta))
                    levels = (*levels, corrected - 0.5 * offset, corrected - offset)
                if pose is not None:
                    stepped = pose.detector.step(inference, sideways, corrected)
                    levels = (*levels, stepped, sideways)
                    if midpoint_shift is not None:
                        levels = (*levels, stepped + midpoint_shift)
        emit(levels, chosen, source.received, inference, outlet, peer, clock, writer, partial=operator_rests is not None)
        previous = inference
        # Never backdate a sample or emit bursts to catch up with the old schedule.
        deadline = inference + PERIOD_S


def run_two_breath(
    args, inlet, outlet, peer, clock, capture_anchor, comparison_id, *, raw_osc_id=None
):
    from polar_repeat_setup import MATCHED_TIMING, PRIMARY, STRONG

    path = args.csv
    windows, announcements = {}, []
    mode = args.comparison_mode
    labels = TWO_BREATH_MODES[mode]
    matched = mode == "projection_matched"
    hold_stable = mode == "hold_stable"
    rest_gain = mode in REST_GAIN_MODES
    posture = PostureCorrection() if mode == POSTURE_MODE else None
    pose_rest = [] if mode in POSE_STEP_MODES else None
    pose = None
    midpoint = None
    vibration = mode in ("vibration", POSTURE_MODE, *POSE_STEP_MODES)
    normal_midpoint = mode == "normal_midpoint" or hold_stable or rest_gain
    pause_augmented = mode == "pause_augmented" or normal_midpoint
    rest_adjusted = mode == "stage_centers" or pause_augmented
    second_by_default = ("projection_matched", "pause_augmented", "normal_midpoint", "vibration", POSTURE_MODE)
    default = POSE_MIDPOINT_LEVEL if mode == POSE_MIDPOINT_MODE else labels[1 if mode in second_by_default else 0]
    active = default if args.feedback_mapping == "setup-choice" else args.feedback_mapping
    chosen = labels.index(active)
    packet_path = path.with_suffix(".packets.csv")
    setup_path = path.with_suffix(".setup.json")
    rests_path = path.with_suffix(".rests.jsonl")
    with (
        path.open("x", newline="", encoding="utf-8", buffering=1) as values,
        packet_path.open("x", newline="", encoding="utf-8", buffering=1) as packets,
        (rests_path.open("x", encoding="utf-8", buffering=1) if rest_gain else nullcontext()) as rest_log,
    ):
        writer, packet_log = csv.writer(values), csv.writer(packets)
        writer.writerow(("time_s", "source", "level", "clipped"))
        packet_log.writerow(
            (
                "receipt_lsl_s",
                "device_endpoint_ns",
                "sample_count",
                "cadence",
                "x_g",
                "y_g",
                "z_g",
            )
        )
        source = PacketInput(args.osc_acc_rate, packet_log, vibration=vibration)
        summary = {
            "transport": "Polar Stream Mini raw ACC OSC on loopback",
            "udp_port": args.osc_port,
            "feedback_mapping": active,
            "comparison_channels": list(labels),
            "packet_log": packet_path.name,
            "max_age_s": MAX_AGE_S,
            "output_hz": HZ,
            "trailing_average_s": AVERAGE_S,
            "sample_time_s": "local OSC receipt time proxy; device endpoint in packet log",
            "anchor_use": "offline reference scaling and independent Polar ordering check only",
            "cue_transitions": announcements,
        }
        if rest_adjusted:
            summary["setup_duration_s"] = {
                "uncued_range": RANGE_S,
                "uncued_rest": REST_S,
                "paced_setup": CUE_S,
            }
            paced_midpoint = "mean of paced cycle P10/P90 midpoints"
            summary["midpoint_rules"] = dict(
                zip(
                    labels[:2],
                    (
                        paced_midpoint if pause_augmented else "range P05/P95 midpoint",
                        paced_midpoint,
                    ),
                    strict=True,
                )
            )
        if normal_midpoint:
            summary["midpoint_rules"][labels[1]] = (
                "mean of the two designated normal-depth cycle P10/P90 midpoints"
            )
        if hold_stable:
            summary["midpoint_rules"][labels[0]] = summary["midpoint_rules"][labels[1]]
            summary["static_level_radius_setup_spans"] = HOLD_RADIUS
        if rest_gain:
            summary["rest_actions"] = rests_path.name
            summary["midpoint_rules"][labels[0]] = summary["midpoint_rules"][labels[1]]
            summary["midpoint_rules"][labels[1]] = "first marked resting level, with explicit ten-second recentering"
        if vibration:
            for label in labels[2:]:
                summary["midpoint_rules"][label] = summary["midpoint_rules"][labels[1]]
        meta = {
            "axis_stream": args.osc_acc_address,
            "sample_rate_hz": args.osc_acc_rate,
            "windows_lsl_s": windows,
            "comparison_source_id": comparison_id,
            f"{mode}_check": summary,
        }
        if raw_osc_id is not None:
            meta["raw_osc_source_id"] = raw_osc_id
        marked_levels = []
        try:
            for label in ("low", "middle", "high"):
                input(f"At the comfortable {label} chest level, press Enter to sample.")
                rows_mg, windows[label] = capture_anchor(
                    inlet, clock, args.anchor_s, contiguous=True
                )
                marked_levels.append(np.asarray(rows_mg, dtype=float) / 1000)
            tracker, previous = capture_setup(
                inlet,
                source,
                clock,
                windows,
                announcements,
                projection_matched=matched,
                rest_adjusted=rest_adjusted,
                pause_augmented=pause_augmented,
                normal_midpoint=normal_midpoint,
                **({"pose_rest": pose_rest} if pose_rest is not None else {}),
            )
            if normal_midpoint:
                previous = capture_normal_midpoint(
                    inlet, source, tracker, clock, previous, windows, announcements
                )
                summary["normal_uses_original_breaths"] = (
                    windows["normal_paced_setup"] == windows["paced_setup"]
                )
                summary["setup_duration_s"]["normal_paced_setup"] = CUE_S
            if rest_gain:
                adjustment, previous, pose, midpoint = capture_rest_gain(
                    inlet, source, tracker, clock, windows, announcements,
                    posture=posture, pose_rest=pose_rest,
                    center_pose=mode == POSE_MIDPOINT_MODE,
                )
                summary["adjustment"] = adjustment.parameters()
                summary["setup_duration_s"].update(first_rest=REST_SECONDS, gain_setup=CUE_S)
            if vibration:
                summary["vibration_correction"] = source.vibration.parameters()
            if posture is not None:
                summary["posture_correction"] = posture.parameters()
            if pose is not None:
                summary["pose_step"] = pose.parameters()
            if midpoint is not None:
                summary["pose_midpoint"] = midpoint
                summary["midpoint_rules"][POSE_MIDPOINT_LEVEL] = "fixed shift from the two completed Polar gain breaths"
        except (ValueError, SystemExit, OSError, EOFError) as exc:
            emit(
                (np.nan,) * len(labels), chosen, None, clock(), outlet, peer, clock, writer
            )
            meta.update(status="setup_failed", reason=str(exc))
            with setup_path.open("x", encoding="utf-8") as file:
                json.dump(meta, file, indent=2, allow_nan=False)
            raise SystemExit(f"Two-breath setup failed. {exc}") from exc
        summary["parameters"] = tracker.parameters()
        if matched:
            summary["projection_matched_parameters"] = (
                tracker.projection_matched_parameters()
            )
        ordering = tracker.check_marked_levels(marked_levels)
        if hold_stable:
            # At a steady marked posture both outputs have the parent's static value.
            ordering[labels[1]] = ordering[labels[0]]
        if rest_gain:
            normal_marks = ordering[labels[0]]
            gain = summary["adjustment"]["gain"]
            ordering[labels[1]] = {
                "levels": {k: adjustment.levels(v, clock())[1] if v is not None else None
                           for k, v in normal_marks["levels"].items()},
                "steps": {k: gain * v if v is not None else None for k, v in normal_marks["steps"].items()},
                "ordering": normal_marks["ordering"],
            }
        if vibration:
            for label in labels[2:]:
                ordering[label] = {
                    "levels": None,
                    "steps": None,
                    "ordering": "unmeasured during the pre-fit anchors",
                }
        anchor_keys = (
            labels
            if rest_adjusted
            else (
                (STRONG + " cue anchors", MATCHED_TIMING)
                if matched
                else (PRIMARY, STRONG + " cue anchors")
            )
        )
        summary["marked_level_check"] = {
            label: ordering[key] for label, key in zip(labels, anchor_keys, strict=True)
        }
        meta["status"] = "tracking"
        with setup_path.open("x", encoding="utf-8") as file:
            json.dump(meta, file, indent=2, allow_nan=False)
        print(f"Selected feedback mapping {active}.", flush=True)
        print(
            f"Marked low/middle/high Polar order for {active}: "
            f"{summary['marked_level_check'][active]['ordering']}.",
            flush=True,
        )
        operator = None
        if rest_gain:
            operator = OperatorRests(
                adjustment, listen_for_rests(clock), rest_log,
                pose=pose.detector if pose is not None else None,
            )
            print("Type rest and press Enter to mark the next ten seconds. The adjusted reading is blank during the mark.", flush=True)
        print("Tracking. Press Ctrl+C to finish.", flush=True)
        track(
            inlet,
            source,
            tracker,
            previous,
            chosen,
            outlet,
            peer,
            clock,
            writer,
            args.duration_s,
            projection_matched=matched,
            hold_stable=hold_stable,
            operator_rests=operator,
            vibration_gain=summary["adjustment"]["gain"] if vibration else None,
            posture=posture,
            pose=pose,
            midpoint_shift=None if midpoint is None else midpoint["shift"],
        )
