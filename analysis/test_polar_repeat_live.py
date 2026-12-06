import csv
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from queue import SimpleQueue
from unittest.mock import Mock, patch

import numpy as np
from polar_packet_readout import Packet
from polar_pose_step import (
    POSE_MIDPOINT_LEVEL,
    POSE_MIDPOINT_MODE,
    POSE_STEP_LEVEL,
    POSE_STEP_MODE,
    POSE_STEP_MODES,
    POSE_STEP_SIDE,
    ConfirmedPoseStep,
)
from polar_repeat_live import (
    CUES,
    HOLD_STABLE_LEVELS,
    MATCHED_LEVELS,
    NORMAL_LEVELS,
    PAUSE_LEVELS,
    POSE_MIDPOINT_LEVELS,
    POSE_STEP_LEVELS,
    POSTURE_CORRECTION_LEVELS,
    REST_GAIN_LEVELS,
    STAGE_LEVELS,
    VIBRATION_LEVELS,
    PacketInput,
    capture_setup,
    emit,
    run_two_breath,
    track,
)
from polar_rest_adjustment import RestGainAdjustment
from polar_rest_operator import OperatorRests, listen_for_rests
from polar_voluntary_tracker import arguments


class SimulatedMini:
    """A virtual receipt clock with one completed 36-sample OSC packet per 360 ms."""

    def __init__(self, windows):
        self.windows = windows
        self.now = 180.0
        self.start = self.now
        self.count = 0
        self.add_vibration = False

    def clock(self):
        return self.now

    def flush(self):
        pass

    def pull_packets(self, timeout=0):
        end = self.now + timeout
        out = []
        while self.start + 0.36 * (self.count + 1) <= end:
            self.count += 1
            stamp = self.start + self.count * 0.36
            cue = self.windows.get("paced_setup", (stamp + 100,))[0]
            angle = (
                0.13 * np.sin(0.7 * stamp)
                if stamp < cue
                else 0.07 * np.sin(2 * np.pi * (stamp - cue) / 10)
            )
            if "normal_paced_setup" in self.windows:
                normal_start = self.windows["normal_paced_setup"][0]
                angle = 0.035 + 0.07 * np.sin(2 * np.pi * (stamp - normal_start) / 10)
            if "gain_setup" in self.windows:
                gain_start = self.windows["gain_setup"][0]
                angle = 0.07 + 0.06 * np.sin(2 * np.pi * (stamp - gain_start) / 10)
            xyz = np.array([np.sin(angle), 0.002 * np.cos(stamp), np.cos(angle)])
            rows = np.tile(xyz * 1000, (36, 1))
            if self.add_vibration:
                flutter = np.sin(np.arange(36) * 2 * np.pi * 15 / 100)
                rows += flutter[:, None] * (np.array([4.0, 3.0, 2.0]) + [20 * angle, np.sin(stamp), 0])
            out.append(
                Packet(int(self.count * 360000000), stamp, rows)
            )
        self.now = end
        return out


class RepeatLiveTests(unittest.TestCase):
    def test_operator_stream_only_accepts_a_complete_rest_command(self):
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb") as reader, os.fdopen(write_fd, "wb", buffering=0) as writer:
            with patch("polar_rest_operator.sys.stdin", reader):
                commands = listen_for_rests(lambda: 42.5)
            writer.write(b"ignore\nres")
            self.assertTrue(commands.empty())
            writer.write(b"t\n")
            self.assertEqual(commands.get(timeout=2), 42.5)
            self.assertTrue(commands.empty())

    def test_rest_adjusted_acquisition_records_windows_origins_and_emits_chosen_peer(
        self,
    ):
        cases = (
            ("--rest-adjusted-setup", "stage_centers", STAGE_LEVELS, 0, "setup-choice"),
            ("--rest-adjusted-setup", "stage_centers", STAGE_LEVELS, 1, STAGE_LEVELS[1]),
            ("--pause-augmented-setup", "pause_augmented", PAUSE_LEVELS, 1, "setup-choice"),
            ("--pause-augmented-setup", "pause_augmented", PAUSE_LEVELS, 0, PAUSE_LEVELS[0]),
            ("--normal-midpoint-setup", "normal_midpoint", NORMAL_LEVELS, 1, "setup-choice"),
            ("--normal-midpoint-setup", "normal_midpoint", NORMAL_LEVELS, 0, NORMAL_LEVELS[0]),
            ("--hold-stable-setup", "hold_stable", HOLD_STABLE_LEVELS, 0, "setup-choice"),
            ("--hold-stable-setup", "hold_stable", HOLD_STABLE_LEVELS, 1, HOLD_STABLE_LEVELS[1]),
            ("--rest-gain-setup", "rest_gain", REST_GAIN_LEVELS, 0, "setup-choice"),
            ("--rest-gain-setup", "rest_gain", REST_GAIN_LEVELS, 1, REST_GAIN_LEVELS[1]),
            ("--vibration-setup", "vibration", VIBRATION_LEVELS, 2, VIBRATION_LEVELS[2]),
            ("--posture-correction-setup", "posture_correction", POSTURE_CORRECTION_LEVELS, 3, "polar_posture_half"),
            ("--posture-correction-setup", "posture_correction", POSTURE_CORRECTION_LEVELS, 4, "polar_posture_full"),
            ("--pose-step-setup", POSE_STEP_MODE, POSE_STEP_LEVELS, 3, POSE_STEP_LEVEL),
            ("--pose-midpoint-setup", POSE_MIDPOINT_MODE, POSE_MIDPOINT_LEVELS, 5, POSE_MIDPOINT_LEVEL),
        )
        for flag, mode, labels, chosen, request in cases:
            with self.subTest(mode=mode, mapping=request), tempfile.TemporaryDirectory() as folder:
                args = arguments(
                    [
                        "--osc-acc-address",
                        "/H10_ACC",
                        "--osc-acc-rate",
                        "100",
                        flag,
                        "--csv",
                        str(Path(folder) / "run.csv"),
                        "--feedback-mapping",
                        request,
                        "--duration-s",
                        "0.5",
                    ]
                )
                feed = SimulatedMini({})
                feed.add_vibration = mode in ("vibration", "posture_correction", *POSE_STEP_MODES)
                primary, peer = Mock(), Mock()

                def setup(inlet, source, clock, windows, cues, **options):
                    inlet.windows = windows
                    return capture_setup(inlet, source, clock, windows, cues, **options)

                def drive(inlet, *a, **kw):
                    return track(
                        inlet,
                        *a,
                        sleep=lambda dt: setattr(inlet, "now", inlet.now + dt),
                        **kw,
                    )

                same_normal = labels in (NORMAL_LEVELS, HOLD_STABLE_LEVELS, REST_GAIN_LEVELS) and chosen == 0
                with (
                    patch("builtins.input", side_effect=lambda prompt, same=same_normal: "same" if same and prompt.startswith("If the original") else ""),
                    patch("polar_repeat_live.listen_for_rests", return_value=SimpleQueue()),
                    redirect_stdout(io.StringIO()),
                    patch("polar_repeat_live.capture_setup", side_effect=setup),
                    patch("polar_repeat_live.track", side_effect=drive),
                ):
                    run_two_breath(
                        args,
                        feed,
                        primary,
                        peer,
                        feed.clock,
                        lambda *a, **kw: ([[0, 0, 1000]], (1, 2)),
                        "stage-comparison",
                    )
                meta = json.loads(args.csv.with_suffix(".setup.json").read_bytes())
                w = meta["windows_lsl_s"]
                self.assertEqual(w["uncued_range"][1], w["uncued_rest"][0])
                self.assertEqual(w["uncued_rest"][1], w["paced_setup"][0])
                np.testing.assert_allclose(
                    [
                        np.ptp(w[name])
                        for name in ("uncued_range", "uncued_rest", "paced_setup")
                    ],
                    [30, 180, 20],
                )
                details = meta[f"{mode}_check"]
                self.assertEqual(details["feedback_mapping"], labels[chosen])
                self.assertEqual(details["comparison_channels"], list(labels))
                self.assertEqual(set(details["marked_level_check"]), set(labels))
                self.assertGreater(details["parameters"]["gain"], 0)
                self.assertEqual(len(details["parameters"]["coefficients"]), 10)
                if labels == PAUSE_LEVELS:
                    self.assertGreater(details["parameters"]["pause_gain"], 0)
                    self.assertEqual(len(details["parameters"]["pause_coefficients"]), 10)
                    self.assertEqual(details["midpoint_rules"][labels[0]], details["midpoint_rules"][labels[1]])
                normal_modes = (NORMAL_LEVELS, HOLD_STABLE_LEVELS, REST_GAIN_LEVELS, VIBRATION_LEVELS, POSTURE_CORRECTION_LEVELS, POSE_STEP_LEVELS, POSE_MIDPOINT_LEVELS)
                recenter = mode in ("rest_gain", "vibration", "posture_correction", *POSE_STEP_MODES)
                new_pair = labels in normal_modes and chosen > 0
                if labels in normal_modes:
                    self.assertEqual(w["normal_paced_setup"] == w["paced_setup"], not new_pair)
                    self.assertEqual(details["normal_uses_original_breaths"], not new_pair)
                    self.assertAlmostEqual(np.ptp(w["normal_paced_setup"]), 20)
                    shift = details["parameters"]["normal_output_shift"]
                    if new_pair:
                        self.assertGreater(abs(shift), 0.01)
                    else:
                        self.assertEqual(shift, 0)
                if labels == HOLD_STABLE_LEVELS:
                    self.assertEqual(details["static_level_radius_setup_spans"], 0.05)
                    self.assertEqual(details["marked_level_check"][labels[0]], details["marked_level_check"][labels[1]])
                    self.assertEqual(details["midpoint_rules"][labels[0]], details["midpoint_rules"][labels[1]])
                if recenter:
                    adjust = details["adjustment"]
                    self.assertLess(w["normal_paced_setup"][1], w["first_rest"][0])
                    self.assertLess(w["first_rest"][1], w["gain_setup"][0])
                    self.assertAlmostEqual(np.ptp(w["gain_setup"]), 20)
                    self.assertEqual(adjust["first_rest"], adjust["recent_rest"])
                    self.assertEqual(adjust["gain_setup"], w["gain_setup"])
                    self.assertGreater(adjust["gain"], 0)
                    actions = (args.csv.parent / details["rest_actions"]).read_text()
                    if mode in POSE_STEP_MODES:
                        self.assertEqual(json.loads(actions)["event"], "pose_tracking_started")
                    else:
                        self.assertEqual(actions, "")
                    anchored = details["marked_level_check"][labels[0]]["levels"]
                    for mark, value in details["marked_level_check"][labels[1]]["levels"].items():
                        first = adjust["first_rest"]["median"]
                        self.assertAlmostEqual(value, first + adjust["gain"] * (anchored[mark] - first))
                for transition in details["cue_transitions"]:
                    self.assertAlmostEqual(
                        transition["scheduled_lsl_s"], transition["announced_lsl_s"]
                    )
                extra = len(CUES) + 3 if recenter else 0
                self.assertEqual(len(details["cue_transitions"]), len(CUES) + 2 + (len(CUES) + 1 if new_pair else 0) + extra)
                self.assertGreater(len(peer.push_sample.call_args_list), 0)
                for active, paired in zip(
                    primary.push_sample.call_args_list,
                    peer.push_sample.call_args_list,
                    strict=True,
                ):
                    self.assertEqual(
                        active.kwargs["timestamp"], paired.kwargs["timestamp"]
                    )
                    self.assertEqual(active.args[0][0], paired.args[0][chosen])
                    self.assertTrue(np.isfinite(paired.args[0]).all())
                    if labels == NORMAL_LEVELS:
                        self.assertAlmostEqual(paired.args[0][1] - paired.args[0][0], shift)
                    if recenter:
                        raw, corrected = paired.args[0][:2]
                        self.assertAlmostEqual(corrected, first + adjust["gain"] * (raw - first))
                if feed.add_vibration:
                    model = details["vibration_correction"]
                    self.assertEqual(len(model["coefficients"]), 6)
                    self.assertEqual(model["packet_history"], 5)
                    self.assertEqual(model["setup_tilt_lead_s"], 0.3)
                    waves = np.array([call.args[0] for call in peer.push_sample.call_args_list])
                    self.assertTrue(np.any(abs(waves[:, 2] - waves[:, 1]) > 1e-5))
                    if mode == "posture_correction":
                        self.assertEqual(details["posture_correction"]["model"], "emowear-back-reference-v1")
                        np.testing.assert_allclose(waves[:, 3], (waves[:, 2] + waves[:, 4]) / 2, atol=1e-12)
                        self.assertTrue(np.any(abs(waves[:, 4] - waves[:, 2]) > 1e-5))
                    if mode in POSE_STEP_MODES:
                        self.assertEqual(w[details["pose_step"]["training_window"]], w["uncued_rest"])
                        self.assertEqual(len(details["pose_step"]["side_axis"]), 3)
                        np.testing.assert_array_equal(waves[:, 3], waves[:, 2])
                    if mode == POSE_MIDPOINT_MODE:
                        midpoint = details["pose_midpoint"]
                        self.assertAlmostEqual(midpoint["shift"], 0.5 - np.mean(midpoint["p10_p90"]))
                        np.testing.assert_array_equal(waves[:, 5], waves[:, 3] + midpoint["shift"])

    def test_sideways_audit_channel_cannot_drive_the_display(self):
        argv = ["--pose-step-setup", "--osc-acc-address", "/H10_ACC", "--osc-acc-rate", "100"]
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            arguments([*argv, "--feedback-mapping", POSE_STEP_SIDE])

    def test_operator_rest_rejects_missing_sideways_then_reanchors_on_retry(self):
        state = RestGainAdjustment()
        state.begin_rest(0)
        state.finish_rest(np.arange(100) / 10, np.full(100, 0.5), 10)
        gain_ticks = np.arange(100, 300) / 10
        state.fit_gain(gain_ticks, 0.5 + 0.25 * np.sin(0.2 * np.pi * gain_ticks), 10)
        pose = ConfirmedPoseStep(coupling=0.8)
        pose.reset(0.0)
        commands, log = SimpleQueue(), io.StringIO()
        rests = OperatorRests(state, commands, log, pose=pose)
        with redirect_stdout(io.StringIO()):
            commands.put(31.0)
            for i in range(310, 411):
                result = rests.step(0.5, i / 10, sideways=np.nan if i == 350 else 1.2)
            self.assertTrue(np.isnan(result[1]))
            self.assertEqual(pose.anchor, 0.0)
            commands.put(42.0)
            for i in range(420, 521):
                result = rests.step(0.5, i / 10, sideways=1.2)
            self.assertEqual(result[1], 0.5)
        self.assertEqual(pose.anchor, 1.2)
        events = [json.loads(row) for row in log.getvalue().splitlines()]
        self.assertEqual([row["event"] for row in events], [
            "pose_tracking_started", "started", "rejected", "started", "applied"
        ])
        self.assertEqual(events[-1]["sideways_median"], 1.2)

    def test_operator_rest_blanks_only_adjustment_and_rearms_after_a_rejected_mark(self):
        state = RestGainAdjustment()
        state.begin_rest(0)
        state.finish_rest(np.arange(100) / 10, np.full(100, 0.3), 10)
        phase = np.arange(200) / 10
        state.fit_gain(phase + 20, 0.6 + 0.15 * np.sin(2 * np.pi * phase / 10), 20)
        commands, log = SimpleQueue(), io.StringIO()
        rests = OperatorRests(state, commands, log)
        commands.put(50.001)
        with redirect_stdout(io.StringIO()):
            self.assertTrue(np.isfinite(rests.step(0.7, 50)).all())
            for i in range(100):
                if i == 30:
                    commands.put(53)  # a second Enter during the open mark
                pair = rests.step(np.nan if i == 60 else 0.7, 50.1 + i * 0.1)
                self.assertTrue(np.isnan(pair[1]))
            self.assertTrue(np.isnan(rests.step(0.7, 60.1)[1]))
            self.assertTrue(np.isnan(rests.step(0.7, 62)[1]))
            commands.put(63)
            for i in range(100):
                pair = rests.step(0.8, 63 + i * 0.1)
                self.assertEqual(pair[0], 0.8)
                self.assertTrue(np.isnan(pair[1]))
            # The first eligible readout uses only the preceding 100 captured levels.
            raw, corrected = rests.step(0.9, 73)
            self.assertAlmostEqual(corrected, 0.3 + state.parameters()["gain"] * (raw - .8))
            self.assertEqual(rests.step(0.8, 93), (0.8, 0.3))
        events = [json.loads(row) for row in log.getvalue().splitlines()]
        self.assertEqual([r["event"] for r in events], ["started", "rejected", "started", "applied"])
        self.assertEqual([r["inference_lsl_s"] for r in events], [50.1, 60.1, 63, 73])
        self.assertEqual(events[-1]["rest"]["ticks"], 100)
        self.assertEqual(events[-1]["rest"]["median"], 0.8)
        for selected in (0, 1):
            output, peer = Mock(), Mock()
            emit(pair, selected, 73, 73, output, peer, lambda: 73.01, Mock(), partial=True)
            np.testing.assert_equal(output.push_sample.call_args.args[0][0], pair[selected])
            np.testing.assert_equal(peer.push_sample.call_args.args[0], [0.8, np.nan])
            self.assertEqual(output.push_sample.call_args.kwargs, peer.push_sample.call_args.kwargs)

    def test_failed_vibration_setup_blanks_all_three_channels(self):
        primary, peer = Mock(), Mock()
        emit((np.nan,) * len(VIBRATION_LEVELS), 2, None, 20, primary, peer, lambda: 21, Mock())
        self.assertTrue(np.isnan(primary.push_sample.call_args.args[0][0]))
        np.testing.assert_equal(peer.push_sample.call_args.args[0], [np.nan] * 3)

    def test_lost_packets_during_rest_abort_before_paced_setup(self):
        windows, transitions = {}, []

        class Interrupted(SimulatedMini):
            def pull_packets(self, timeout=0):
                arrivals = super().pull_packets(timeout)
                return (
                    []
                    if "uncued_rest" in windows
                    and self.now >= windows["uncued_rest"][0] + 30
                    else arrivals
                )

        feed = Interrupted(windows)
        with (
            patch("builtins.input", return_value=""),
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ValueError, "Stale Polar packet"),
        ):
            capture_setup(
                feed,
                PacketInput(100, Mock()),
                feed.clock,
                windows,
                transitions,
                rest_adjusted=True,
            )
        self.assertEqual(len(transitions), 1)
        self.assertLess(feed.clock(), windows["paced_setup"][0])

    def test_independent_projection_gain_failure_stops_paced_setup(self):
        from polar_repeat_setup import STRONG

        model = Mock()
        model.weights = {STRONG + " cue gain": 1.0}
        model.projection_matched_parameters.return_value = {"gain": None}
        windows = {}
        feed = SimulatedMini(windows)
        with (
            patch("polar_repeat_setup.RepeatSetupTracker.fit", return_value=model),
            patch("builtins.input", return_value=""),
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ValueError, "positive projection-matched gain"),
        ):
            capture_setup(
                feed,
                PacketInput(100, Mock()),
                feed.clock,
                windows,
                [],
                projection_matched=True,
            )

    def test_projection_matched_captures_two_named_branches_and_shares_missing_ticks(
        self,
    ):
        from polar_repeat_setup import MATCHED_TIMING, STRONG

        with tempfile.TemporaryDirectory() as folder:
            args = arguments(
                [
                    "--osc-acc-address",
                    "/H10_ACC",
                    "--osc-acc-rate",
                    "100",
                    "--projection-matched-timing",
                    "--csv",
                    str(Path(folder) / "session.csv"),
                    "--duration-s",
                    "0.5",
                ]
            )
            self.assertEqual(args.comparison_mode, "projection_matched")
            model = Mock()
            marked = {"levels": {}, "steps": {}, "ordering": "increasing"}
            model.check_marked_levels.return_value = {
                STRONG + " cue anchors": marked,
                MATCHED_TIMING: marked,
            }
            model.parameters.return_value = {}
            model.projection_matched_parameters.return_value = {
                "gain": 1.0,
                "center": 0.1,
            }
            last_seen = []

            def read(xyz):
                last_seen.append(xyz)
                return (0.25, 1.25) if xyz is not None else (np.nan, np.nan)

            model.step.side_effect = read
            model.projection_matched_level.side_effect = lambda: (
                -0.5 if last_seen[-1] is not None else np.nan
            )
            feed = SimulatedMini({})
            peer, main = Mock(), Mock()

            def setup(
                inlet,
                source,
                clock,
                windows,
                announcements,
                *,
                projection_matched,
                rest_adjusted=False,
                pause_augmented=False,
                normal_midpoint=False,
            ):
                self.assertTrue(projection_matched)
                self.assertFalse(rest_adjusted or pause_augmented or normal_midpoint)
                # First tracking tick is missing; the second notification confirms cadence.
                for packet in inlet.pull_packets(timeout=0.36):
                    source.observe(packet)
                return model, clock() - 0.1

            def drive(*a, **kw):
                return track(
                    *a, sleep=lambda dt: setattr(feed, "now", feed.now + dt), **kw
                )

            with (
                patch("builtins.input", return_value=""),
                redirect_stdout(io.StringIO()),
                patch("polar_repeat_live.capture_setup", side_effect=setup),
                patch("polar_repeat_live.track", side_effect=drive),
            ):
                run_two_breath(
                    args,
                    feed,
                    main,
                    peer,
                    feed.clock,
                    lambda *a, **kw: ([[0, 0, 1000]], (1, 2)),
                    "session-comparison",
                )
            sidecar = json.loads(args.csv.with_suffix(".setup.json").read_bytes())[
                "projection_matched_check"
            ]
            self.assertEqual(sidecar["feedback_mapping"], MATCHED_LEVELS[1])
            self.assertEqual(sidecar["comparison_channels"], list(MATCHED_LEVELS))
            self.assertEqual(set(sidecar["marked_level_check"]), set(MATCHED_LEVELS))
            self.assertEqual(
                sidecar["projection_matched_parameters"], {"gain": 1.0, "center": 0.1}
            )
            observed = np.asarray(
                [call.args[0] for call in peer.push_sample.call_args_list]
            )
            self.assertTrue(np.isnan(observed[0]).all())
            np.testing.assert_array_equal(observed[-1], [1.25, -0.5])
            for primary, other in zip(
                main.push_sample.call_args_list,
                peer.push_sample.call_args_list,
                strict=True,
            ):
                np.testing.assert_equal(primary.args[0][0], other.args[0][1])
                self.assertEqual(primary.kwargs["timestamp"], other.kwargs["timestamp"])
            self.assertEqual(model.step.call_count, len(observed))
            self.assertEqual(model.projection_matched_level.call_count, len(observed))

    def test_setup_marks_real_cue_transitions_and_extrapolates_held_motion(self):
        windows, cues = {}, []
        feed = SimulatedMini(windows)
        packet_log = Mock()
        source = PacketInput(100, packet_log)
        with patch("builtins.input", return_value=""), redirect_stdout(io.StringIO()):
            tracker, last = capture_setup(feed, source, feed.clock, windows, cues)
        start, stop = windows["paced_setup"]
        self.assertAlmostEqual(start - windows["uncued_range"][0], 30)
        self.assertAlmostEqual(stop - start, 20)
        self.assertAlmostEqual(last, stop - 0.1)
        for event, offset in zip(cues, [*[c[0] for c in CUES], 20], strict=True):
            self.assertAlmostEqual(event["scheduled_lsl_s"], start + offset)
            self.assertAlmostEqual(event["announced_lsl_s"], start + offset)
        for angle, high in [(0.38, True), (-0.38, False)]:
            xyz = np.array([np.sin(angle), 0, np.cos(angle)])
            values = np.asarray([tracker.step(xyz) for _ in range(75)])
            self.assertTrue(np.all(values[-1] > 1) if high else np.all(values[-1] < 0))
            np.testing.assert_allclose(
                values[-40:], np.broadcast_to(values[-1], (40, 2)), atol=2e-6
            )

    def test_scheduler_stall_blanks_both_streams_then_emits_current_values_at_real_times(
        self,
    ):
        feed = SimulatedMini({})
        source = PacketInput(100, Mock())
        for _ in range(2):
            for packet in feed.pull_packets(timeout=0.37):
                source.observe(packet)
        tracker = Mock()
        tracker.step.side_effect = lambda xyz: (
            (np.nan, np.nan) if xyz is None else (-0.25, 1.30)
        )
        main, peer = Mock(), Mock()
        records = io.StringIO()
        start = feed.clock()

        def sleep(delay):
            feed.now += delay
            if 0.19 <= feed.now - start <= 0.21:
                feed.now += 0.40

        track(
            feed,
            source,
            tracker,
            start - 0.1,
            1,
            main,
            peer,
            feed.clock,
            csv.writer(records),
            1.0,
            sleep=sleep,
        )
        rows = list(csv.reader(io.StringIO(records.getvalue())))
        self.assertEqual(len(rows), len(peer.push_sample.call_args_list))
        stamps = [float(row[0]) for row in rows]
        self.assertTrue(np.all(np.diff(stamps) > 0.099))
        self.assertGreater(max(np.diff(stamps)), 0.45)
        missing = []
        for index, (row, s, p) in enumerate(
            zip(
                rows,
                main.push_sample.call_args_list,
                peer.push_sample.call_args_list,
                strict=True,
            )
        ):
            self.assertEqual(s.kwargs["timestamp"], p.kwargs["timestamp"])
            v, receipt, proxy, inference = s.args[0]
            self.assertEqual(receipt, proxy)
            self.assertLessEqual(receipt, inference)
            self.assertGreaterEqual(float(row[0]), inference)
            if row[2]:
                self.assertEqual(v, p.args[0][1])
                self.assertEqual(p.args[0], [-0.25, 1.3])
            else:
                missing.append(index)
                self.assertTrue(np.isnan(p.args[0]).all() and np.isnan(v))
        self.assertEqual(missing, [2])

    def test_invalid_gain_fails_capture_and_emits_only_a_paired_blank(self):
        with tempfile.TemporaryDirectory() as folder:
            args = arguments(
                [
                    "--osc-acc-address",
                    "/H10_ACC",
                    "--osc-acc-rate",
                    "100",
                    "--two-breath-setup",
                    "--csv",
                    str(Path(folder) / "session.csv"),
                ]
            )
            main, peer = Mock(), Mock()
            feed = SimulatedMini({})

            def anchor(*args, **kwargs):
                return [], (feed.now - 1, feed.now)

            fit = Mock()
            fit.weights = {"repeat setup 0.03 cue gain": 0.0}
            with (
                patch("polar_repeat_setup.RepeatSetupTracker.fit", return_value=fit),
                patch("builtins.input", return_value=""),
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(SystemExit, "positive cue gain"),
            ):
                run_two_breath(
                    args, feed, main, peer, feed.clock, anchor, "session-comparison"
                )
            self.assertEqual(peer.push_sample.call_count, 1)
            self.assertTrue(np.isnan(peer.push_sample.call_args.args[0]).all())
            self.assertTrue(np.isnan(main.push_sample.call_args.args[0][0]))
            sidecar = json.loads(args.csv.with_suffix(".setup.json").read_bytes())
            self.assertEqual(sidecar["status"], "setup_failed")
            self.assertEqual(
                set(sidecar["windows_lsl_s"]),
                {"low", "middle", "high", "uncued_range", "paced_setup"},
            )

    def test_arguments_reject_incompatible_calibration_or_transport(self):
        osc = ["--osc-acc-address", "/H10_ACC", "--osc-acc-rate", "100"]
        base = ["--csv", "new.csv", "--two-breath-setup"]
        self.assertEqual(
            arguments(
                [*base, *osc, "--feedback-mapping", "polar_repeat_setup_gain"]
            ).comparison_mode,
            "two_breath",
        )
        for bad in (
            ["--stream", "Polar"],
            [*osc, "--magnitude-setup"],
            [*osc, "--posture-depth-check"],
            [*osc, "--min-anchor-gap-deg", "2"],
            [*osc, "--feedback-mapping", "polar_direct"],
        ):
            with (
                self.subTest(bad=bad),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                arguments([*base, *bad])

    def test_device_gap_drops_packet_window_and_stale_receipt_cannot_drive_readout(
        self,
    ):
        state = PacketInput(100, Mock())

        def packet(endpoint, received):
            return Packet(
                round(endpoint * 1e9), received, np.tile([0, 0, 1000], (36, 1))
            )

        self.assertEqual(state.observe(packet(0.36, 1)), "unconfirmed")
        self.assertEqual(state.observe(packet(0.72, 1.36)), "confirmed")
        np.testing.assert_array_equal(state.current(1.37), [0, 0, 1])
        self.assertIsNone(state.current(2.12))
        self.assertEqual(state.observe(packet(1.44, 2.08)), "unconfirmed")
        self.assertIsNone(state.current(2.08))
        self.assertEqual(state.observe(packet(1.80, 2.44)), "confirmed")
        np.testing.assert_array_equal(state.current(2.44), [0, 0, 1])

    def test_marked_order_records_both_branches_and_never_gates_tracking(self):
        from polar_repeat_setup import PRIMARY, STRONG

        with tempfile.TemporaryDirectory() as folder:
            args = arguments(
                [
                    "--osc-acc-address",
                    "/H10_ACC",
                    "--osc-acc-rate",
                    "100",
                    "--two-breath-setup",
                    "--csv",
                    str(Path(folder) / "session.csv"),
                ]
            )
            captures = [np.tile([x, 3, 1000], (20, 1)) for x in (100, 0, -100)]
            anchors = Mock(
                side_effect=[(v, (3 * i, 3 * i + 1)) for i, v in enumerate(captures)]
            )
            model = Mock()
            fail_sign = {
                "ordering": "reversed",
                "levels": {"low": 1.1, "middle": 0.5, "high": -0.1},
                "steps": {"low_to_middle": -0.6, "middle_to_high": -0.6},
            }
            model.check_marked_levels.return_value = {
                PRIMARY: fail_sign,
                STRONG + " cue anchors": fail_sign,
            }
            model.parameters.return_value = {"fixed_gain": 0.8}
            output = io.StringIO()
            with (
                patch("builtins.input", return_value=""),
                redirect_stdout(output),
                patch("polar_repeat_live.capture_setup", return_value=(model, 70.0)),
                patch("polar_repeat_live.track") as track_model,
            ):
                run_two_breath(
                    args,
                    Mock(),
                    Mock(),
                    Mock(),
                    lambda: 75.0,
                    anchors,
                    "session-comparison",
                )
            for got, raw in zip(
                model.check_marked_levels.call_args.args[0], captures, strict=True
            ):
                np.testing.assert_array_equal(got, raw / 1000)
            metadata = json.loads(args.csv.with_suffix(".setup.json").read_bytes())
            checks = metadata["two_breath_check"]["marked_level_check"]
            self.assertEqual(
                checks,
                dict.fromkeys(
                    ("polar_repeat_setup", "polar_repeat_setup_gain"), fail_sign
                ),
            )
            self.assertIn("polar_repeat_setup: reversed", output.getvalue())
            self.assertIs(track_model.call_args.args[2], model)
            self.assertEqual(metadata["status"], "tracking")


if __name__ == "__main__":
    unittest.main()
