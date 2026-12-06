import base64
import csv
import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_polar_linkage import (
    fixture_emissions,
    fixture_packet_comparison,
    load_fixture_streams,
)
from export_wearer_control import export_xdf
from packet_feedback_audit import PACKET_TICK_COLUMNS, verify_packet_feedback
from polar_acc_capture import RAW_ACC_LABELS, RAW_ACC_TYPE
from polar_control_display import DISPLAY_CHANNELS
from polar_packet_readout import Packet, PacketReadout
from polar_voluntary_tracker import (
    COMPARISON_TYPE,
    OUTLET_LABELS,
    SHORT_PACKET_LEVELS,
    ThreeLevelCalibration,
)
from score_wearer_control import load_samples
from test_export_wearer_control import xdf_chunk, xdf_stream
from test_polar_packet_readout import PATH, encode


class PacketFeedbackAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.journal = Path(temporary.name) / "session.packets.csv"
        self.calibration = ThreeLevelCalibration((1, 0, 0), (0, 1, 0), -0.3, 0.3)
        self.raw = [
            (i + 1, Packet((i + 10) * 180_000_000, receipt, self.axes(angle)))
            for i, (receipt, angle) in enumerate(
                ((1.00, 0.1), (1.18, 0.3), (1.36, 0.6))
            )
        ]
        self.ticks = (1.01, 1.19, 1.37, 1.39, 2.20)
        # The third packet arrives before this tick's inference, but after its dequeue.
        self.rows = [
            (p.received_s, p.sensor_ns, len(p.xyz_mg), t)
            for (_, p), t in zip(self.raw, (1.01, 1.19, 1.39), strict=True)
        ]
        self.polar, self.peers = self.capture_levels()

    @staticmethod
    def axes(angle):
        angles = np.linspace(angle - 0.03, angle, 36)
        return (
            1000
            * np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
        ).astype(np.float32)

    def capture_levels(self, readers=None, selected=3, *, source=None):
        if readers is None:
            readers = [
                PacketReadout(self.calibration, 200, short=short, lead=lead)
                for short in (False, True)
                for lead in (False, True)
            ]
        polar, peers = [], []
        source = self.raw if source is None else source
        batches = {
            row[3]: packet for row, (_, packet) in zip(self.rows, source, strict=True)
        }
        for tick in self.ticks:
            if tick in batches:
                for reader in readers:
                    reader.observe_packet(batches[tick])
            output = np.asarray([reader.step(tick) for reader in readers], dtype=float)
            sample_time = readers[selected].received
            polar.append((output[selected], sample_time, sample_time, tick))
            peers.append(output)
        return np.asarray(polar, dtype=float), np.array(peers)

    def write_journal(self):
        with self.journal.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(PACKET_TICK_COLUMNS)
            writer.writerows(self.rows)

    def check_replay(self):
        self.write_journal()
        return verify_packet_feedback(
            self.polar, self.peers, self.raw, self.journal, self.calibration, 200, 3
        )

    def test_consumed_batch_replays_tick_even_when_more_raw_data_was_available(self):
        report = self.check_replay()
        self.assertEqual(report["verified_ticks"], 5)
        self.assertEqual(report["verified_finite_ticks"], 3)
        self.assertEqual(report["consumed_packets"], 3)
        self.assertGreater(self.peers[3, 3], self.peers[2, 3])
        self.assertGreater(self.peers[3, 3], 1)

    def test_rejects_levels_availability_and_receipts_that_cannot_be_replayed(self):
        cases = (
            (self.peers, (2, 0), 1.2),
            (self.peers, (4, 1), 0.9),
            (self.polar, (2, 2), 1.22),
        )
        for values, index, changed in cases:
            with self.subTest(index=index):
                original = values[index]
                values[index] = changed
                with self.assertRaisesRegex(ValueError, "replay disagrees"):
                    self.check_replay()
                values[index] = original

    def test_rejects_wrong_batch_assignment_and_missing_packet(self):
        receipt, device, count, _ = self.rows[-1]
        for row, message in (
            ((receipt, device, count, 1.01), "receipt after inference"),
            ((receipt, device, count, 1.37), "replay disagrees"),
            ((receipt, device + 1, count, 1.39), "unique raw OSC packet"),
        ):
            with self.subTest(row=row):
                self.rows[-1] = row
                with self.assertRaisesRegex(ValueError, message):
                    self.check_replay()

    def write_recording(self, mode="packet_short", *, rotor=None, replay_packets=None):
        root = self.journal.parent
        xdf, samples = root / "session.xdf", root / "samples.csv"
        setup, display = root / "session.setup.json", root / "screen.display.json"
        self.write_journal()
        polar, peers, labels = self.polar, self.peers, SHORT_PACKET_LEVELS
        if mode in ("packet_averages", "packet_hold"):
            labels = ("polar_packet_short", "polar_packet_mean_60ms")
            readers = [
                PacketReadout(self.calibration, 200, short=True, lead=False),
                PacketReadout(
                    self.calibration, 200, lead=False, terminal_average_s=0.06
                ),
            ]
            if mode == "packet_hold":
                labels += ("polar_packet_mean_120ms",)
                readers.append(
                    PacketReadout(
                        self.calibration, 200, lead=False, terminal_average_s=0.12
                    )
                )
            polar, peers = self.capture_levels(
                readers, selected=len(readers) - 1, source=replay_packets
            )
        setup.write_text(
            json.dumps(
                {
                    "axis_stream": PATH,
                    "sample_rate_hz": 200,
                    "calibration": asdict(self.calibration),
                    **(rotor or {}),
                    "raw_osc_source_id": "raw",
                    "comparison_source_id": "peers",
                    "windows_lsl_s": {
                        "low": [0, 0.2],
                        "middle": [0.3, 0.5],
                        "high": [0.6, 0.8],
                    },
                    f"{mode}_check": {
                        "feedback_mapping": labels[-1],
                        "comparison_channels": labels,
                        "packet_inference_logged": True,
                        "packet_log": self.journal.name,
                    },
                }
            ),
            encoding="utf-8",
        )
        display.write_text(
            json.dumps(
                {
                    "polar_source_id": "session",
                    "display_range": [-1, 2],
                    "max_polar_age_s": 0.25,
                }
            ),
            encoding="utf-8",
        )
        emitted = np.asarray(self.ticks) + 0.01
        finite = np.isfinite(polar[:, 0])
        visible = np.column_stack(
            (
                polar[:, 0],
                np.where(finite, 0, np.nan),
                np.where(finite, emitted, np.nan),
            )
        )
        raw = [
            [
                str(sequence),
                base64.b64encode(encode(p.sensor_ns, p.xyz_mg, PATH)).decode("ascii"),
            ]
            for sequence, p in self.raw
        ]
        force_time = np.arange(60) / 25
        xdf.write_bytes(
            b"XDF:"
            + xdf_chunk(1, b"<info><version>1.0</version></info>")
            + xdf_stream(
                1,
                "Respiration",
                "belt",
                ("Force",),
                force_time,
                force_time[:, None],
                native_origin=0,
            )
            + xdf_stream(
                2,
                "PolarControl",
                "session",
                OUTLET_LABELS,
                emitted,
                polar,
                native_origin=0,
            )
            + xdf_stream(
                3,
                "PolarDisplay",
                "screen",
                DISPLAY_CHANNELS,
                emitted + 0.005,
                visible,
                native_origin=0,
            )
            + xdf_stream(
                4,
                COMPARISON_TYPE,
                "peers",
                labels,
                emitted,
                peers,
                native_origin=0,
            )
            + xdf_stream(
                5,
                RAW_ACC_TYPE,
                "raw",
                RAW_ACC_LABELS,
                [p.received_s for _, p in self.raw],
                raw,
                native_origin=0,
                strings=True,
            )
        )
        return xdf, setup, display, samples

    def test_wearer_export_runs_the_audit_before_writing_samples(self):
        xdf, setup, display, samples = self.write_recording()
        journal = self.journal.read_bytes()
        self.journal.write_bytes(journal.replace(b",1.39", b",1.37"))
        with self.assertRaisesRegex(ValueError, "replay disagrees"):
            export_xdf(xdf, setup, display, samples, 0.001)
        self.assertFalse(samples.exists())
        self.journal.write_bytes(journal)
        report = export_xdf(xdf, setup, display, samples, 0.001)
        self.assertEqual(
            report["raw_osc_capture"]["feedback_replay"]["verified_ticks"], 5
        )
        self.assertEqual(report["linked_display_frames"], 3)

    def test_export_replays_frozen_sensor_correction_and_rejects_changed_anchors(self):
        bias = np.array([18, -13, 9])
        gain = np.array([0.75, 1.25, 1.0])
        corrected = [
            (seq, replace(p, xyz_mg=(p.xyz_mg - bias) * gain)) for seq, p in self.raw
        ]
        anchors = [np.tile(self.axes(angle)[-1], (20, 1)) for angle in (-0.25, 0, 0.25)]
        self.calibration = ThreeLevelCalibration.fit(
            *((capture - bias) * gain for capture in anchors), rotor_axis=True
        )
        rotor = {
            "calibration_geometry": "rotor_axis",
            "rotor_anchors_mg": [capture.tolist() for capture in anchors],
            "rotor_sensor_calibration": {
                "bias_mg": bias.tolist(),
                "inverse_response": np.diag(gain).tolist(),
            },
        }
        xdf, setup, display, samples = self.write_recording(
            "packet_hold", rotor=rotor, replay_packets=corrected
        )
        report = export_xdf(xdf, setup, display, samples, 0.001)
        replay = report["raw_osc_capture"]["feedback_replay"]
        self.assertEqual(replay["max_abs_level_error"], 0)
        self.assertEqual(
            replay["rotor_sensor_calibration"], rotor["rotor_sensor_calibration"]
        )
        raw_method = "rotor_without_sensor_calibration"
        raw_scale = ThreeLevelCalibration.fit(*anchors, rotor_axis=True)
        raw_reader = PacketReadout(
            raw_scale,
            200,
            lead=False,
            terminal_average_s=0.12,
        )
        expected, _ = self.capture_levels([raw_reader], selected=0)
        levels = load_samples(samples)
        np.testing.assert_array_equal(levels[raw_method][:, 0], levels["polar"][:, 0])
        np.testing.assert_array_equal(levels[raw_method][:, 1], expected[:, 0])
        self.assertNotEqual(levels[raw_method][3, 1], levels["polar"][3, 1])

        metadata = json.loads(setup.read_bytes())
        streams = load_fixture_streams(xdf, metadata)
        emitted, level, _, _, _ = fixture_emissions(streams, setup, 0.001)
        comparison = fixture_packet_comparison(
            streams,
            metadata,
            emitted,
            level,
            0.001,
            np.copy,
            setup_path=setup,
        )["packet_comparison"]
        common = comparison["matched_sensor_calibration_scores"]
        self.assertEqual(common["shared_finite_ticks"], 3)
        np.testing.assert_array_equal(common["with_sensor_calibration"], level)
        np.testing.assert_array_equal(
            common["without_sensor_calibration"], expected[:, 0]
        )
        metadata["min_anchor_gap_deg"] = float(
            (
                min(raw_scale.anchor_gaps_degrees)
                + min(self.calibration.anchor_gaps_degrees)
            )
            / 2
        )
        setup.write_text(json.dumps(metadata), encoding="utf-8")
        narrower = samples.with_name("qualified-only.csv")
        report = export_xdf(xdf, setup, display, narrower, 0.001)
        status = report["raw_osc_capture"]["feedback_replay"][
            "without_sensor_calibration"
        ]
        self.assertEqual(status["status"], "setup_rejected")
        self.assertNotIn(raw_method, load_samples(narrower))
        for row in metadata["rotor_anchors_mg"][2]:
            row[1] += 30
        setup.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "frozen sensor-corrected rotor scale"):
            export_xdf(xdf, setup, display, samples.with_name("changed.csv"), 0.001)

    def test_export_and_bench_audit_the_live_60_ms_selection(self):
        xdf, setup_path, display, samples = self.write_recording("packet_averages")
        report = export_xdf(xdf, setup_path, display, samples, 0.001)
        self.assertEqual(
            report["raw_osc_capture"]["feedback_replay"]["max_abs_level_error"], 0
        )
        levels = load_samples(samples)
        np.testing.assert_array_equal(levels["polar"], levels["polar_packet_mean_60ms"])
        self.assertNotEqual(levels["polar_packet_short"][3, 1], levels["polar"][3, 1])

        setup = json.loads(setup_path.read_bytes())
        streams = load_fixture_streams(xdf, setup)
        emitted, level, _, _, _ = fixture_emissions(streams, setup_path, 0.001)
        comparison = fixture_packet_comparison(
            streams, setup, emitted, level, 0.001, np.copy, setup_path=setup_path
        )["packet_comparison"]
        self.assertEqual(
            set(comparison["alternatives"]),
            {"polar_packet_short", "polar_packet_mean_120ms", "polar_packet_mean_full"},
        )
        self.assertEqual(comparison["exact_replay"]["terminal_finite_ticks"], 3)

    def test_export_and_bench_audit_the_live_120_ms_selection(self):
        xdf, setup_path, display, samples = self.write_recording("packet_hold")
        report = export_xdf(xdf, setup_path, display, samples, 0.001)
        self.assertEqual(
            report["raw_osc_capture"]["feedback_replay"]["max_abs_level_error"], 0
        )
        levels = load_samples(samples)
        np.testing.assert_array_equal(
            levels["polar"], levels["polar_packet_mean_120ms"]
        )
        self.assertNotEqual(
            levels["polar_packet_mean_60ms"][3, 1], levels["polar"][3, 1]
        )

        setup = json.loads(setup_path.read_bytes())
        streams = load_fixture_streams(xdf, setup)
        emitted, level, _, _, _ = fixture_emissions(streams, setup_path, 0.001)
        comparison = fixture_packet_comparison(
            streams, setup, emitted, level, 0.001, np.copy, setup_path=setup_path
        )["packet_comparison"]
        self.assertEqual(
            set(comparison["alternatives"]),
            {"polar_packet_short", "polar_packet_mean_60ms", "polar_packet_mean_full"},
        )
        self.assertEqual(comparison["exact_replay"]["hold_finite_ticks"], 3)

    def test_bench_scores_the_60_ms_mean_from_consumed_packets_after_exact_audit(self):
        xdf, setup_path, _, _ = self.write_recording()
        setup = json.loads(setup_path.read_bytes())
        streams = load_fixture_streams(xdf, setup)
        emitted, level, _, _, _ = fixture_emissions(streams, setup_path, 0.001)
        report = fixture_packet_comparison(
            streams, setup, emitted, level, 0.001, np.copy, setup_path=setup_path
        )["packet_comparison"]
        replay = report["alternatives"]["polar_packet_mean_60ms"]
        before, after = (
            self.calibration.level(packet.xyz_mg[-12:].mean(axis=0, dtype=float))
            for _, packet in self.raw[1:]
        )
        np.testing.assert_allclose(replay, [np.nan, before, before, after, np.nan])
        self.assertNotEqual(replay[3], self.peers[3, 2])
        self.assertEqual(report["exact_replay"]["verified_ticks"], len(self.ticks))
        self.assertEqual(report["exact_replay"]["consumed_packet_sample_counts"], [36])
        for label, count in (
            ("polar_packet_mean_120ms", 24),
            ("polar_packet_mean_full", 36),
        ):
            before, after = (
                self.calibration.level(packet.xyz_mg[-count:].mean(axis=0, dtype=float))
                for _, packet in self.raw[1:]
            )
            np.testing.assert_allclose(
                report["alternatives"][label], [np.nan, before, before, after, np.nan]
            )
        self.assertNotEqual(
            report["alternatives"]["polar_packet_mean_120ms"][3],
            report["alternatives"]["polar_packet_mean_full"][3],
        )
        matched = report["matched_average_scores"]
        self.assertEqual(matched["shared_finite_ticks"], 3)
        self.assertEqual(
            set(matched["methods"]),
            {
                "polar_packet_short",
                "polar_packet_mean_60ms",
                "polar_packet_mean_120ms",
                "polar_packet_mean_full",
            },
        )
        for label in ("polar_packet_mean_120ms", "polar_packet_mean_full"):
            np.testing.assert_array_equal(
                matched["methods"][label], report["alternatives"][label]
            )

        payload = self.journal.read_bytes()
        self.journal.write_bytes(payload.replace(b",1.39", b",1.37"))
        with self.assertRaisesRegex(ValueError, "replay disagrees"):
            fixture_packet_comparison(
                streams, setup, emitted, level, 0.001, np.copy, setup_path=setup_path
            )

    def test_full_packet_uses_its_actual_length_and_does_not_span_a_gap(self):
        full = PacketReadout(self.calibration, 100, lead=False, whole_packet=True)
        terminal = PacketReadout(
            self.calibration, 100, lead=False, terminal_average_s=0.12
        )
        first = Packet(1_000_000_000, 1.0, self.axes(0.1))
        short = Packet(1_050_000_000, 1.05, self.axes(0.4)[:5])
        for reader in (full, terminal):
            reader.observe_packet(first)
            self.assertIsNone(reader.step(1.0))
            reader.observe_packet(short)
        self.assertAlmostEqual(
            full.step(1.05), self.calibration.level(short.xyz_mg.mean(axis=0))
        )
        self.assertIsNone(terminal.step(1.05))
        self.assertIsNone(full.step(1.9))

    def test_matched_bench_scores_exclude_ticks_with_an_unavailable_average(self):
        first = self.raw[0][1].sensor_ns
        for i, count, elapsed in ((1, 18, 90_000_000), (2, 36, 270_000_000)):
            sequence, packet = self.raw[i]
            changed = Packet(first + elapsed, packet.received_s, packet.xyz_mg[-count:])
            self.raw[i] = sequence, changed
            self.rows[i] = changed.received_s, changed.sensor_ns, count, self.rows[i][3]
        self.polar, self.peers = self.capture_levels()
        xdf, setup_path, _, _ = self.write_recording()
        setup = json.loads(setup_path.read_bytes())
        streams = load_fixture_streams(xdf, setup)
        emitted, level, _, _, _ = fixture_emissions(streams, setup_path, 0.001)
        report = fixture_packet_comparison(
            streams, setup, emitted, level, 0.001, np.copy, setup_path=setup_path
        )["packet_comparison"]
        full = "polar_packet_mean_full"
        self.assertTrue(np.isfinite(report["alternatives"][full][1]))
        self.assertTrue(np.isnan(report["matched_average_scores"]["methods"][full][1]))
        self.assertEqual(report["matched_average_scores"]["shared_finite_ticks"], 1)
