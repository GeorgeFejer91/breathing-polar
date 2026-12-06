import base64
import csv
import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_back_strap_bench import score_xdf as score_strap_xdf
from export_wearer_control import export_xdf
from polar_acc_capture import RAW_ACC_LABELS, RAW_ACC_TYPE
from polar_control_display import DISPLAY_CHANNELS
from polar_packet_readout import PACKET_TICK_COLUMNS
from polar_paired_readout import PairedPacketReadout
from polar_voluntary_tracker import OUTLET_LABELS
from score_wearer_control import load_samples, score
from stream_combiner_gauges import TRAVEL_LABELS, TRAVEL_TYPE
from test_export_wearer_control import xdf_stream
from test_polar_packet_readout import PATH, encode, gravity
from test_polar_paired_readout import RATE, START_S, packet, paired_readout
from wearer_control_identity import verify_scoring_recording
from wearer_control_markers import CHANNEL, STREAM_TYPE

ROLES = ("rotor", "support")


class PairedWearerExportTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name)
        self.xdf = base / "wearer.xdf"
        self.setup = base / "paired.setup.json"
        self.display = base / "meter.display.json"
        self.samples = base / "scoring.csv"
        self.logs = {role: base / f"paired.{role}.packets.csv" for role in ROLES}

    def recording(
        self,
        *,
        changed_level=False,
        early_receipt=False,
        wrong_uid=False,
        window_s=None,
        fitted_offsets=False,
        bias_multiplier=1,
    ):
        model = paired_readout()
        if window_s is not None:
            model = PairedPacketReadout(
                model.calibration, model.clock, RATE, RATE, window_s=window_s
            )
        clock = asdict(model.clock)
        timing = {
            "qualified": True,
            "confirmation_not_before_s": START_S - 1,
            "rotor_reference_recorder_lower_s": clock.pop(
                "rotor_reference_recorder_lower_s"
            ),
            "max_skew_s": clock.pop("relative_skew_allowance_s"),
            "mapping": clock,
            "raw_acc": {
                role: {
                    "source_id": role,
                    "stream_uid": f"{role}-capture",
                    "sample_rate_hz": RATE,
                    "last_device_endpoint_ns": 1,
                }
                for role in ROLES
            },
        }
        poses = [[0, 0, 1000], [600, 0, 800], [0, 600, 800]]
        offsets = bias_multiplier * np.array([[15, -10, 8], [-9, 9, -11]])
        mark_span = 3 if fitted_offsets else 1
        sensor_setup = {}
        locked_poses = {"rotor_locked_mg": poses, "support_locked_mg": poses}
        if fitted_offsets:
            axes = 1000 * np.vstack((np.eye(3), -np.eye(3)))
            locked_poses = {
                f"{role}_locked_mg": (axes + bias).tolist()
                for role, bias in zip(ROLES, offsets, strict=True)
            }
            anchor_rows = [
                (gravity(0.5 + mark_span * (level - 0.5)) + offsets[0]).tolist()
                for level in (0, 0.5, 1)
            ]
            model = PairedPacketReadout.from_measurements(
                asdict(model.calibration.rotor),
                locked_poses,
                timing,
                RATE,
                RATE,
                rotor_anchors_mg=anchor_rows,
                window_s=model.window_s,
            )
            sensor_setup = {
                "sensor_offset_fit": {
                    "rotor_anchors_mg": anchor_rows,
                    "offsets_mg": offsets.tolist(),
                }
            }
        metadata = {
            **sensor_setup,
            "calibration": asdict(model.calibration.rotor),
            "feedback_mapping": "paired_rotor",
            "locked_poses": locked_poses,
            "support_to_rotor": model.calibration.support_to_rotor.tolist(),
            "paired_clock": timing,
            "paired_inputs": {
                role: {
                    "raw_osc_source_id": role,
                    "axis_stream": PATH,
                    "sample_rate_hz": RATE,
                }
                for role in ROLES
            },
            "windows_lsl_s": {
                name: [START_S - 8 + i * 2, START_S - 7 + i * 2]
                for i, name in enumerate(("low", "middle", "high"))
            },
        }
        if window_s is not None:
            metadata["paired_window_s"] = window_s
        self.setup.write_text(json.dumps(metadata), encoding="utf-8")
        self.display.write_text(
            json.dumps(
                {
                    "polar_source_id": "paired",
                    "display_range": [-1, 2],
                    "max_polar_age_s": 0.3,
                }
            ),
            encoding="utf-8",
        )
        incoming, journals = ({role: [] for role in ROLES} for _ in range(2))
        feedback = []
        time = []
        for i in range(71):
            height = 0.5 if i < 18 else 1.8 if i < 44 else -0.7
            frames = [
                (
                    role,
                    packet(
                        i,
                        support=role == "support",
                        level=0.5 + mark_span * (height - 0.5),
                    ),
                )
                for role in ROLES
                if role != "support" or not 63 <= i <= 69
            ]
            tick = max(p.received_s for _, p in frames) + 0.001
            for role, frame in frames:
                if role == "rotor" and i == 18:
                    old = packet(i, level=0.5)
                    frame.xyz_mg[:-6] = old.xyz_mg[:-6]
                if fitted_offsets:
                    frame = replace(
                        frame, xyz_mg=frame.xyz_mg + offsets[ROLES.index(role)]
                    )
                # The OSC sender stores XYZ as float32.
                frame = replace(frame, xyz_mg=frame.xyz_mg.astype(np.float32))
                model.observe(frame, support=role == "support")
                incoming[role].append(frame)
                logged_tick = (
                    time[-1] - 0.002
                    if early_receipt and role == "support" and i == 8
                    else tick
                )
                journals[role].append(
                    (frame.received_s, frame.sensor_ns, len(frame.xyz_mg), logged_tick)
                )
            reading = model.step(tick)
            level, sample, arrival = reading if reading else (np.nan,) * 3
            if changed_level and i == 29:
                level += 0.1
            feedback.append((level, sample, arrival, tick))
            time.append(tick + 0.002)

        payload = [b"XDF:"]
        for index, role in enumerate(ROLES, 1):
            frames = incoming[role]
            row = [
                (str(i), base64.b64encode(encode(p.sensor_ns, p.xyz_mg)).decode())
                for i, p in enumerate(frames, 1)
            ]
            payload.append(
                xdf_stream(
                    index,
                    RAW_ACC_TYPE,
                    role,
                    RAW_ACC_LABELS,
                    [p.received_s for p in frames],
                    row,
                    strings=True,
                    native_origin=START_S,
                    uid="unrelated-support"
                    if wrong_uid and role == "support"
                    else f"{role}-capture",
                )
            )
            with self.logs[role].open("w", newline="", encoding="utf-8") as file:
                log = csv.writer(file)
                log.writerow(PACKET_TICK_COLUMNS)
                log.writerows(journals[role])

        tick_times = np.asarray(time)
        level = np.array(feedback)[:, 0]
        shown = np.column_stack(
            (
                level,
                np.where(np.isfinite(level), 0.0, np.nan),
                np.where(np.isfinite(level), tick_times, np.nan),
            )
        )
        payload.extend(
            (
                xdf_stream(
                    3,
                    "PolarControl",
                    "paired",
                    OUTLET_LABELS,
                    time,
                    feedback,
                    native_origin=START_S,
                ),
                xdf_stream(
                    4,
                    "PolarDisplay",
                    "meter",
                    DISPLAY_CHANNELS,
                    tick_times + 0.016,
                    shown,
                    native_origin=START_S,
                ),
            )
        )
        force_time = np.arange(0, 13, 0.02)
        force = np.interp(
            force_time,
            [0, 0.85, 1.35, 1.85, 2.35, 3.1, 3.4, 7.7, 8.0, 13],
            [30, 30, 25, 25, 15, 15, 7, 7, 37, 37],
        )
        payload.append(
            xdf_stream(5, "Respiration", "belt", ("Force",), force_time, force[:, None])
        )
        commands = [
            "block reference vernier-scale",
            "hold low",
            "end",
            "hold middle",
            "end",
            "hold high",
            "end",
            "end",
            "complete",
        ]
        rows = [
            [json.dumps({"sequence": i, "command": command})]
            for i, command in enumerate(commands, 1)
        ]
        payload.append(
            xdf_stream(
                6,
                STREAM_TYPE,
                "reference",
                (CHANNEL,),
                [0.2, 0.4, 0.8, 1.4, 1.8, 2.4, 2.8, 2.9, 3],
                rows,
                strings=True,
            )
        )
        self.xdf.write_bytes(b"".join(payload))

    def export(self):
        return export_xdf(
            self.xdf,
            self.setup,
            self.display,
            self.samples,
            0.005,
            reference_marker_id="reference",
        )

    def score_with_gauge(self):
        time = np.arange(0, 13, 0.02)
        drum = np.interp(time, [0, 3.1, 3.35, 7.75, 8.05, 13], [0, 0, 7, 7, -7.2, -7.2])
        gauge = np.column_stack((1.5 * drum, np.full_like(drum, np.nan), drum))
        with self.xdf.open("ab") as archive:
            archive.write(
                xdf_stream(7, TRAVEL_TYPE, "gauges", TRAVEL_LABELS, time, gauge)
            )
        windows = self.xdf.with_name("gauge-windows.json")
        windows.write_text(
            json.dumps(
                {
                    "mechanism": "back_strap",
                    "reduction": 1.5,
                    "setup_mm": [-3, 0, 3],
                    "min_cycle_excursion_mm": 0.1,
                    "plateaus": [],
                    "reversals": [],
                    "waveforms": [],
                    "box_holds": [
                        {"condition": "upper", "start_s": 3.6, "end_s": 7.6},
                        {"condition": "lower", "start_s": 8.55, "end_s": 12.6},
                    ],
                }
            ),
            encoding="utf-8",
        )
        return score_strap_xdf(
            self.xdf,
            self.setup,
            windows,
            "gauges",
            0.005,
            settle=0.25,
            max_gap=0.25,
            repeat_mm=0.01,
            quiet_mm=0.03,
        )

    def test_paired_bench_audits_the_feedback_before_scoring_the_independent_gauge(
        self,
    ):
        self.recording(fitted_offsets=True)
        result = self.score_with_gauge()
        self.assertEqual(
            result["paired_osc_capture"]["feedback_replay"]["verified_ticks"], 71
        )
        high, low = result["box_holds"]
        self.assertAlmostEqual(high["last_second_readout_p95_mm"], 0.8, places=5)
        self.assertTrue(low["verified_carriage_hold"])
        self.assertFalse(low["polar_coverage"]["usable"])
        comparison = result["paired_comparison"]
        self.assertIn("paired_without_sensor_offsets", comparison["alternatives"])
        matched = comparison["matched_offset_scores"]
        pair, uncorrected = (
            matched[key]["box_holds"][0]
            for key in ("offset_corrected", "without_offset_correction")
        )
        self.assertEqual(pair["polar_coverage"], uncorrected["polar_coverage"])
        self.assertNotAlmostEqual(
            pair["last_second_readout_p95_mm"],
            uncorrected["last_second_readout_p95_mm"],
            places=3,
        )

    def test_paired_bench_rejects_feedback_that_disagrees_with_raw_packets(self):
        self.recording(fitted_offsets=True, changed_level=True)
        with self.assertRaisesRegex(ValueError, "Paired.*replay.*level"):
            self.score_with_gauge()

    def test_paired_bench_keeps_the_verified_score_when_uncorrected_setup_fails(self):
        self.recording(fitted_offsets=True, bias_multiplier=2)
        result = self.score_with_gauge()
        replay = result["paired_osc_capture"]["feedback_replay"]
        self.assertEqual(replay["without_sensor_offsets"]["status"], "setup_rejected")
        self.assertEqual(replay["verified_ticks"], 71)
        self.assertNotIn("matched_offset_scores", result["paired_comparison"])
        self.assertAlmostEqual(
            result["box_holds"][0]["last_second_readout_p95_mm"], 0.8, places=5
        )

    def test_exact_paired_replay_and_reference_marks_on_an_independent_clock(self):
        self.recording()
        report = self.export()
        self.assertEqual(
            report["vernier_force_anchors"], {"low": 30, "middle": 25, "high": 15}
        )
        self.assertEqual(report["vernier_reference_marker_id"], "reference")
        audited = report["paired_osc_capture"]["feedback_replay"]
        self.assertEqual(audited["verified_ticks"], 71)
        self.assertLess(audited["verified_finite_ticks"], 71)
        self.assertGreater(audited["verified_finite_ticks"], 50)
        self.assertLess(audited["max_abs_level_error"], 1e-10)
        self.assertEqual(audited["consumed_packets"], {"rotor": 71, "support": 64})
        samples = load_samples(self.samples)
        waveform = samples["polar"][:, 1]
        self.assertAlmostEqual(np.nanmax(waveform), 1.8, places=5)
        self.assertAlmostEqual(np.nanmin(waveform), -0.7, places=5)
        block = {
            "name": "high test",
            "condition": "synthetic",
            "start_s": 3.65,
            "end_s": 7.65,
            "events": [
                {
                    "kind": "hold",
                    "label": "high",
                    "start_s": 3.65,
                    "end_s": 7.65,
                    "airflow_verified": False,
                }
            ],
        }
        result = score(samples, [block], settle=0.1, max_age=0.2, min_excursion=0.1)
        hold = result["blocks"][0]["events"][0]["outputs"]["polar"]
        self.assertAlmostEqual(hold["level_mae"], 0.4, places=5)

    def test_matching_emission_and_display_fabrication_still_fails_raw_replay(self):
        self.recording(changed_level=True)
        with self.assertRaisesRegex(ValueError, "Paired.*replay.*level"):
            self.export()
        self.assertFalse(self.samples.exists())

    def test_same_trial_rotor_comparison_separates_support_loss_from_height_error(self):
        self.recording()
        report = self.export()
        samples = load_samples(self.samples)
        paired = samples["polar"]
        at_shared = samples["rotor_at_shared_time"]
        latest = samples["rotor_latest"]
        np.testing.assert_array_equal(paired[:, 0], at_shared[:, 0])
        np.testing.assert_array_equal(paired[:, 0], latest[:, 0])
        np.testing.assert_array_equal(
            np.isfinite(paired[:, 1]), np.isfinite(at_shared[:, 1])
        )
        self.assertTrue(np.any(~np.isfinite(paired[:, 1]) & np.isfinite(latest[:, 1])))
        self.assertEqual(
            report["paired_osc_capture"]["feedback_replay"][
                "rotor_comparison_finite_ticks"
            ],
            {
                name: int(np.isfinite(samples[name][:, 1]).sum())
                for name in ("rotor_at_shared_time", "rotor_latest")
            },
        )
        block = {
            "name": "same-trial",
            "condition": "synthetic",
            "start_s": 3.65,
            "end_s": 12.6,
        }
        result = score(samples, [block], settle=0.1, max_age=0.2, min_excursion=0.1)
        block = result["blocks"][0]
        self.assertGreater(
            block["waveforms"]["rotor_latest"]["coverage"],
            block["waveforms"]["polar"]["coverage"],
        )
        common = block["common_rotor_waveforms"]
        self.assertLess(
            common["polar"]["level_rmse"], common["rotor_at_shared_time"]["level_rmse"]
        )
        self.assertEqual(
            common["polar"]["matched_samples"],
            common["rotor_latest"]["matched_samples"],
        )

    def test_common_breath_depth_exposes_halved_gain_and_excludes_a_dropout(self):
        time = np.arange(901) / 50
        vernier = 0.5 + 0.4 * np.cos(2 * np.pi * time / 3)
        shallow = 0.5 + 0.5 * (vernier - 0.5)
        gap = shallow.copy()
        gap[(time >= 7) & (time < 7.3)] = np.nan
        samples = {
            name: np.column_stack((time, values, np.zeros(len(time))))
            for name, values in (
                ("vernier", vernier),
                ("polar", vernier),
                ("display", vernier),
                ("rotor_at_shared_time", shallow),
                ("rotor_latest", gap),
            )
        }
        block = {
            "name": "depth",
            "condition": "synthetic",
            "start_s": 0.0,
            "end_s": 18.0,
            "score_cycles": True,
        }
        report = score(samples, [block], settle=0, max_age=0.2, min_excursion=0.1)
        common = report["blocks"][0]["common_rotor_waveforms"]
        row = common["rotor_at_shared_time"]
        self.assertAlmostEqual(row["signed_r"], 1.0)
        self.assertAlmostEqual(row["cycle_depth"]["median_rise_gain"], 0.5)
        self.assertAlmostEqual(row["cycle_depth"]["median_fall_gain"], 0.5)
        self.assertEqual(row["cycle_depth"]["eligible_cycles"], 5)
        self.assertEqual(row["cycle_depth"]["complete_cycles"], 4)

    def test_paired_replay_uses_the_averaging_window_frozen_at_acquisition(self):
        self.recording(window_s=0.060)
        report = self.export()
        replay = report["paired_osc_capture"]["feedback_replay"]
        self.assertEqual(replay["window_s"], 0.060)
        self.assertLess(replay["max_abs_level_error"], 1e-10)
        self.samples.unlink()
        setup = json.loads(self.setup.read_bytes())
        setup["paired_window_s"] = 0.030
        self.setup.write_text(json.dumps(setup), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Paired.*replay.*level"):
            self.export()

    def test_paired_replay_refits_the_frozen_sensor_offsets(self):
        self.recording(fitted_offsets=True)
        report = self.export()["paired_osc_capture"]["feedback_replay"]
        self.assertEqual(report["verified_ticks"], 71)
        self.assertLess(report["max_abs_level_error"], 1e-10)
        np.testing.assert_allclose(
            report["sensor_offsets_mg"], [[15, -10, 8], [-9, 9, -11]]
        )
        values = load_samples(self.samples)["polar"][:, 1]
        self.assertAlmostEqual(np.nanmax(values), 1.8, places=5)
        self.assertAlmostEqual(np.nanmin(values), -0.7, places=5)
        self.samples.unlink()
        setup = json.loads(self.setup.read_bytes())
        setup["sensor_offset_fit"]["offsets_mg"][1][0] += 1
        self.setup.write_text(json.dumps(setup), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "frozen sensor offsets"):
            self.export()
        self.assertFalse(self.samples.exists())
        setup["sensor_offset_fit"]["offsets_mg"][1][0] -= 1
        setup["calibration"]["high_angle"] += 0.02
        self.setup.write_text(json.dumps(setup), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "frozen offset-corrected rotor scale"):
            self.export()
        self.assertFalse(self.samples.exists())

    def test_support_packet_cannot_be_consumed_before_its_receipt(self):
        self.recording(early_receipt=True)
        with self.assertRaisesRegex(ValueError, "receipt after inference"):
            self.export()
        self.assertFalse(self.samples.exists())

    def test_recorded_support_must_match_the_clock_qualified_outlet(self):
        self.recording(wrong_uid=True)
        with self.assertRaisesRegex(ValueError, "clock-qualified support"):
            self.export()
        self.assertFalse(self.samples.exists())

    def test_reference_scale_must_be_marked_before_scored_blocks(self):
        self.recording()
        report = self.export()
        annotations = {
            "recording": {
                "xdf_sha256": report["recording"]["xdf_sha256"],
                "reference_sha256": "a" * 64,
            },
            "blocks": [{"start_s": 3.5}],
        }
        verify_scoring_recording(self.samples, annotations, report)
        annotations["blocks"][0]["start_s"] = 2.5
        with self.assertRaisesRegex(ValueError, "Vernier reference marks.*before"):
            verify_scoring_recording(self.samples, annotations, report)
