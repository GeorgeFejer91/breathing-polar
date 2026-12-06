import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

import numpy as np
from export_wearer_control import export_xdf
from polar_control_display import DISPLAY_CHANNELS
from polar_pose_step import (
    POSE_MIDPOINT_LEVEL,
    POSE_MIDPOINT_MODE,
    POSE_STEP_LEVEL,
    POSE_STEP_MODE,
    POSE_STEP_MODEL,
    POSE_STEP_MODES,
    POSE_STEP_SIDE,
    ConfirmedPoseStep,
)
from polar_posture_correction import (
    POSTURE_MODE,
    POSTURE_MODEL,
    REPLAY_CHEST_WEIGHTS,
    SMOOTH_S,
)
from polar_rest_adjustment import REST_GAIN_EPOCH, REST_GAIN_MODES
from polar_voluntary_tracker import (
    BALANCED_POSTURE_LEVELS,
    BALANCED_POSTURE_MODE,
    COMPARISON_LEVELS,
    COMPARISON_MODES,
    COMPARISON_TYPE,
    ORDER_BALANCED_MODE,
    OSC_MODES,
    OUTLET_LABELS,
    POSTURE_SETUP_MODES,
    TWO_LEAN_SIZES_LEVELS,
    TWO_LEAN_SIZES_MODE,
    UPRIGHT_COMPARISON_MODE,
)
from score_wearer_control import load_samples, score
from wearer_control_markers import (
    CHANNEL,
    STREAM_TYPE,
    MarkerProtocol,
    draft_review,
    finalize,
)


def xdf_chunk(tag, payload, stream_id=None):
    body = pack("<H", tag)
    if stream_id is not None:
        body += pack("<I", stream_id)
    body += payload
    return pack("<BI", 4, len(body)) + body


def native_clock(time, stream_id):
    return 40 * stream_id + time * (1 + 1e-6 * stream_id)


def xdf_stream(
    stream_id,
    kind,
    source_id,
    labels,
    time,
    values,
    *,
    clocks=True,
    strings=False,
    native_origin=None,
    uid=None,
):
    channels = "".join(f"<channel><label>{label}</label></channel>" for label in labels)
    sample_format = "string" if strings else "double64"
    header = (
        f"<info><name>{kind}</name><type>{kind}</type><source_id>{source_id}</source_id>"
        f"{f'<uid>{uid}</uid>' if uid else ''}"
        f"<channel_count>{len(labels)}</channel_count><nominal_srate>0</nominal_srate>"
        f"<channel_format>{sample_format}</channel_format><desc><channels>{channels}</channels></desc></info>"
    )
    chunks = [xdf_chunk(2, header.encode(), stream_id)]
    if clocks:
        for marker in (0, 10, 20, 30):
            local = (
                native_clock(marker, stream_id)
                if native_origin is None
                else native_origin + marker
            )
            chunks.append(xdf_chunk(4, pack("<dd", local, marker - local), stream_id))
    data = pack("<BI", 4, len(time))
    for t, row in zip(time, values, strict=True):
        data += pack(
            "<Bd", 8, native_clock(t, stream_id) if native_origin is None else t
        )
        if strings:
            for value in row:
                encoded = value.encode("utf-8")
                data += pack("<BI", 4, len(encoded)) + encoded
        else:
            data += pack("<" + "d" * len(labels), *row)
    chunks.append(xdf_chunk(3, data, stream_id))
    footer = f"<info><sample_count>{len(time)}</sample_count></info>"
    chunks.append(xdf_chunk(6, footer.encode(), stream_id))
    return b"".join(chunks)


class WearerExportTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.xdf = root / "session.xdf"
        self.samples = root / "samples.csv"
        self.setup = root / "session-polar.setup.json"
        self.display = root / "session-display.display.json"
        self.setup.write_text(
            json.dumps(
                {
                    "windows_lsl_s": {
                        name: [native_clock(start, 2), native_clock(start + 1, 2)]
                        for name, start in (("low", 1), ("middle", 3), ("high", 5))
                    },
                }
            )
        )
        self.display.write_text(
            json.dumps(
                {
                    "polar_source_id": "session-polar",
                    "display_range": [-1, 2],
                    "max_polar_age_s": 0.3,
                }
            )
        )

    def make_recording(
        self,
        *,
        mismatch=False,
        clocks=True,
        feedback=None,
        corrected_available=True,
        depth_available=True,
        table_available=True,
        comparison_shift=0,
        mode="posture",
        compressed_margin=None,
        source_fault=None,
        record_from=0,
        output_hz=10,
    ):
        time = np.arange(221) / 10
        effort = np.interp(
            time,
            [0, 2, 3, 4, 5, 6, 8, 12, 16, 20, 22],
            [0, 0, 0.5, 0.5, 1, 1, 2.2, 2.2, -0.5, -0.5, 0.5],
        )
        force = 25 + np.where(effort < 0.5, -10, -20) * (effort - 0.5)
        ticks = np.arange(6.5 * output_hz, 22 * output_hz + 1) / output_hz
        polar_time = ticks + 0.025
        polar = np.interp(ticks, time, effort)
        polar[-1] = np.nan
        comparison = b""
        if feedback is not None:
            labels = COMPARISON_MODES[mode]
            baseline = polar + 0.2 * ((polar_time >= 8) & (polar_time <= 12))
            corrected = (
                polar + 0.3 * ((polar_time >= 16) & (polar_time <= 20))
                if corrected_available
                else np.full(len(polar), np.nan)
            )
            if mode == ORDER_BALANCED_MODE and source_fault == "middle unavailable":
                baseline[:] = np.nan
            if mode == "normal_midpoint":
                corrected = baseline - 0.125
            if mode in REST_GAIN_MODES:
                inference = native_clock(polar_time - 0.01, 2)
                gain_end = inference[0] - 0.1
                first = {
                    "start_s": gain_end - 30,
                    "stop_s": gain_end - 20,
                    "median": 0.42,
                    "ticks": 100,
                }
                start = inference[25]
                end = np.searchsorted(inference, start + 10)
                ticks = inference[25:end]
                during = baseline[25:end]
                recent = {
                    "start_s": start,
                    "stop_s": start + 10,
                    "median": float(np.median(during)),
                    "observed_at_s": inference[end],
                    "ticks": len(ticks),
                    "first_tick_s": ticks[0],
                    "last_tick_s": ticks[-1],
                    "max_tick_gap_s": max(np.diff(ticks)),
                }
                actions = [
                    {
                        "event": "started",
                        "start_s": start,
                        "inference_lsl_s": start,
                        "requested_lsl_s": start - 0.01,
                    },
                    {
                        "event": "applied",
                        "start_s": start,
                        "inference_lsl_s": inference[end],
                        "rest": recent,
                    },
                ]
                if mode in POSE_STEP_MODES:
                    actions[-1]["sideways_median"] = 0.0
                    actions.insert(0, {
                        "event": "pose_tracking_started",
                        "start_s": None,
                        "inference_lsl_s": inference[0],
                    })
                log = self.setup.with_name("session-polar.rests.jsonl")
                log.write_text(
                    "".join(json.dumps(a) + "\n" for a in actions), encoding="utf-8"
                )
                corrected = first["median"] + 1.3 * (baseline - first["median"])
                corrected[25:end] = np.nan
                corrected[end:] = first["median"] + 1.3 * (baseline[end:] - recent["median"])
            estimates = np.column_stack((baseline, corrected))
            if mode in POSTURE_SETUP_MODES:
                depth = polar + 0.1 if depth_available else np.full(len(polar), np.nan)
                if source_fault == "depth dropout":
                    depth[10] = np.nan
                estimates = np.column_stack((estimates, depth))
            if mode in (TWO_LEAN_SIZES_MODE, UPRIGHT_COMPARISON_MODE):
                table = polar + 0.15 if table_available else np.full(len(polar), np.nan)
                if source_fault == "table dropout":
                    table[10] = np.nan
                estimates = np.column_stack((estimates, table))
            if mode == UPRIGHT_COMPARISON_MODE:
                first = polar + .35 if source_fault != "first unavailable" else np.full(len(polar), np.nan)
                repeated = table.copy()
                if source_fault == "repeated mismatch":
                    repeated[10] += .2
                estimates = np.column_stack((estimates, first, repeated))
            if mode == "packet_short":
                estimates = np.column_stack(
                    (estimates, baseline + 0.1, corrected + 0.1)
                )
                if source_fault == "short dropout":
                    estimates[10, 2] = np.nan
            if mode in ("vibration", POSTURE_MODE, *POSE_STEP_MODES):
                vibration = corrected + 0.04
                vibration[10] = np.nan
                estimates = np.column_stack((estimates, vibration))
            if mode == POSTURE_MODE:
                estimates = np.column_stack((estimates, vibration - 0.03, vibration - 0.06))
                if source_fault == "posture half mismatch":
                    estimates[12, 3] -= 0.02
            if mode in POSE_STEP_MODES:
                side = np.where(np.arange(len(polar)) >= end + 10, 1.2, 0.0)
                vibration[end:] = 0.2 + 0.8 * side[end:]
                vibration[-1] = np.nan
                detector = ConfirmedPoseStep(coupling=0.8)
                stepped = []
                for i, (stamp, xyz, level) in enumerate(zip(inference, side, vibration, strict=True)):
                    if i in (0, end):
                        detector.reset(0.0)
                    stepped.append(detector.step(stamp, xyz, level))
                estimates = np.column_stack((baseline, corrected, vibration, stepped, side))
                if source_fault == "incorrect pose check":
                    estimates[-4, 3] -= 0.02
                if mode == POSE_MIDPOINT_MODE:
                    estimates = np.column_stack((estimates, estimates[:, 3] - 0.25))
                    if source_fault == "midpoint mismatch":
                        estimates[-4, 5] += 0.02
            polar = estimates[:, labels.index(feedback)].copy()
            comparison = xdf_stream(
                4,
                COMPARISON_TYPE,
                "session-polar-comparison",
                labels,
                polar_time[record_from:] + comparison_shift,
                estimates[record_from:],
            )
            setup = json.loads(self.setup.read_bytes())
            setup["comparison_source_id"] = "session-polar-comparison"
            setup[f"{mode}_check"] = {
                "feedback_mapping": feedback,
            }
            if mode == ORDER_BALANCED_MODE:
                setup[f"{mode}_check"].update(
                    comparison_channels=list(labels),
                    repeated_mark_weighting="equal_captures",
                    baseline_calibration=None
                    if source_fault == "middle unavailable"
                    else {},
                    endpoint_selection="first"
                    if corrected_available
                    else "unqualified",
                )
            if mode in POSTURE_SETUP_MODES:
                setup[f"{mode}_check"].update(
                    comparison_channels=list(labels),
                    depth_calibration={} if depth_available else None,
                )
            if mode in (TWO_LEAN_SIZES_MODE, UPRIGHT_COMPARISON_MODE):
                setup[f"{mode}_check"]["table_calibration"] = {} if table_available else None
            if mode == UPRIGHT_COMPARISON_MODE:
                setup[f"{mode}_check"].update(
                    first_upright={
                        "mapping": labels[0] if source_fault != "first unavailable" else None,
                        "calibration": {} if source_fault != "first unavailable" else None,
                    },
                    repeated_upright_mapping=labels[3],
                )
            if mode in REST_GAIN_MODES:
                setup[f"{mode}_check"].update(
                    comparison_channels=list(labels),
                    max_age_s=0.75,
                    rest_actions=log.name,
                    adjustment={
                        "gain": 1.3,
                        "gain_fit": {"tail_slope": 1.3},
                        "gain_setup": [gain_end - 20, gain_end],
                        "first_rest": first,
                        "recent_rest": first,
                        "pending_start_s": None,
                    },
                )
            if mode == POSTURE_MODE:
                setup[f"{mode}_check"]["posture_correction"] = {
                    "model": POSTURE_MODEL,
                    "weights": list(REPLAY_CHEST_WEIGHTS),
                    "smoothing_s": SMOOTH_S,
                }
            if mode in POSE_STEP_MODES:
                setup[f"{mode}_check"]["pose_step"] = {
                    "model": POSE_STEP_MODEL,
                    "training_window": "uncued_rest",
                    "side_axis": [0.0, 1.0, 0.0],
                    "side_span": 0.05,
                    "coupling": 0.8,
                    "first_rest_side": 0.0,
                }
            if mode == POSE_MIDPOINT_MODE:
                setup[f"{mode}_check"]["pose_midpoint"] = {"p10_p90": [0.5, 1.0], "shift": -0.25}
            if mode in ("projection_matched", "stage_centers", "pause_augmented", "normal_midpoint", "hold_stable"):
                setup[f"{mode}_check"]["comparison_channels"] = list(labels)
            if mode == "normal_midpoint":
                setup[f"{mode}_check"]["parameters"] = {"normal_output_shift": -0.125}
            if mode == "hold_stable":
                setup[f"{mode}_check"].update(
                    parameters={"normal_output_shift": -0.125}, static_level_radius_setup_spans=0.05
                )
            if mode == "packet_short":
                setup[f"{mode}_check"]["comparison_channels"] = list(labels)
                setup["output_hz"] = output_hz
            if mode not in OSC_MODES:
                setup[f"{mode}_check"]["corrected_calibration"] = (
                    {} if corrected_available else None
                )
            self.setup.write_text(json.dumps(setup), encoding="utf-8")
        shown = np.clip(polar, -1, 2)
        display_flags = (shown != polar).astype(float)
        if compressed_margin is not None:
            above = polar > 2
            distance = polar[above] - 2
            shown[above] = 2 + distance / (1 + distance / compressed_margin)
            display_flags[:] = 0
        display_flags[~np.isfinite(polar)] = np.nan
        linked = native_clock(polar_time, 3)
        linked[~np.isfinite(polar)] = np.nan
        if mismatch:
            linked[30] += 0.02
        missing = np.full(len(polar), np.nan)
        inference = native_clock(polar_time - 0.01, 2)
        sample, receipt = missing, missing
        if mode in REST_GAIN_MODES:
            receipt = native_clock(polar_time - 0.05, 2)
            receipt[-1] = np.nan  # Fresh output stops when the packet source is lost.
            sample = receipt.copy()
            # Tick 30 is inside the explicit rest: the parent is finite, the
            # chosen adjusted output is blank. Its parent must still be fresh.
            if source_fault == "missing":
                sample[30] = receipt[30] = np.nan
            elif source_fault == "stale":
                sample[:31] = receipt[:31] = inference[:31] - 0.8
            elif source_fault == "future":
                sample[30] = receipt[30] = inference[30] + 0.01
            elif source_fault == "proxy":
                sample[30] += 0.01
            elif source_fault == "inference":
                inference[30] = native_clock(polar_time[30] + 0.05, 2)
        self.xdf.write_bytes(
            b"XDF:"
            + xdf_chunk(1, b"<info><version>1.0</version></info>")
            + xdf_stream(
                1,
                "Respiration",
                "belt",
                ("Force",),
                time,
                force[:, None],
                clocks=clocks,
            )
            + xdf_stream(
                2,
                "PolarControl",
                "session-polar",
                OUTLET_LABELS,
                polar_time[record_from:],
                np.column_stack((polar, sample, receipt, inference))[record_from:],
            )
            + xdf_stream(
                3,
                "PolarDisplay",
                "session-display",
                DISPLAY_CHANNELS,
                polar_time[record_from:] + 0.017,
                np.column_stack((shown, display_flags, linked))[record_from:],
            )
            + comparison
        )

    def export(self):
        return export_xdf(self.xdf, self.setup, self.display, self.samples, 0.005)

    def test_scored_export_keeps_scale_dropout_and_observed_delay(self):
        self.make_recording()
        report = self.export()
        self.assertEqual(report["linked_display_frames"], 155)
        self.assertEqual(
            report["vernier_force_anchors"], {"low": 30, "middle": 25, "high": 15}
        )
        samples = load_samples(self.samples)
        np.testing.assert_allclose(
            samples["vernier"][:, 0], np.arange(221) / 10, atol=1e-12
        )
        np.testing.assert_allclose(
            samples["display"][:, 0] - samples["polar"][:, 0], 0.017
        )
        self.assertTrue(np.isnan(samples["display"][-1, 1]))
        self.assertTrue(np.isnan(samples["polar"][-1, 1]))
        self.assertAlmostEqual(max(samples["vernier"][:, 1]), 2.2)
        self.assertAlmostEqual(min(samples["vernier"][:, 1]), -0.5)
        block = {
            "name": "box",
            "condition": "synthetic",
            "start_s": 6.5,
            "end_s": 21,
            "events": [
                {
                    "kind": "hold",
                    "label": "high",
                    "start_s": 8,
                    "end_s": 12,
                    "airflow_verified": False,
                }
            ],
        }
        result = score(samples, [block], settle=0.25, max_age=0.2, min_excursion=0.1)
        hold = result["blocks"][0]["events"][0]["outputs"]
        self.assertLess(hold["polar"]["level_mae"], 1e-12)
        self.assertAlmostEqual(hold["display"]["level_mae"], 0.2)
        self.assertGreater(result["blocks"][0]["waveforms"]["polar"]["signed_r"], 0.99)

    def test_compressed_session_scores_the_dot_displacement_separately_from_raw(self):
        self.make_recording(compressed_margin=1.5)
        sidecar = json.loads(self.display.read_bytes())
        sidecar.update(
            display_range=[-2.5, 3.5],
            linear_range=[-1, 2],
            display_mapping="compressed",
            raw_ruler_spans=6,
        )
        self.display.write_text(json.dumps(sidecar), encoding="utf-8")
        report = self.export()
        self.assertEqual(report["display_range"], [-2.5, 3.5])
        self.assertEqual(report["raw_ruler_spans"], 6)
        samples = load_samples(self.samples)
        high = (samples["display"][:, 0] > 8.1) & (samples["display"][:, 0] < 12)
        np.testing.assert_allclose(samples["polar"][high, 1], 2.2)
        np.testing.assert_allclose(samples["display"][high, 1], 2.176470588235294)
        self.assertFalse(samples["display"][high, 2].any())
        self.assertTrue(np.isnan(samples["display"][-1, 1]))

    def test_export_reconstructs_the_recorded_outer_margin(self):
        self.make_recording(compressed_margin=0.25)
        sidecar = json.loads(self.display.read_bytes())
        sidecar.update(
            display_range=[-1.25, 2.25],
            linear_range=[-1, 2],
            display_mapping="compressed",
            raw_ruler_spans=6,
            outer_margin_spans=0.25,
        )
        self.display.write_text(json.dumps(sidecar), encoding="utf-8")
        report = self.export()
        self.assertEqual(report["outer_margin_spans"], 0.25)
        self.assertEqual(report["display_range"], [-1.25, 2.25])
        samples = load_samples(self.samples)
        high = (samples["display"][:, 0] > 8.1) & (samples["display"][:, 0] < 12)
        np.testing.assert_allclose(samples["display"][high, 1], 2.111111111111111)

    def test_wrong_mapping_or_viewport_cannot_relabel_legacy_clipped_samples(self):
        self.make_recording()
        sidecar = json.loads(self.display.read_bytes())
        sidecar.update(linear_range=[-1, 2], display_mapping="compressed")
        self.display.write_text(json.dumps(sidecar), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "viewport"):
            self.export()
        sidecar.update(display_range=[-2.5, 3.5])
        self.display.write_text(json.dumps(sidecar), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "ruler span"):
            self.export()
        sidecar.update(raw_ruler_spans=6)
        self.display.write_text(json.dumps(sidecar), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "displayed frame disagrees"):
            self.export()
        self.assertFalse(self.samples.exists())

    def test_requires_clock_offsets_and_a_unique_link_from_display_to_polar(self):
        for problem, message in (
            ({"clocks": False}, "XDF clock offsets"),
            ({"mismatch": True}, "link to one recorded Polar emission"),
        ):
            with self.subTest(problem=problem):
                self.make_recording(**problem)
                with self.assertRaisesRegex(ValueError, message):
                    export_xdf(self.xdf, self.setup, self.display, self.samples, 0.005)
                self.assertFalse(self.samples.exists())

    def test_comparison_scores_the_same_high_and_low_holds_for_both_mappings(self):
        self.assert_comparison_scores_holds("posture")

    def test_magnitude_comparison_scores_the_same_holds_as_the_displayed_mapping(self):
        self.assert_comparison_scores_holds("magnitude")

    def test_packet_lead_scores_holds_with_one_shared_calibration(self):
        self.assert_comparison_scores_holds("packet")

    def test_short_packet_mode_scores_all_four_on_the_same_hold_windows(self):
        self.assert_comparison_scores_holds("packet_short")

    def test_short_packet_export_keeps_all_fifty_hz_emissions_and_display_links(self):
        labels = COMPARISON_MODES["packet_short"]
        self.make_recording(feedback=labels[-1], mode="packet_short", output_hz=50)
        report = self.export()
        self.assertEqual(report["linked_display_frames"], 775)
        self.assertEqual(report["packet_short_comparison"]["feedback_mapping"], labels[-1])
        samples = load_samples(self.samples)
        np.testing.assert_allclose(np.diff(samples["polar"][:, 0]), 0.02, atol=1e-10)
        np.testing.assert_allclose(samples["polar"], samples[labels[-1]])
        for label in labels:
            np.testing.assert_array_equal(samples["polar"][:, 0], samples[label][:, 0])
            self.assertTrue(np.isnan(samples[label][-1, 1]))

    def test_short_packet_export_rejects_dropouts_in_an_alternate_column(self):
        labels = COMPARISON_MODES["packet_short"]
        self.make_recording(
            feedback=labels[-1], mode="packet_short", source_fault="short dropout"
        )
        with self.assertRaisesRegex(ValueError, "dropout mask"):
            self.export()

    def test_two_breath_levels_score_the_same_holds_as_the_selected_gain(self):
        self.assert_comparison_scores_holds("two_breath")

    def test_projection_matched_levels_score_holds_as_the_selected_timing_output(self):
        self.assert_comparison_scores_holds("projection_matched")

    def test_rest_adjusted_levels_score_the_same_holds_as_the_selected_midpoint(self):
        self.assert_comparison_scores_holds("stage_centers")

    def test_pause_adjusted_levels_score_holds_as_the_selected_timing_output(self):
        self.assert_comparison_scores_holds("pause_augmented")

    def test_hold_stable_scores_both_readouts_and_requires_channel_order(self):
        self.assert_comparison_scores_holds("hold_stable")
        self.check_required_channel_order("hold_stable")

    def test_hold_stable_exports_parent_selection_and_checks_radius(self):
        self.make_recording(feedback="polar_stage_normal_center", mode="hold_stable")
        self.assertEqual(self.export()["hold_stable_comparison"]["feedback_mapping"], "polar_stage_normal_center")
        setup = json.loads(self.setup.read_bytes())
        setup["hold_stable_check"]["static_level_radius_setup_spans"] = 0.1
        self.setup.write_text(json.dumps(setup))
        with self.assertRaisesRegex(ValueError, "fixed radius"):
            self.export()

    def test_rest_gain_export_verifies_emissions_and_separates_operator_moves(self):
        labels = COMPARISON_MODES["rest_gain"]
        for selected in labels:
            with self.subTest(selected=selected):
                self.make_recording(feedback=selected, mode="rest_gain")
                report = self.export()["rest_gain_comparison"]
                self.assertEqual(report["feedback_mapping"], selected)
                self.assertEqual(
                    [a["event"] for a in report["actions"]], ["started", "applied"]
                )
                self.assertEqual(
                    report["parent_samples"], report["adjusted_samples"] + 100
                )
                samples = load_samples(self.samples)
                np.testing.assert_array_equal(
                    samples["polar_rest_gain_epoch"][:, 1], [1, 0, 2]
                )
                self.assertEqual(
                    np.isfinite(samples["polar"][25, 1]), selected == labels[0]
                )
                blocks = [
                    {
                        "name": "window",
                        "condition": "synthetic",
                        "start_s": a,
                        "end_s": b,
                    }
                    for a, b in [(7, 8), (8, 21), (11, 12), (20, 21)]
                ]
                results = score(
                    samples, blocks, settle=0, max_age=0.25, min_excursion=0.1
                )["blocks"]
                self.assertEqual(
                    [r.get("rest_gain_calibration_revision") for r in results],
                    [1, None, None, 2],
                )
                self.assertTrue(all("unscored_reason" in r for r in results[1:3]))
                self.samples.unlink()

    def test_vibration_exports_the_live_mapping_and_retains_rest_revisions(self):
        labels = COMPARISON_MODES["vibration"]
        self.make_recording(feedback=labels[2], mode="vibration")
        report = self.export()["vibration_comparison"]
        self.assertEqual(report["feedback_mapping"], labels[2])
        samples = load_samples(self.samples)
        np.testing.assert_array_equal(samples[REST_GAIN_EPOCH][:, 1], [1, 0, 2])
        np.testing.assert_equal(samples[labels[2]][:, 1], samples["polar"][:, 1])
        self.assertTrue(np.isnan(samples[labels[2]][10, 1]))
        self.assertTrue(np.isfinite(samples[labels[1]][10, 1]))
        self.assertTrue(np.isnan(samples[labels[2]][25, 1]))
        blocks = [{"name": "hold", "condition": "synthetic", "start_s": 20, "end_s": 21}]
        result = score(samples, blocks, settle=0, max_age=0.25, min_excursion=0.1)["blocks"][0]
        self.assertEqual(result["rest_gain_calibration_revision"], 2)
        self.assertIn(labels[2], result["waveforms"])

    def test_posture_export_exports_both_strengths_and_scores_the_displayed_mapping(self):
        labels = COMPARISON_MODES[POSTURE_MODE]
        self.make_recording(feedback=labels[3], mode=POSTURE_MODE)
        report = self.export()[f"{POSTURE_MODE}_comparison"]
        self.assertEqual(report["feedback_mapping"], labels[3])
        samples = load_samples(self.samples)
        np.testing.assert_array_equal(samples[labels[3]][:, 1], samples["polar"][:, 1])
        np.testing.assert_array_equal(samples[REST_GAIN_EPOCH][:, 1], [1, 0, 2])
        self.assertTrue(np.isnan(samples[labels[4]][10, 1]))
        self.assertTrue(np.isnan(samples[labels[4]][25, 1]))
        test = [{"name": "hold", "condition": "synthetic", "start_s": 20, "end_s": 21}]
        result = score(samples, test, settle=0, max_age=0.25, min_excursion=0.1)["blocks"][0]
        self.assertEqual(result["rest_gain_calibration_revision"], 2)
        self.assertTrue(set(labels).issubset(result["waveforms"]))

    def test_posture_export_rejects_mismatched_correction_strengths(self):
        labels = COMPARISON_MODES[POSTURE_MODE]
        self.make_recording(feedback=labels[4], mode=POSTURE_MODE, source_fault="posture half mismatch")
        with self.assertRaisesRegex(ValueError, "half-strength output"):
            self.export()

    def test_sideways_step_export_replays_the_held_half_correction(self):
        labels = COMPARISON_MODES[POSE_STEP_MODE]
        self.make_recording(feedback=POSE_STEP_LEVEL, mode=POSE_STEP_MODE)
        report = self.export()[f"{POSE_STEP_MODE}_comparison"]
        samples = load_samples(self.samples)
        half = samples[POSE_STEP_LEVEL][:, 1]
        self.assertEqual(report["feedback_mapping"], POSE_STEP_LEVEL)
        self.assertEqual(report["verified_pose_ticks"], int(np.isfinite(half).sum()))
        np.testing.assert_array_equal(half, samples["polar"][:, 1])
        np.testing.assert_array_equal(samples[REST_GAIN_EPOCH][:, 1], [1, 0, 2])
        self.assertNotIn(POSE_STEP_SIDE, samples)
        self.assertAlmostEqual(samples[labels[2]][-2, 1] - half[-2], 0.48)
        blocks = [{"name": "hold", "condition": "synthetic", "start_s": 20, "end_s": 21}]
        result = score(samples, blocks, settle=0, max_age=0.25, min_excursion=0.1)["blocks"][0]
        self.assertIn(POSE_STEP_LEVEL, result["waveforms"])

    def test_sideways_step_export_rejects_tampering_and_missing_start(self):
        self.make_recording(feedback=POSE_STEP_LEVEL, mode=POSE_STEP_MODE, source_fault="incorrect pose check")
        with self.assertRaisesRegex(ValueError, "feedback disagrees with the verified replay"):
            self.export()
        self.make_recording(feedback=POSE_STEP_LEVEL, mode=POSE_STEP_MODE, record_from=4)
        with self.assertRaisesRegex(ValueError, "first sideways-step inference tick"):
            self.export()

    def test_midpoint_export_and_score_preserve_both_same_tick_readouts(self):
        self.make_recording(feedback=POSE_MIDPOINT_LEVEL, mode=POSE_MIDPOINT_MODE)
        result = self.export()[f"{POSE_MIDPOINT_MODE}_comparison"]
        samples = load_samples(self.samples)
        self.assertEqual(result["feedback_mapping"], POSE_MIDPOINT_LEVEL)
        np.testing.assert_array_equal(samples[POSE_MIDPOINT_LEVEL][:, 1], samples["polar"][:, 1])
        np.testing.assert_array_equal(samples[POSE_STEP_LEVEL][:, 1] - 0.25, samples[POSE_MIDPOINT_LEVEL][:, 1])
        blocks = [{"name": "hold", "condition": "synthetic", "start_s": 20, "end_s": 21}]
        report = score(samples, blocks, settle=0, max_age=0.25, min_excursion=0.1)
        self.assertIn(POSE_MIDPOINT_LEVEL, report["blocks"][0]["waveforms"])
        self.assertIn(POSE_STEP_LEVEL, report["blocks"][0]["waveforms"])

    def test_midpoint_export_rejects_an_offset_that_changes_during_tracking(self):
        self.make_recording(
            feedback=POSE_MIDPOINT_LEVEL, mode=POSE_MIDPOINT_MODE, source_fault="midpoint mismatch"
        )
        with self.assertRaisesRegex(ValueError, "disagrees with its fixed Polar offset"):
            self.export()

    def test_sideways_step_export_checks_the_logged_sideways_rest_anchor(self):
        self.make_recording(feedback=POSE_STEP_LEVEL, mode=POSE_STEP_MODE)
        log = self.setup.with_name("session-polar.rests.jsonl")
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        applied = next(row for row in rows if row["event"] == "applied")
        applied["sideways_median"] += 0.01
        log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "sideways rest disagrees with its recorded median"):
            self.export()

    def test_rest_gain_export_rejects_unlogged_or_changed_adjustments(self):
        self.make_recording(feedback="polar_stage_normal_center", mode="rest_gain")
        log = self.setup.with_name("session-polar.rests.jsonl")
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        log.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "levels disagree"):
            self.export()
        rows[1]["rest"]["median"] += 0.1
        log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "recorded Polar samples"):
            self.export()
        log.unlink()
        with self.assertRaises(FileNotFoundError):
            self.export()
        self.assertFalse(self.samples.exists())

    def test_rest_gain_export_requires_causal_receipts_even_while_adjusted_is_blank(self):
        for defect in ("missing", "stale", "future", "proxy", "inference"):
            with self.subTest(defect=defect):
                self.make_recording(feedback="polar_rest_gain", mode="rest_gain", source_fault=defect)
                with self.assertRaisesRegex(ValueError, "OSC receipt"):
                    self.export()
                self.assertFalse(self.samples.exists())

    def test_partial_rest_gain_xdf_and_missing_revision_rows(self):
        for first_tick, expected in ((0, [1, 0, 2]), (70, [0, 2]), (130, [2])):
            with self.subTest(first_tick=first_tick):
                self.make_recording(feedback="polar_rest_gain", mode="rest_gain", record_from=first_tick)
                self.export()
                samples = load_samples(self.samples)
                epochs = samples[REST_GAIN_EPOCH]
                np.testing.assert_array_equal(epochs[:, 1], expected)
                block = {"name": "last armed", "condition": "synthetic", "start_s": 20, "end_s": 21}
                def check():
                    return score(samples, [block], settle=0, max_age=0.25, min_excursion=0.1)
                self.assertEqual(check()["blocks"][0]["rest_gain_calibration_revision"], 2)
                if first_tick == 0:
                    for missing in ([1], [1, 2], [2]):
                        samples[REST_GAIN_EPOCH] = np.delete(epochs, missing, axis=0)
                        with self.assertRaisesRegex(ValueError, "calibration revisions"):
                            check()
                self.samples.unlink()

    def test_normal_midpoint_export_checks_each_pair_and_its_frozen_offset(self):
        mode = "normal_midpoint"
        labels = COMPARISON_MODES[mode]
        self.make_recording(feedback=labels[1], mode=mode)
        self.assertEqual(self.export()[f"{mode}_comparison"]["feedback_mapping"], labels[1])
        samples = load_samples(self.samples)
        np.testing.assert_array_equal(samples[labels[0]][:, 1] - .125, samples[labels[1]][:, 1])
        setup = json.loads(self.setup.read_bytes())
        setup[f"{mode}_check"]["parameters"]["normal_output_shift"] = .125
        self.setup.write_text(json.dumps(setup))
        with self.assertRaisesRegex(ValueError, "fixed setup offset"):
            self.export()

    def test_rest_adjusted_export_requires_the_recorded_midpoint_order(self):
        self.check_required_channel_order("stage_centers")

    def test_pause_augmented_export_requires_the_recorded_peer_order(self):
        self.check_required_channel_order("pause_augmented")

    def check_required_channel_order(self, mode):
        labels = COMPARISON_MODES[mode]
        self.make_recording(feedback=labels[0], mode=mode)
        original = json.loads(self.setup.read_bytes())
        for channels in (None, list(reversed(labels))):
            with self.subTest(channels=channels):
                setup = original.copy()
                fields = original[f"{mode}_check"].copy()
                if channels is None:
                    del fields["comparison_channels"]
                else:
                    fields["comparison_channels"] = channels
                setup[f"{mode}_check"] = fields
                self.setup.write_text(json.dumps(setup))
                with self.assertRaisesRegex(ValueError, "sidecar comparison channels"):
                    self.export()

    def test_projection_matched_export_rejects_reversed_sidecar_channel_order(self):
        labels = COMPARISON_MODES["projection_matched"]
        self.make_recording(feedback=labels[0], mode="projection_matched")
        setup = json.loads(self.setup.read_bytes())
        setup["projection_matched_check"]["comparison_channels"].reverse()
        self.setup.write_text(json.dumps(setup))
        with self.assertRaisesRegex(ValueError, "sidecar comparison channels"):
            self.export()

    def test_failed_setup_cannot_supply_a_reference_for_export(self):
        self.make_recording()
        self.setup.write_text('{"status": "setup_failed"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "failed Polar setup"):
            self.export()

    def assert_comparison_scores_holds(self, mode):
        labels = COMPARISON_MODES[mode]
        self.make_recording(feedback=labels[1], mode=mode)
        report = self.export()
        comparison = report[f"{mode}_comparison"]
        self.assertEqual(comparison["feedback_mapping"], labels[1])
        self.assertLess(comparison["max_clock_mismatch_s"], 1e-10)
        samples = load_samples(self.samples)
        for variant in labels:
            np.testing.assert_array_equal(
                samples[variant][:, 0], samples["polar"][:, 0]
            )
            self.assertTrue(np.isnan(samples[variant][-1, 1]))
        events = [
            {
                "kind": "hold",
                "label": label,
                "start_s": start,
                "end_s": end,
                "airflow_verified": True,
            }
            for label, start, end in (("high", 8, 12), ("low", 16, 20))
        ]
        result = score(
            samples,
            [
                {
                    "name": "box",
                    "condition": "synthetic",
                    "start_s": 6.5,
                    "end_s": 21,
                    "events": events,
                }
            ],
            settle=0.25,
            max_age=0.2,
            min_excursion=0.1,
        )
        high, low = result["blocks"][0]["events"]
        self.assertAlmostEqual(high[f"{mode}_corrected_minus_direct_mae"], -0.2)
        self.assertAlmostEqual(low[f"{mode}_corrected_minus_direct_mae"], 0.3)
        self.assertEqual(low["outputs"][labels[1]], low["outputs"]["polar"])

    def test_comparison_rejects_an_active_mapping_that_disagrees_with_the_recording(
        self,
    ):
        self.make_recording(feedback=COMPARISON_LEVELS[0])
        setup = json.loads(self.setup.read_bytes())
        setup["posture_check"]["feedback_mapping"] = COMPARISON_LEVELS[1]
        self.setup.write_text(json.dumps(setup), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "disagrees with the active mapping"):
            self.export()
        self.assertFalse(self.samples.exists())

    def test_comparison_rejects_ticks_outside_the_qualified_clock_tolerance(self):
        self.make_recording(feedback=COMPARISON_LEVELS[0], comparison_shift=0.02)
        with self.assertRaisesRegex(ValueError, "share every original emission tick"):
            self.export()
        self.assertFalse(self.samples.exists())

    def test_balanced_posture_exports_depth_and_both_same_tick_comparators(self):
        chosen = BALANCED_POSTURE_LEVELS[2]
        self.make_recording(
            feedback=chosen, mode=BALANCED_POSTURE_MODE, corrected_available=False
        )
        report = self.export()[f"{BALANCED_POSTURE_MODE}_comparison"]
        samples = load_samples(self.samples)
        self.assertEqual(report["feedback_mapping"], chosen)
        self.assertTrue(report["depth_correction_available"])
        self.assertFalse(report[f"{BALANCED_POSTURE_MODE}_corrected_available"])
        np.testing.assert_array_equal(samples[chosen], samples["polar"])
        blocks = [{"name": "hold", "condition": "synthetic", "start_s": 9, "end_s": 12}]
        scored = score(samples, blocks, settle=0, max_age=0.25, min_excursion=0.1)
        self.assertTrue(set(BALANCED_POSTURE_LEVELS) <= scored["blocks"][0]["waveforms"].keys())

    def test_balanced_posture_distinguishes_unavailable_fit_from_dropout(self):
        chosen = BALANCED_POSTURE_LEVELS[0]
        self.make_recording(
            feedback=chosen, mode=BALANCED_POSTURE_MODE, source_fault="depth dropout"
        )
        with self.assertRaisesRegex(ValueError, "disagrees with its depth calibration"):
            self.export()
        self.make_recording(feedback=chosen, mode=BALANCED_POSTURE_MODE, depth_available=False)
        report = self.export()[f"{BALANCED_POSTURE_MODE}_comparison"]
        self.assertFalse(report["depth_correction_available"])
        self.assertTrue(np.isnan(load_samples(self.samples)[BALANCED_POSTURE_LEVELS[2]][:, 1]).all())

    def test_two_lean_sizes_export_checks_table_presence_and_same_tick_values(self):
        chosen = TWO_LEAN_SIZES_LEVELS[3]
        self.make_recording(feedback=chosen, mode=TWO_LEAN_SIZES_MODE, depth_available=False)
        report = self.export()[f"{TWO_LEAN_SIZES_MODE}_comparison"]
        self.assertTrue(report["table_correction_available"])
        self.assertFalse(report["depth_correction_available"])
        samples = load_samples(self.samples)
        np.testing.assert_array_equal(samples[chosen], samples["polar"])
        self.make_recording(
            feedback=TWO_LEAN_SIZES_LEVELS[0], mode=TWO_LEAN_SIZES_MODE, table_available=False
        )
        self.samples = self.samples.with_name("unavailable.csv")
        report = self.export()[f"{TWO_LEAN_SIZES_MODE}_comparison"]
        self.assertFalse(report["table_correction_available"])
        self.assertTrue(np.isnan(load_samples(self.samples)[chosen][:, 1]).all())
        self.make_recording(
            feedback=TWO_LEAN_SIZES_LEVELS[0], mode=TWO_LEAN_SIZES_MODE, source_fault="table dropout"
        )
        with self.assertRaisesRegex(ValueError, "disagrees with its table calibration"):
            self.export()

    def test_export_identifies_a_qualified_robust_table(self):
        chosen = TWO_LEAN_SIZES_LEVELS[3]
        self.make_recording(feedback=chosen, mode=TWO_LEAN_SIZES_MODE)
        setup = json.loads(self.setup.read_bytes())
        fallback = {"status": "selected", "validation": {"repeat_constraints_passed": True}}
        setup[f"{TWO_LEAN_SIZES_MODE}_check"]["robust_lean_fallback"] = fallback
        self.setup.write_text(json.dumps(setup), encoding="utf-8")
        report = self.export()[f"{TWO_LEAN_SIZES_MODE}_comparison"]
        self.assertEqual(report["feedback_mapping"], chosen)
        self.assertEqual(report["robust_lean_fallback_status"], "selected")
        fallback["validation"]["repeat_constraints_passed"] = False
        self.setup.write_text(json.dumps(setup), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "robust lean fit.*repeat check"):
            self.export()

    def test_upright_comparison_exports_and_scores_both_setups_on_one_clock(self):
        mode = UPRIGHT_COMPARISON_MODE
        first, repeated = COMPARISON_MODES[mode][-2:]
        self.make_recording(feedback=repeated, mode=mode)
        report = self.export()[f"{mode}_comparison"]
        self.assertEqual(report["feedback_mapping"], repeated)
        self.assertEqual(report["repeated_upright_mapping"], TWO_LEAN_SIZES_LEVELS[3])
        samples = load_samples(self.samples)
        np.testing.assert_array_equal(samples[first][:, 0], samples[repeated][:, 0])
        np.testing.assert_array_equal(samples[repeated], samples["polar"])
        blocks = [{
            "name": "one take", "condition": "upright", "start_s": 8, "end_s": 12,
            "events": [{"kind": "hold", "label": "high", "start_s": 8, "end_s": 12, "airflow_verified": True}],
        }]
        comparison = score(samples, blocks, settle=.25, max_age=.3, min_excursion=.1)
        hold = comparison["blocks"][0]["events"][0]
        self.assertAlmostEqual(hold["repeated_minus_first_upright_hold_mae"], -.2)

        self.make_recording(feedback=repeated, mode=mode, source_fault="first unavailable")
        self.samples = self.samples.with_name("first-unavailable.csv")
        self.assertFalse(self.export()[f"{mode}_comparison"]["first_upright_available"])
        self.assertTrue(np.isnan(load_samples(self.samples)[first][:, 1]).all())
        self.make_recording(feedback=repeated, mode=mode, source_fault="repeated mismatch")
        with self.assertRaisesRegex(ValueError, "Repeated upright feedback disagrees"):
            self.export()

    def test_comparison_distinguishes_an_unavailable_correction_from_direct_feedback(
        self,
    ):
        self.make_recording(feedback=COMPARISON_LEVELS[0], corrected_available=False)
        report = self.export()
        self.assertFalse(report["posture_comparison"]["posture_corrected_available"])
        samples = load_samples(self.samples)
        self.assertTrue(np.isnan(samples[COMPARISON_LEVELS[1]][:, 1]).all())
        with self.assertRaisesRegex(ValueError, "independent airflow"):
            self.add_review_streams()
            draft_review(
                self.xdf,
                "session-markers",
                self.xdf.with_name("review"),
                0.005,
                "session-polar-comparison",
                COMPARISON_LEVELS[1],
            )

    def test_reverse_order_exports_and_scores_qualified_and_missing_estimates(self):
        mode = ORDER_BALANCED_MODE
        middle, endpoint = COMPARISON_MODES[mode]
        self.make_recording(feedback=endpoint, mode=mode)
        report = self.export()[f"{mode}_comparison"]
        self.assertEqual(report["endpoint_selection"], "first")
        self.assertEqual(report["repeated_mark_weighting"], "equal_captures")
        samples = load_samples(self.samples)
        np.testing.assert_array_equal(samples[middle][:, 0], samples[endpoint][:, 0])
        np.testing.assert_array_equal(samples[endpoint], samples["polar"])
        blocks = [
            {
                "name": "one take",
                "condition": "upright",
                "start_s": 8,
                "end_s": 12,
                "events": [
                    {
                        "kind": "hold",
                        "label": "high",
                        "start_s": 8,
                        "end_s": 12,
                        "airflow_verified": True,
                    }
                ],
            }
        ]
        comparison = score(samples, blocks, settle=0.25, max_age=0.3, min_excursion=0.1)
        hold = comparison["blocks"][0]["events"][0]
        self.assertAlmostEqual(hold["endpoint_minus_middle_checked_hold_mae"], -0.2)

        self.make_recording(feedback=middle, mode=mode, corrected_available=False)
        self.samples = self.samples.with_name("unqualified-endpoints.csv")
        self.assertEqual(
            self.export()[f"{mode}_comparison"]["endpoint_selection"], "unqualified"
        )
        self.assertTrue(np.isnan(load_samples(self.samples)[endpoint][:, 1]).all())
        setup = json.loads(self.setup.read_bytes())
        setup[f"{mode}_check"]["endpoint_selection"] = "second"
        self.setup.write_text(json.dumps(setup), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Upright range qualification"):
            self.export()

        self.make_recording(
            feedback=endpoint, mode=mode, source_fault="middle unavailable"
        )
        self.samples = self.samples.with_name("unavailable-middle.csv")
        self.assertFalse(
            self.export()[f"{mode}_comparison"]["middle_checked_available"]
        )
        self.assertTrue(np.isnan(load_samples(self.samples)[middle][:, 1]).all())

    def add_review_streams(
        self, *, incomplete=False, sequence_gap=False, flow_gap=None, box=False
    ):
        times = [6.5, 6.7, 7.8, 12.1, 12.2, 15, 21, 21.1]
        commands = [
            "block voluntary box",
            "cue choose upper hold",
            "hold high",
            "end",
            "transition return",
            "end",
            "end",
            "complete",
        ]
        if box:
            commands[1] = "box-start pair-a smaller"
        if incomplete:
            times, commands = times[:-1], commands[:-1]
        sequence = [
            index + 1 + (1 if sequence_gap and index >= 2 else 0)
            for index in range(len(commands))
        ]
        events = [
            [json.dumps({"sequence": index, "command": command})]
            for index, command in zip(sequence, commands, strict=True)
        ]
        air_time = np.arange(221) / 10
        airflow = np.where((air_time >= 8) & (air_time <= 12), 0.0, 0.15)
        if flow_gap is not None:
            start, end = flow_gap
            airflow[(air_time >= start) & (air_time <= end)] = np.nan
        with self.xdf.open("ab") as file:
            file.write(
                xdf_stream(
                    5,
                    STREAM_TYPE,
                    "session-markers",
                    (CHANNEL,),
                    times,
                    events,
                    strings=True,
                )
            )
            file.write(
                xdf_stream(
                    6, "Flow", "session-airflow", ("L/s",), air_time, airflow[:, None]
                )
            )

    def test_blinded_xdf_review_feeds_observed_events_into_the_scorer(self):
        self.make_recording()
        self.add_review_streams(box=True)
        export_audit = self.export()
        root = self.xdf.with_name("review")
        draft_review(self.xdf, "session-markers", root, 0.005, "session-airflow", "L/s")
        with (root / "reference.csv").open(newline="", encoding="utf-8") as file:
            self.assertEqual(
                {row["source"] for row in csv.DictReader(file)},
                {"airflow", "vernier_force_n"},
            )
        draft_path = root / "review.json"
        events = root / "events.json"
        with self.assertRaisesRegex(ValueError, "explicit review decision"):
            finalize(root, events)
        self.assertFalse(events.exists())
        draft = json.loads(draft_path.read_bytes())
        hold, release = draft["review_blocks"][0]["opportunities"]
        self.assertAlmostEqual(hold["start_mark_s"], 7.8)
        hold["review"] = {
            "status": "accepted",
            "start_s": 8,
            "end_s": 12,
            "airflow_verified": True,
        }
        release["review"] = {"status": "rejected"}
        draft_path.write_text(json.dumps(draft), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "qualified maximum airflow gap"):
            finalize(root, events)
        self.assertFalse(events.exists())
        finalize(root, events, max_airflow_gap_s=0.11)
        annotations = json.loads(events.read_bytes())
        blocks = annotations["blocks"]
        box = blocks[0]["box_depth"]
        self.assertEqual(
            (box["pair_id"], box["requested_depth"]), ("pair-a", "smaller")
        )
        self.assertAlmostEqual(box["cue_s"], 6.7)
        self.assertEqual(
            annotations["recording"]["xdf_sha256"],
            export_audit["recording"]["xdf_sha256"],
        )
        self.assertEqual(blocks[0]["rejected_opportunities"][0]["label"], "return")
        self.assertEqual(len(blocks[0]["events"]), 1)
        self.assertEqual(blocks[0]["events"][0]["start_s"], 8)
        coverage = blocks[0]["events"][0]["airflow_coverage"]
        self.assertGreaterEqual(coverage["samples"], 39)
        self.assertAlmostEqual(coverage["max_gap_s"], 0.1)
        self.assertEqual(coverage["allowed_gap_s"], 0.11)
        result = score(
            load_samples(self.samples),
            blocks,
            settle=0.25,
            max_age=0.2,
            min_excursion=0.1,
        )
        tested_hold = result["blocks"][0]["events"][0]
        self.assertTrue(tested_hold["airflow_verified"])
        self.assertEqual(tested_hold["airflow_coverage"], coverage)
        self.assertAlmostEqual(tested_hold["outputs"]["display"]["level_mae"], 0.2)

        audit_path = root / "export-audit.json"
        audit_path.write_text(json.dumps(export_audit), encoding="utf-8")
        command = [
            sys.executable,
            str(Path(__file__).with_name("score_wearer_control.py")),
            str(self.samples),
            str(events),
            "--export-audit",
            str(audit_path),
            "--settle-s",
            "0.25",
            "--max-age-s",
            "0.2",
            "--min-excursion",
            "0.1",
        ]
        matched = subprocess.run(command, check=True, capture_output=True, text=True)
        report = json.loads(matched.stdout)
        self.assertEqual(report["paired_box_depth"][0]["status"], "attempt_missing")
        self.assertEqual(
            report["recording"]["xdf_sha256"], annotations["recording"]["xdf_sha256"]
        )
        self.assertEqual(
            report["blocks"][0]["rejected_opportunities"][0]["kind"], "transition"
        )
        first = report["blocks"][0]["events"][0]["four_second_windows"]["first_second"]
        self.assertAlmostEqual(
            first["outputs"]["display"]["absolute_error_p95"], 0.2,
        )

        # A second recorder session has indistinguishable scoring samples and times.
        # Its independent airflow disagrees outside the hold used in the review.
        self.make_recording()
        self.add_review_streams(flow_gap=(0.5, 0.7), box=True)
        other_samples = self.samples.with_name("other-samples.csv")
        other = export_xdf(self.xdf, self.setup, self.display, other_samples, 0.005)
        self.assertEqual(self.samples.read_bytes(), other_samples.read_bytes())
        audit_path.write_text(json.dumps(other), encoding="utf-8")
        wrong_xdf = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(wrong_xdf.returncode, 0)
        self.assertIn("different XDF recordings", wrong_xdf.stderr)
        audit_path.write_text(json.dumps(export_audit), encoding="utf-8")
        with self.samples.open("ab") as file:
            file.write(b"\n")
        changed_csv = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(changed_csv.returncode, 0)
        self.assertIn("samples CSV", changed_csv.stderr)
        with (root / "reference.csv").open("ab") as file:
            file.write(b"\n")
        changed_events = root / "changed-events.json"
        with self.assertRaisesRegex(ValueError, "review reference CSV"):
            finalize(root, changed_events, max_airflow_gap_s=0.11)
        self.assertFalse(changed_events.exists())

    def test_box_pair_recovers_extra_belt_depth_and_visible_loss_from_one_xdf(self):
        time = np.arange(1001) / 20
        level = np.interp(time, [0, 2, 3, 4, 5, 6, 8], [0, 0, 0.5, 0.5, 1, 1, 0.5])
        airflow = np.full_like(level, 0.15)
        markers = []
        cues = (9, 29)
        for cue, depth, low, high in zip(
            cues, ("larger", "smaller"), (-0.4, 0.2), (1.6, 0.8), strict=True
        ):
            box = (time >= cue) & (time <= cue + 16)
            level[box] = np.interp(
                time[box] - cue, [0, 4, 8, 12, 16], [low, high, high, low, low]
            )
            for offset in (4, 12):
                airflow[(time >= cue + offset) & (time <= cue + offset + 4)] = 0
            markers.extend(
                (
                    (cue, f"present-box A {depth}"),
                    (cue + 4, "box-phase high"),
                    (cue + 8, "box-phase exhale"),
                    (cue + 12, "box-phase low"),
                    (cue + 16, "box-phase rest"),
                    (cue + 16.5, "box-phase end"),
                )
            )
        markers.append((46, "complete"))
        marker_times, commands = zip(*markers, strict=True)
        marker_rows = [
            [json.dumps({"sequence": i, "command": cmd})]
            for i, cmd in enumerate(commands, 1)
        ]
        self.display.write_text(
            json.dumps(
                {
                    "polar_source_id": "session-polar",
                    "display_range": [-0.1, 1.1],
                    "max_polar_age_s": 0.25,
                }
            ),
            encoding="utf-8",
        )
        shown = np.clip(level, -0.1, 1.1)
        emitted = time + 0.003
        self.xdf.write_bytes(
            b"XDF:"
            + xdf_chunk(1, b"<info><version>1.0</version></info>")
            + xdf_stream(
                1, "Respiration", "belt", ("Force",), time, (15 - 2 * level)[:, None]
            )
            + xdf_stream(
                2,
                "PolarControl",
                "session-polar",
                OUTLET_LABELS,
                emitted,
                np.column_stack((level, np.zeros((len(time), 3)))),
            )
            + xdf_stream(
                3,
                "PolarDisplay",
                "session-display",
                DISPLAY_CHANNELS,
                emitted + 0.014,
                np.column_stack((shown, shown != level, native_clock(emitted, 3))),
            )
            + xdf_stream(
                4,
                STREAM_TYPE,
                "markers",
                (CHANNEL,),
                marker_times,
                marker_rows,
                strings=True,
            )
            + xdf_stream(5, "Flow", "flow", ("L/s",), time, airflow[:, None])
        )
        audit = self.export()
        self.assertEqual(audit["linked_display_frames"], len(time))
        folder = self.xdf.with_name("review")
        draft_review(self.xdf, "markers", folder, 0.005, "flow", "L/s")
        review_path = folder / "review.json"
        review = json.loads(review_path.read_bytes())
        for block in review["review_blocks"]:
            for item in block["opportunities"]:
                item["review"] = {
                    "status": "accepted",
                    "start_s": item["start_mark_s"],
                    "end_s": item["end_mark_s"],
                }
                if item["kind"] == "hold":
                    item["review"]["airflow_verified"] = True
        review_path.write_text(json.dumps(review), encoding="utf-8")
        events = folder / "events.json"
        finalize(folder, events, max_airflow_gap_s=0.051)
        annotations = json.loads(events.read_bytes())
        self.assertEqual(
            annotations["recording"]["xdf_sha256"], audit["recording"]["xdf_sha256"]
        )
        report = score(
            load_samples(self.samples),
            annotations["blocks"],
            settle=0.25,
            max_age=0.25,
            min_excursion=0.1,
        )
        (pair,) = report["paired_box_depth"]
        self.assertEqual(pair["status"], "scored")
        self.assertTrue(pair["reference_complete"])
        self.assertEqual(pair["comparison_ticks"], 320)
        self.assertEqual(pair["cue_alignment"], "observed_phase_cues")
        self.assertEqual(
            set(pair["common_phase_seconds"]), {"inhale", "high", "exhale", "low"}
        )
        for duration in pair["common_phase_seconds"].values():
            self.assertAlmostEqual(duration, 4.0)
        self.assertGreater(pair["matched_waveforms"]["display"]["signed_r"], 0.94)
        self.assertAlmostEqual(pair["held_depth"]["vernier"]["extra_excursion"], 1.4)
        self.assertAlmostEqual(pair["held_depth"]["polar"]["signed_gain"], 1.0)
        self.assertAlmostEqual(pair["held_depth"]["display"]["signed_gain"], 3 / 7)
        for block in report["blocks"]:
            exhale = next(row for row in block["events"] if row["label"] == "exhale")
            self.assertEqual(exhale["hold_release"]["status"], "after_verified_hold")
            self.assertEqual(exhale["outputs"]["polar"]["arrival_status"], "measured")

    def test_blind_review_rejects_a_gap_anywhere_in_a_verified_hold(self):
        for flow_gap in ((8, 8.5), (9.5, 10.1), (11.4, 12)):
            with self.subTest(flow_gap=flow_gap):
                self.make_recording()
                self.add_review_streams(flow_gap=flow_gap)
                root = self.xdf.with_name(f"review-{flow_gap[0]}")
                draft_review(
                    self.xdf, "session-markers", root, 0.005, "session-airflow", "L/s"
                )
                path = root / "review.json"
                draft = json.loads(path.read_bytes())
                hold, release = draft["review_blocks"][0]["opportunities"]
                hold["review"] = {
                    "status": "accepted",
                    "start_s": 8,
                    "end_s": 12,
                    "airflow_verified": True,
                }
                release["review"] = {"status": "rejected"}
                path.write_text(json.dumps(draft), encoding="utf-8")
                events = root / "events.json"
                with self.assertRaisesRegex(ValueError, "high: airflow gap"):
                    finalize(root, events, max_airflow_gap_s=0.11)
                self.assertFalse(events.exists())

    def test_review_refuses_a_truncated_or_missing_marker(self):
        for defect, message in (
            ({"incomplete": True}, "explicit session completion"),
            ({"sequence_gap": True}, "missed, duplicated or reordered"),
        ):
            with self.subTest(defect=defect):
                self.make_recording()
                self.add_review_streams(**defect)
                root = self.xdf.with_name("review")
                with self.assertRaisesRegex(ValueError, message):
                    draft_review(self.xdf, "session-markers", root, 0.005)
                self.assertFalse(root.exists())

    def test_blind_review_rejects_polar_as_airflow_and_preserves_unverified_plateaus(
        self,
    ):
        self.make_recording()
        self.add_review_streams()
        root = self.xdf.with_name("review")
        with self.assertRaisesRegex(ValueError, "independent airflow"):
            draft_review(
                self.xdf, "session-markers", root, 0.005, "session-polar", "polar_level"
            )
        self.assertFalse(root.exists())
        draft_review(self.xdf, "session-markers", root, 0.005)
        path = root / "review.json"
        events = root / "events.json"
        draft = json.loads(path.read_bytes())
        hold, release = draft["review_blocks"][0]["opportunities"]
        hold["review"] = {
            "status": "accepted",
            "start_s": 8,
            "end_s": 12,
            "airflow_verified": True,
        }
        release["review"] = {"status": "rejected"}
        path.write_text(json.dumps(draft), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "needs recorded airflow"):
            finalize(root, events)
        self.assertFalse(events.exists())
        hold["review"]["airflow_verified"] = False
        path.write_text(json.dumps(draft), encoding="utf-8")
        finalize(root, events)
        self.assertFalse(
            json.loads(events.read_bytes())["blocks"][0]["events"][0][
                "airflow_verified"
            ]
        )

    def test_operator_cannot_nest_two_candidate_intervals(self):
        markers = MarkerProtocol()
        markers.accept(10, "block ordinary posture")
        markers.accept(11, "hold chosen high")
        with self.assertRaisesRegex(ValueError, "End the current"):
            markers.accept(12, "transition release")
        markers.accept(13, "end")
        markers.accept(14, "end")
        markers.accept(15, "complete")
        self.assertEqual(markers.finished()[0]["opportunities"][0]["end_mark_s"], 13)

    def test_operator_marks_a_box_start_once_before_the_attempt(self):
        markers = MarkerProtocol()
        markers.accept(10, "block seated Box A")
        with self.assertRaisesRegex(ValueError, "smaller or larger"):
            markers.accept(11, "box-start pair-a middle")
        markers.accept(12, "box-start pair-a larger")
        with self.assertRaisesRegex(ValueError, "once"):
            markers.accept(13, "box-start pair-a larger")
        markers.accept(28.1, "end")
        markers.accept(29, "block seated Box B")
        markers.accept(30, "hold high")
        with self.assertRaisesRegex(ValueError, "before"):
            markers.accept(31, "box-start pair-a smaller")
