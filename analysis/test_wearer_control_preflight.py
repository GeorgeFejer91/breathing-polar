import unittest
from unittest.mock import Mock

import numpy as np
from polar_control_display import DisplayScale
from polar_height_check import HEIGHT_TRACE_LABELS, HEIGHT_TRACE_TYPE
from polar_packet_readout import LOWER_SITE_LEVELS, LOWER_SITE_MODE
from wearer_control_preflight import (
    check_height_live_path,
    check_paired_feedback,
    check_samples,
    choose_stream,
    stream_plan,
    visible_span,
)


class WearerControlPreflightTest(unittest.TestCase):
    def test_matched_check_uses_a_separate_two_axis_posture_outlet(self):
        setup = {"axis_stream": "/H10_ACC", "raw_osc_source_id": "raw"}
        plan = stream_plan(
            setup, "polar", "display", "markers", "flow", "Flow", posture_id="torso"
        )
        spec = plan["posture"]
        self.assertEqual(spec.kind, "WearerPostureReference")
        self.assertEqual(spec.source_id, "torso")
        self.assertEqual(spec.labels, ("posture_forward_deg", "posture_lateral_deg"))
        with self.assertRaisesRegex(ValueError, "separate posture"):
            stream_plan(
                setup, "polar", "display", "markers", "flow", "Flow", posture_id="flow"
            )

    def test_reads_comparison_and_exact_raw_packet_ids_from_setup(self):
        setup = {
            "axis_stream": "/H10_ACC",
            "raw_osc_source_id": "recorded-raw-id",
            "comparison_source_id": "recorded-pair-id",
            "packet_short_check": {"feedback_mapping": "polar_packet_short"},
        }
        plan = stream_plan(
            setup, "test-polar", "test-display", "test-events", "flow1", "Flow"
        )
        self.assertEqual(plan["raw_packets"].source_id, "recorded-raw-id")
        self.assertEqual(plan["comparison"].source_id, "recorded-pair-id")
        self.assertIn("polar_packet_short", plan["comparison"].labels)
        self.assertEqual(plan["airflow"].labels, ("Flow",))

    def test_height_plan_uses_the_same_operator_markers_as_the_live_tracker(self):
        setup = {
            "axis_stream": "/H10_ACC",
            "raw_osc_source_id": "raw",
            "comparison_source_id": "base",
            f"{LOWER_SITE_MODE}_check": {"feedback_mapping": LOWER_SITE_LEVELS[-1]},
            "live_height_check": {
                "marker_source_id": "study",
                "trace_source_id": "offset",
                "method": "agreeing-cycle",
            },
        }
        plan = stream_plan(
            setup, "polar", "display", "study", "flow", "Flow", posture_id="angles"
        )
        self.assertEqual(plan["height_trace"].kind, HEIGHT_TRACE_TYPE)
        self.assertEqual(plan["height_trace"].labels, HEIGHT_TRACE_LABELS)
        self.assertEqual(plan["height_trace"].source_id, "offset")
        with self.assertRaisesRegex(ValueError, "marker source"):
            stream_plan(
                setup,
                "polar",
                "display",
                "another",
                "flow",
                "Flow",
                posture_id="angles",
            )

    @staticmethod
    def height_streams():
        time = np.arange(10) / 10 + 3
        scale = DisplayScale(-1.0, 2.0, 0.2, "compressed")
        base = np.linspace(0.7, 0.9, len(time))
        offset = 0.20 * (time >= 3.5)
        applied = base + offset
        streams = {
            "polar": (time, np.column_stack((applied, time, time, time))),
            "comparison": (
                time,
                np.repeat(base[:, None], len(LOWER_SITE_LEVELS), axis=1),
            ),
            "height_trace": (time, np.column_stack((offset, 1 + (time >= 3.5)))),
            "display": (
                time + 0.02,
                np.column_stack((applied, np.zeros(len(time)), time)),
            ),
        }
        return streams, scale

    def test_height_path_links_native_emissions_and_screen_to_the_same_offset(self):
        samples, scale = self.height_streams()
        stats = check_height_live_path(samples, scale, tolerance=0.005)
        self.assertEqual(stats["matched_emissions"], 10)
        self.assertEqual(stats["linked_display_frames"], 10)
        self.assertEqual(stats["corrected_emissions"], 5)
        self.assertAlmostEqual(stats["last_offset"], 0.20)

    def test_screen_clock_is_translated_before_matching_and_checking_its_age(self):
        samples, scale = self.height_streams()
        time, frames = samples["display"]
        frames[:, 2] += 9.0
        samples["display"] = time + 9.0, frames
        stats = check_height_live_path(
            samples, scale, tolerance=0.005, display_to_polar_s=-9.0
        )
        self.assertEqual(stats["linked_display_frames"], 10)
        samples["display"] = time + 9.35, frames
        with self.assertRaisesRegex(ValueError, "stale"):
            check_height_live_path(
                samples, scale, tolerance=0.005, display_to_polar_s=-9.0
            )

    def test_live_check_rejects_a_gap_or_stale_screen_with_changing_values(self):
        samples, scale = self.height_streams()
        time, trace = samples["height_trace"]
        missing = np.arange(len(time)) != 6
        with self.assertRaisesRegex(ValueError, "share every emission"):
            check_height_live_path(
                samples | {"height_trace": (time[missing], trace[missing])},
                scale,
                tolerance=0.005,
            )
        samples["display"][1][-2, 0] = 0.85
        with self.assertRaisesRegex(ValueError, "displayed frame"):
            check_height_live_path(samples, scale, tolerance=0.005)
        samples, scale = self.height_streams()
        samples["display"][1][-2, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "no corresponding"):
            check_height_live_path(samples, scale, tolerance=0.005)
        samples, scale = self.height_streams()
        samples["height_trace"][1][-2, 1] = 1
        with self.assertRaisesRegex(ValueError, "marker sequence"):
            check_height_live_path(samples, scale, tolerance=0.005)

    def test_ambiguous_source_id_is_reported(self):
        duplicate = ["stream A", "stream B"]
        with self.assertRaisesRegex(ValueError, "multiple"):
            choose_stream(duplicate)

    def test_display_with_swaps_but_no_visible_level_fails(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            check_samples([1, 2], [[float("nan"), 0, float("nan")]] * 2, (0,))

    def test_native_reference_gaps_are_measured(self):
        result = check_samples([1.0, 1.01, 1.10], [[1.0], [1.5], [2.0]], (0,))
        self.assertAlmostEqual(result["max_gap_s"], 0.09)
        self.assertEqual(result["samples"], 3)
        self.assertEqual(result["finite_samples"], 3)

    def paired_setup(self):
        return {
            "feedback_mapping": "paired_rotor",
            "paired_inputs": {
                role: {
                    "raw_osc_source_id": role,
                    "axis_stream": f"/{role}",
                    "sample_rate_hz": 200,
                }
                for role in ("rotor", "support")
            },
            "paired_clock": {
                "qualified": True,
                "raw_acc": {
                    role: {
                        "source_id": role,
                        "stream_uid": f"{role}-uid",
                        "sample_rate_hz": 200,
                        "last_device_endpoint_ns": 1000,
                    }
                    for role in ("rotor", "support")
                },
            },
        }

    def test_paired_plan_keeps_each_capture_and_vernier_markers_separate(self):
        setup = self.paired_setup()
        plan = stream_plan(
            setup,
            "paired",
            "screen",
            "breaths",
            "flow",
            "Flow",
            reference_marker_id="belt-levels",
        )
        self.assertNotIn("raw_packets", plan)
        self.assertEqual(plan["rotor_raw"].raw.address, "/rotor")
        self.assertEqual(plan["support_raw"].raw.uid, "support-uid")
        self.assertEqual(plan["reference_markers"].source_id, "belt-levels")
        with self.assertRaisesRegex(ValueError, "separate"):
            stream_plan(
                setup,
                "paired",
                "screen",
                "breaths",
                "flow",
                "Flow",
                reference_marker_id="breaths",
            )
        setup["paired_clock"]["raw_acc"]["support"]["sample_rate_hz"] = 100
        with self.assertRaisesRegex(ValueError, "clock-qualified support"):
            stream_plan(setup, "paired", "screen", "breaths", "flow", "Flow")

    def test_paired_source_identity_is_checked_against_the_current_stream(self):
        plan = stream_plan(
            self.paired_setup(), "paired", "screen", "events", "flow", "Flow"
        )
        stream = Mock()
        stream.uid.return_value = "support-uid"
        uid = plan["support_raw"].raw.uid
        self.assertIs(choose_stream([stream], required_uid=uid), stream)
        stream.uid.return_value = "replacement-uid"
        with self.assertRaisesRegex(ValueError, "clock-qualified"):
            choose_stream([stream], required_uid=uid)

    def test_capture_age_and_causal_order_use_the_native_paired_clock(self):
        missing = [float("nan")] * 3
        rows = [[0.4, 0.8, 0.9, 0.99], [*missing, 1.09], [0.6, 1.0, 1.1, 1.19]]
        result = check_paired_feedback([1.0, 1.1, 1.2], rows)
        self.assertAlmostEqual(result["median_capture_age_upper_s"], 0.2)
        rows[-1][2] = 1.199
        with self.assertRaisesRegex(ValueError, "causal"):
            check_paired_feedback([1.0, 1.1, 1.2], rows)

    def test_visible_span_breaks_on_blanks_and_sample_gaps(self):
        stamps = [0, 1, 2, 3, 5, 6, 7, 8, 9.5, 10.5, 11.5]
        levels = [1, 1, float("nan"), 1, 1, 1, 1, 1, 1, 1, 1]
        self.assertEqual(visible_span(stamps, levels, 1.1), 3.0)
        self.assertEqual(visible_span(stamps, [float("nan")] * len(stamps), 1.1), 0.0)
