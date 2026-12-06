import unittest
from unittest.mock import Mock

from wearer_control_preflight import (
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
