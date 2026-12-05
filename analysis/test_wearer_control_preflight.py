import unittest

from wearer_control_preflight import check_samples, choose_stream, stream_plan


class WearerControlPreflightTest(unittest.TestCase):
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
