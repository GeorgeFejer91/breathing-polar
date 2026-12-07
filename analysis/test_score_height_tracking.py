import unittest

import numpy as np
from score_height_check import HeightLimits, score_free_tracking
from score_height_take_pair import compare_recording, compare_takes

LIMITS = HeightLimits(0.15, 0.06, 0.07, 0.10)


def breath_recording():
    time = np.arange(600) / 10
    turns = np.array([3, 10, 15, 22, 26, 32, 38, 42, 48, 54])
    index = np.clip(np.searchsorted(turns, time, side="right") - 1, 0, len(turns) - 2)
    phase = (time - turns[index]) / (turns[index + 1] - turns[index])
    breath = 0.50 - (0.25 + 0.01 * index) * np.cos(2 * np.pi * phase)
    base = breath + 0.18
    samples = {
        "vernier": np.column_stack((time, breath, 0 * time)),
        "polar_lower_120ms_lead": np.column_stack((time, base, 0 * time)),
        "polar": np.column_stack((time, breath, 0 * time)),
        "display": np.column_stack((time, breath, 0 * time)),
    }
    block = {
        "name": "B1",
        "condition": "height-check",
        "start_s": 0.0,
        "end_s": 59.0,
        "cues": [
            {"label": "free-start", "time_s": 9},
            {"label": "free-end", "time_s": 55},
        ],
        "opportunities": [{"kind": "hold", "label": "low-test", "end_mark_s": 8.0}],
    }
    return samples, block


class HeightTrackingTests(unittest.TestCase):
    def test_free_segment_uses_actual_display_and_recovers_swings_and_pace(self):
        samples, block = breath_recording()
        report = score_free_tracking(samples, block, LIMITS)
        self.assertEqual(report["status"], "scored")
        self.assertAlmostEqual(report["recorded_offset"], -0.18)
        display = report["waveforms"]["display"]
        self.assertTrue(display["meets_waveform_target"])
        self.assertAlmostEqual(display["signed_r"], 1.0)
        self.assertAlmostEqual(display["cycle_scoring"]["phase_locking"], 1.0)
        self.assertAlmostEqual(display["cycle_depth"]["median_rise_gain"], 1.0)
        pace = display["cycle_scoring"]["pace_changes"]
        self.assertGreater(pace["eligible"], 1)
        self.assertEqual(pace["eligible"], pace["recovered"])

    def test_high_r_with_missing_output_does_not_pass_the_waveform_screen(self):
        samples, block = breath_recording()
        samples["display"][220:340, 1] = np.nan
        report = score_free_tracking(samples, block, LIMITS)
        display = report["waveforms"]["display"]
        self.assertAlmostEqual(display["signed_r"], 1.0)
        self.assertLess(display["coverage"], 0.90)
        self.assertFalse(display["meets_waveform_target"])

    def test_fixed_rhythm_does_not_recover_the_wearers_chosen_pace_changes(self):
        samples, block = breath_recording()
        time = samples["display"][:, 0]
        samples["display"][:, 1] = 0.5 - 0.3 * np.cos(2 * np.pi * time / 5)
        display = score_free_tracking(samples, block, LIMITS)["waveforms"]["display"]
        pace = display["cycle_scoring"]["pace_changes"]
        self.assertGreater(pace["eligible"], 1)
        self.assertEqual(pace["recovered"], 0)

    def test_short_matching_excerpt_cannot_satisfy_waveform_target(self):
        samples, block = breath_recording()
        block["cues"][-1]["time_s"] = 12.0
        display = score_free_tracking(samples, block, LIMITS)["waveforms"]["display"]
        self.assertAlmostEqual(display["signed_r"], 1.0)
        self.assertEqual(display["cycle_depth"]["complete_cycles"], 0)
        self.assertFalse(display["meets_waveform_target"])

    def test_offset_transition_and_prescribed_hold_cannot_enter_free_segment(self):
        samples, block = breath_recording()
        samples["polar"][230:250, 1] += 0.18
        self.assertEqual(
            score_free_tracking(samples, block, LIMITS)["status"], "mixed_offset"
        )
        block["opportunities"][0]["end_mark_s"] = 20.0
        self.assertEqual(
            score_free_tracking(samples, block, LIMITS)["status"],
            "free_interval_overlaps_holds",
        )

    def test_pair_keeps_failed_or_unrealized_checks(self):
        def take(digit, method, blocks):
            return {
                "recording": {"xdf_sha256": digit * 64},
                "limits": {"same": True},
                "display_assignment": method,
                "height_checks": blocks,
            }

        original = take("a", "original", [{"block": "B1"}, {"block": "B2"}])
        corrected = take(
            "b",
            "agreeing-cycle",
            [
                {
                    "block": "B1",
                    "free_tracking": {"status": "scored", "recorded_offset": 0.0},
                },
            ],
        )
        pair = compare_takes(original, corrected)["pairs"]
        self.assertEqual(
            [b["status"] for b in pair], ["correction_not_observed", "take_missing"]
        )
        with self.assertRaisesRegex(ValueError, "distinct XDF"):
            compare_takes(original, corrected | {"recording": original["recording"]})

    def test_matched_takes_disclose_height_error_even_when_both_correlations_are_one(
        self,
    ):
        samples, block = breath_recording()
        corrected = score_free_tracking(samples, block, LIMITS)
        unshifted = samples["polar_lower_120ms_lead"]
        original = score_free_tracking(
            samples | {"polar": unshifted, "display": unshifted}, block, LIMITS
        )
        reports = [
            {
                "recording": {"xdf_sha256": digit * 64},
                "display_assignment": mode,
                "display_settings": {"linear_range": [-1, 2]},
                "limits": {"same": True},
                "height_checks": [{"block": "B1", "free_tracking": tracking}],
            }
            for digit, mode, tracking in (
                ("a", "original", original),
                ("b", "agreeing-cycle", corrected),
            )
        ]
        result = compare_takes(*reports)["pairs"][0]
        self.assertEqual(result["status"], "paired")
        for key in ("original_display", "corrected_display"):
            self.assertAlmostEqual(result[key]["signed_r"], 1.0)
        self.assertAlmostEqual(result["original_display"]["level_rmse"], 0.18)
        self.assertAlmostEqual(result["corrected_display"]["level_rmse"], 0.0)
        reports[1]["display_settings"]["linear_range"] = [0, 1]
        result = compare_takes(*reports)["pairs"][0]
        self.assertEqual(result["status"], "display_settings_differ")

    def test_single_xdf_preserves_planned_order_and_the_pair_missing_its_partner(self):
        samples, block = breath_recording()
        corrected = score_free_tracking(samples, block, LIMITS)
        base = samples["polar_lower_120ms_lead"]
        original = score_free_tracking(
            samples | {"polar": base, "display": base}, block, LIMITS
        )
        take = {
            "recording": {"xdf_sha256": "a" * 64},
            "display_assignment": "within_recording",
            "correction_method": "agreeing-cycle",
            "height_check_plan": [
                {"name": "B1", "pair_id": "P1", "feedback": "corrected"},
                {"name": "B2", "pair_id": "P1", "feedback": "original"},
                {"name": "B3", "pair_id": "P2", "feedback": "original"},
                {"name": "B4", "pair_id": "P2", "feedback": "corrected"},
            ],
            "height_checks": [
                {"block": "B1", "free_tracking": corrected},
                {"block": "B2", "free_tracking": original},
                {"block": "B3", "free_tracking": original},
            ],
        }
        first, second = compare_recording(take)["pairs"]
        self.assertEqual(first["planned_order"], ["corrected", "original"])
        self.assertEqual(first["status"], "paired")
        self.assertAlmostEqual(first["corrected_display"]["level_rmse"], 0)
        self.assertAlmostEqual(first["original_display"]["level_rmse"], 0.18)
        self.assertEqual(second["status"], "block_missing")
        self.assertIsNone(second["corrected_display"])
        take["height_checks"].reverse()
        with self.assertRaisesRegex(ValueError, "must follow the recorded"):
            compare_recording(take)


if __name__ == "__main__":
    unittest.main()
