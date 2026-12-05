import unittest

import numpy as np
from benchmark_level_anchor import frozen_offsets, lower_rest_offset, reference_floor
from benchmark_marked_rest_offset import anchor_samples


class TestLevelAnchors(unittest.TestCase):
    def test_setup_fixes_height_without_changing_later_depth_or_holds(self):
        rest = np.linspace(0.0, 0.3, 100)
        setup = np.tile(np.linspace(0.1, 0.7, 100), 2)
        first, normal, low_target = frozen_offsets(rest, setup, 1.5)
        self.assertAlmostEqual(first, -0.075)
        self.assertAlmostEqual(normal, -0.1)
        self.assertAlmostEqual(lower_rest_offset(rest, 1.5, low_target), first)

        levels = np.repeat([-0.25, 0.25, 1.5, 0.25, -0.25], 40)
        for offset in (first, normal):
            mapped = levels + offset
            np.testing.assert_allclose(np.diff(mapped), np.diff(levels), atol=1e-14)
            self.assertLess(float(mapped.min()), 0)
            self.assertGreater(float(mapped.max()), 1)
            for hold in mapped.reshape(-1, 40):
                self.assertEqual(np.ptp(hold), 0)

    def test_lower_endpoint_resists_a_longer_high_phase_at_a_marked_rest(self):
        rest = np.repeat([0.1, 0.5], [30, 70])
        _, _, low_target = frozen_offsets(rest, np.full(200, 0.5), 1.0)
        later = np.repeat([0.1, 0.8], [25, 75])
        self.assertAlmostEqual(lower_rest_offset(later, 1.0, low_target), 0)
        self.assertAlmostEqual(lower_rest_offset(later + 0.3, 1.0, low_target), -0.3)

    def test_rest_samples_end_before_tracking_and_ignore_future_samples(self):
        clock = np.arange(120) / 10
        rest = np.r_[np.linspace(0, 1, 100), np.full(20, 200)]
        marked = anchor_samples(rest, clock, 0, 10, 10)
        np.testing.assert_array_equal(marked, rest[:100])
        with self.assertRaisesRegex(ValueError, "before scoring"):
            anchor_samples(rest, clock, 0, 10, 9.9)

    def test_reference_floor_keeps_one_wearer_offset_across_trials(self):
        errors = [
            (1, np.array([0.1, 0.3])),
            (1, np.array([0.4, 0.4, 0.7])),
            (2, np.array([-0.4, -0.4])),
        ]
        floor = reference_floor(errors)
        self.assertAlmostEqual(
            floor["one_offset_per_wearer"],
            np.std([0.1, 0.3, 0.4, 0.4, 0.7]) * np.sqrt(5 / 7),
        )
        self.assertAlmostEqual(floor["one_offset_per_trial"], np.sqrt(0.08 / 7))
