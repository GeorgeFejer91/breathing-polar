import unittest

import numpy as np
from benchmark_back_path_geometry import choose_straight_gain, drum_span, route_lengths
from benchmark_linkage_headroom import MIN_SETUP_TRAVEL_MM
from scipy.spatial.transform import Rotation


class BackPathGeometryTests(unittest.TestCase):
    def test_setup_uses_direct_drive_only_when_reduced_motion_is_hard_to_read(self):
        samples = np.sin(np.linspace(0, 6 * np.pi, 600))
        self.assertEqual(choose_straight_gain(3 * samples), 0.5)
        self.assertEqual(choose_straight_gain(samples), 1.0)
        self.assertLess(drum_span(samples, 0.5), MIN_SETUP_TRAVEL_MM)
        self.assertGreaterEqual(drum_span(samples, 1.0), MIN_SETUP_TRAVEL_MM)

    def test_only_protruding_center_changes_transverse_contact_path(self):
        left = np.tile([-100.0, 0, 0], (3, 1))
        right = np.tile([100.0, 0, 0], (3, 1))
        center = np.array([[0, -20.0, 10.0], [0, 0, 10], [0, 20, 10]])
        outward = np.tile([0.0, 1, 0], (3, 1))
        paths = route_lengths(left, center, right, outward)
        np.testing.assert_array_equal(paths["straight"], [200, 200, 200])
        np.testing.assert_allclose(paths["contact"], [200, 200, 2 * np.hypot(100, 20)])
        self.assertTrue(np.all(paths["guided"] > paths["straight"]))

    def test_lengths_are_rigid_motion_invariant_and_keep_true_span_changes(self):
        left = np.array([[-100.0, 0, 0], [-101, 0, 0]])
        right = -left
        center = np.tile([1.0, 7, 0], (2, 1))
        outward = np.tile([0.0, 1, 0], (2, 1))
        original = route_lengths(left, center, right, outward)
        rotation = Rotation.from_euler("xyz", [23, -11, 12], degrees=True)
        shift = np.array([30, 20, -40])
        rotated = route_lengths(
            *(rotation.apply(x) + shift for x in (left, center, right)),
            rotation.apply(outward),
        )
        for key in original:
            np.testing.assert_allclose(rotated[key], original[key], atol=1e-12)
        self.assertAlmostEqual(original["straight"][1] - original["straight"][0], 2)

    def test_missing_center_disables_guided_path_without_fabricating_span(self):
        paths = route_lengths(
            np.array([[-100.0, 0, 0]]),
            np.full((1, 3), np.nan),
            np.array([[100.0, 0, 0]]),
            np.array([[0.0, 1, 0]]),
        )
        self.assertEqual(paths["straight"][0], 200)
        self.assertTrue(np.isnan(paths["guided"][0]))
        self.assertTrue(np.isnan(paths["contact"][0]))
