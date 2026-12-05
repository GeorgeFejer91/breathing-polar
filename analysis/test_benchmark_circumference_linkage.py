import unittest

import numpy as np
from benchmark_circumference_linkage import (
    reference_breaths,
    rotor_readout,
    score_breaths,
    travel_budget,
)


class CircumferenceLinkageTests(unittest.TestCase):
    def test_signed_gain_retains_depth_and_rejects_reversed_movement(self):
        time = np.arange(1201) / 100
        flow = np.sin(np.pi * time / 2)
        # Two complete test breaths follow the setup breath.
        breaths = reference_breaths(time, flow, np.array([0, 400, 800, 1200]))
        output = 7 - np.cos(np.pi * time / 2)
        reference_span = 4 / np.pi
        scored = score_breaths(time, output, breaths[1:], 2.0, reference_span)
        self.assertAlmostEqual(scored["median_r"], 1.0)
        self.assertAlmostEqual(scored["rise_gain"], 1.0, places=3)
        self.assertAlmostEqual(scored["fall_gain"], 1.0, places=3)
        self.assertEqual(scored["matched_peaks"], 2)
        self.assertAlmostEqual(scored["median_peak_delay_s"], 0.0)
        inverted = score_breaths(time, -output, breaths[1:], 2.0, reference_span)
        self.assertAlmostEqual(inverted["median_r"], -1.0)
        self.assertLess(inverted["rise_gain"], 0)
        self.assertEqual(inverted["matched_peaks"], 0)

    def test_travel_budget_uses_one_transmission_and_ignores_file_offset(self):
        setup = np.linspace(600.0, 612.0, 200)
        deep = np.linspace(720.0, 768.0, 900)
        self.assertFalse(travel_budget(setup, [deep], 1.0)["fits_all"])
        self.assertTrue(travel_budget(setup, [deep], 4.0)["fits_all"])
        self.assertFalse(travel_budget(setup, [deep], 10.0)["setup_visible"])

    def test_virtual_rotor_waits_for_packets_and_keeps_voluntary_levels(self):
        travel = np.repeat([0.0, 7.8, -8.0, 9.0], 360)
        output = rotor_readout(travel, 0.0, 36, 0.0)
        self.assertTrue(np.isnan(output[:35]).all())
        np.testing.assert_allclose(
            output[[35, 394, 395, 755, 1115]], [0, 0, 7.8, -8, 9], atol=0.02
        )
        cutoff = 777
        prefix = rotor_readout(travel[:cutoff], 0.0, 36, 0.0)
        np.testing.assert_array_equal(prefix, output[:cutoff])


if __name__ == "__main__":
    unittest.main()
