import unittest

import numpy as np
from benchmark_setup_repeatability import paired_fits, setup_agreement


class RepeatedSetupTests(unittest.TestCase):
    def test_two_independent_fits_freeze_and_hold_separate_box_levels(self):
        samples = np.arange(-3024, 6228) / 100
        angle = 0.035 * np.sin(2 * np.pi * 0.1 * samples)
        tracking = samples >= 40
        angle[tracking] = np.interp(
            samples[tracking], [40, 44, 48, 52, 56], [-0.08, 0.08, 0.08, -0.08, -0.08]
        )
        native = np.column_stack((np.sin(angle), np.zeros_like(angle), np.cos(angle)))
        xyz = native.reshape(-1, 36, 3)[:, -12:].mean(axis=1)
        arrivals = samples[35::36]
        anchors = xyz[arrivals < 0]
        clock = np.arange(-300, 620) / 10
        output = paired_fits(arrivals, xyz, anchors, clock, 0)
        self.assertTrue(np.isnan(output[clock < 20]).all())
        self.assertTrue(np.isfinite(output[(clock >= 20) & (clock < 40), 0]).all())
        self.assertTrue(np.isnan(output[clock < 40, 1:]).all())
        self.assertTrue(np.isfinite(output[clock >= 40]).all())
        np.testing.assert_array_equal(output[:, 2], (output[:, 0] + output[:, 1]) / 2)
        for start, high in ((44, True), (52, False)):
            held = output[(clock >= start) & (clock < start + 4)]
            self.assertTrue((held > 1).all() if high else (held < 0).all())
            self.assertLess(float(np.max(np.ptp(held[-10:], axis=0))), 0.0001)
        keep = arrivals < 48
        prefix = paired_fits(arrivals[keep], xyz[keep], anchors, clock[clock < 48], 0)
        np.testing.assert_allclose(prefix, output[clock < 48], rtol=0, atol=1e-12)

    def test_setup_audit_separates_emitted_cue_from_measured_motion(self):
        clock = np.arange(400) / 10
        cue = np.sin(2 * np.pi * 0.1 * clock)
        belt = cue.copy()
        belt[200:] *= -1
        frozen = np.where(clock >= 20, belt, np.nan)
        rows = setup_agreement(clock, 0, belt, (clock, cue[:, None], 10), frozen)
        self.assertIsNone(rows[0]["already_fitted_polar_vs_clock_r"])
        self.assertAlmostEqual(rows[1]["recorded_target_vs_clock_r"], 1)
        self.assertAlmostEqual(rows[1]["vernier_vs_clock_r"], -1)
        self.assertAlmostEqual(rows[1]["already_fitted_polar_vs_vernier_r"], 1)


if __name__ == "__main__":
    unittest.main()
