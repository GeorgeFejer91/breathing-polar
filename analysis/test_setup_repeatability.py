import unittest

import numpy as np
from benchmark_setup_repeatability import paired_fits, setup_agreement
from polar_repeat_setup import repeated_cycle_tangent, setup_tangent


class RepeatedSetupTests(unittest.TestCase):
    def test_shared_cycle_axis_survives_a_phase_shift_of_the_setup_cue(self):
        phase = np.arange(200) * (2 * np.pi / 100)
        tilt = np.column_stack((2 * np.cos(phase) + 0.2 * np.sin(phase), np.sin(phase), np.ones(200)))
        gravity = np.array([[0, 0, 1]])
        ordinary = setup_tangent(gravity, tilt, np.sin(phase))
        axes = [repeated_cycle_tangent(gravity, tilt, np.sin(phase + lead),
                                       np.cos(phase + lead)) for lead in (0, 0.4)]
        np.testing.assert_allclose(axes[0], axes[1], atol=1e-12)
        self.assertGreater(axes[0][0, 0], 0.98)
        self.assertLess(ordinary[0, 0], 0.25)
        np.testing.assert_allclose(axes[0].T @ axes[0], np.eye(2), atol=1e-12)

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
        # On this one-axis fixture both setup rules must give the same four-second
        # high and low levels, even outside the range of the two setup breaths.
        alternative = paired_fits(arrivals, xyz, anchors, clock, 0, cycle_axis=True)
        np.testing.assert_allclose(alternative, output, rtol=0, atol=1e-12)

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
