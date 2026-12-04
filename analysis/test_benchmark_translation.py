import unittest

import numpy as np
from benchmark_translation import (
    FAST,
    PRIMARY,
    box_challenge,
    correction_terms,
    integrated_change,
    level_change,
    readouts,
)
from polar_signal_processing import HZ


class TranslationTests(unittest.TestCase):
    def test_integration_recovers_displacement_differences_in_metres(self):
        x = np.r_[np.zeros(60), np.random.default_rng(42).normal(size=120)]
        acceleration = np.diff(x, n=2, prepend=[0, 0]) * HZ**2 / 9.80665
        # A constant accelerometer offset must cancel as well.
        for width in (4, 8, 16):
            np.testing.assert_allclose(
                integrated_change(acceleration + 1.02, width),
                level_change(x, width),
                atol=1e-12,
            )

    def test_gaps_clear_the_correction_and_future_samples_do_not_change_it(self):
        clock = np.arange(600) / HZ
        base = 0.5 + 0.3 * np.sin(clock)
        radial = 1.0 + 0.002 * np.cos(clock)
        before, _ = readouts(base, radial, clock, 0.0)
        base[386:401] = np.nan
        radial[386:] += 0.02
        after, _ = readouts(base, radial, clock, 0.0)
        np.testing.assert_array_equal(before[PRIMARY][:386], after[PRIMARY][:386])
        self.assertTrue(np.all(np.isnan(after[PRIMARY][386:401])))
        np.testing.assert_array_equal(after[PRIMARY][401:425], base[401:425])
        static = np.full(120, 1.8)
        np.testing.assert_array_equal(
            correction_terms(static, np.full(120, 1.07), 8, 100)[1], np.zeros(120)
        )

    def test_box_preserves_distinct_levels_only_with_measured_tilt_in_this_model(self):
        result = box_challenge()
        high, low = [row["methods"] for row in result["tilt_and_translation"][-2:]]
        for methods in (high, low):
            self.assertLess(methods[PRIMARY]["last_second_span"], 1e-7)
            self.assertAlmostEqual(
                methods[FAST]["late_level"], methods[PRIMARY]["late_level"], places=7
            )
        self.assertGreater(high[PRIMARY]["late_level"], 1)
        self.assertLess(low[PRIMARY]["late_level"], 0)
        heights = [
            r["methods"][PRIMARY]["late_level"]
            for r in result["fixed_orientation_after_setup"]
        ]
        self.assertLess(np.ptp(heights), 0.002)


if __name__ == "__main__":
    unittest.main()
