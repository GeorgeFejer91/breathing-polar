import unittest

import numpy as np
from benchmark_linkage_forecast import local_forecast


class LinkageForecastTests(unittest.TestCase):
    def test_forecast_does_not_read_an_incomplete_packet(self):
        samples = np.arange(30, dtype=float).reshape(3, 10) / 100
        arrivals = np.array([0.09, 0.19, 0.29])
        ticks = np.arange(36) / 100
        base = local_forecast(
            samples, arrivals, ticks, rate=100, window_ms=60, degree=1
        )
        changed = samples.copy()
        changed[-1] += 9
        trial = local_forecast(
            changed, arrivals, ticks, rate=100, window_ms=60, degree=1
        )
        self.assertTrue(np.isnan(base[ticks < 0.19]).all())
        np.testing.assert_array_equal(base[ticks < 0.29], trial[ticks < 0.29])
        self.assertGreater(trial[-1], base[-1] + 8)

    def test_projection_preserves_held_levels_outside_setup_without_decay(self):
        samples = np.repeat([1.5, 1.6, -0.5], 36).reshape(3, 36)
        arrivals = np.array([0.18, 0.36, 0.54])
        ticks = np.arange(90) / 100
        for degree in (1, 2):
            output = local_forecast(
                samples, arrivals, ticks, rate=200, window_ms=120, degree=degree
            )
            np.testing.assert_allclose(output[(ticks >= 0.36) & (ticks < 0.54)], 1.6)
            np.testing.assert_allclose(output[ticks >= 0.54], -0.5)


if __name__ == "__main__":
    unittest.main()
