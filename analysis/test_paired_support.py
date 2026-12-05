import unittest

import numpy as np
from benchmark_paired_support import (
    DRIVE,
    MODES,
    RATE,
    ROTOR_RADIUS_MM,
    Track,
    matched_level,
    observe,
    short_forecast,
)
from benchmark_standing_chest_depth import DT


class PairedSupportTest(unittest.TestCase):
    def test_waits_until_both_measurements_arrive_and_expires_old_pairs(self):
        rotor = Track(np.array([1.2, 1.6]), np.array([0.11, 0.16]))
        support = Track(np.array([0.2, 0.3]), np.array([0.13, 0.20]))
        ticks = np.array([0.12, 0.13, 0.18, 0.20, 0.8])
        np.testing.assert_allclose(
            matched_level(rotor, support, ticks), [np.nan, 1.0, 1.0, 1.3, np.nan]
        )

    def test_common_tilt_cancels_with_independent_packet_phases(self):
        clock = np.arange(400) * DT
        support = 0.06 * np.sin(2 * np.pi * 0.65 * clock)
        ticks, estimates = observe(np.zeros(len(clock)), support, RATE, 12, "jitter")
        use = ticks > 1
        self.assertGreater(np.ptp(estimates[use, MODES.index("single full tilt")]), 1.5)
        self.assertGreater(np.ptp(estimates[use, MODES.index("subtract latest")]), 0.5)
        self.assertLess(
            np.max(np.abs(estimates[use, MODES.index("match capture time")])), 1e-10
        )
        self.assertGreater(
            np.ptp(estimates[use, MODES.index("match with 30 ms skew")]), 0.2
        )

    def test_short_forecast_uses_only_arrived_support_and_stops_at_its_time_limit(self):
        captured = np.arange(60) / RATE
        rotor = Track(captured + 0.3, captured)
        support = Track(captured, np.where(captured <= 0.1, captured, 1 + captured))
        ticks = np.array([0.18, 0.24])
        fallback = np.array([0.25, 0.25])
        np.testing.assert_allclose(
            short_forecast(rotor, support, ticks, captured, fallback), [0.3, 0.25]
        )

    def test_reference_loss_exposes_missingness_and_preserves_a_static_level_on_recovery(
        self,
    ):
        clock = np.arange(600) * DT
        support = np.zeros(len(clock))
        ticks, estimates = observe(
            np.full(len(clock), 12.0), support, RATE, 0, "loss", transition=4
        )
        matched = estimates[:, MODES.index("match capture time")]
        alone = estimates[:, MODES.index("single full tilt")]
        self.assertTrue(np.isnan(matched[(ticks >= 4.65) & (ticks < 4.85)]).all())
        self.assertTrue(np.isfinite(alone[ticks > 1]).all())
        self.assertAlmostEqual(matched[ticks >= 6][0], matched[ticks == 3][0])
        quantized_angle_error = np.arcsin(np.sqrt(2) / 2000)
        max_rounding_mm = DRIVE.distance(ROTOR_RADIUS_MM * quantized_angle_error)
        self.assertLessEqual(abs(matched[ticks >= 6][0] - 12.0), max_rounding_mm)


if __name__ == "__main__":
    unittest.main()
