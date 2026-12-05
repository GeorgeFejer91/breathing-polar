import unittest

import numpy as np
from benchmark_cardiac_subtraction import (
    ACC,
    BASE,
    CONFIRM,
    LATE,
    OFFSETS,
    fit_packet_pulse,
    pulse_template,
    simulation,
    subtract,
)
from reconstruct_pilot_feedback import PACKET_SAMPLES


class CardiacSubtractionTests(unittest.TestCase):
    def test_confirmed_beat_cannot_revise_an_earlier_packet(self):
        x = np.zeros((3 * PACKET_SAMPLES, 3))
        pulse = np.ones((len(OFFSETS), 3))
        peaks = np.array([PACKET_SAMPLES - 4])
        live = subtract(x, peaks, pulse, 0, len(x), confirmation=CONFIRM)
        hindsight = subtract(x, peaks, pulse, 0, len(x), confirmation=-1)
        np.testing.assert_array_equal(live[:PACKET_SAMPLES], 0)
        self.assertGreater(np.linalg.norm(hindsight[:PACKET_SAMPLES]), 0)
        np.testing.assert_array_equal(live[PACKET_SAMPLES:], hindsight[PACKET_SAMPLES:])

    def test_packet_fit_rejects_smooth_motion_and_removes_a_scaled_pulse(self):
        time = np.linspace(-1, 1, PACKET_SAMPLES)
        trajectory = np.column_stack((43 * time, 2 * time**2, 1000 + time))
        pulse = np.zeros_like(trajectory)
        pulse[23:28, 1] = (2, 9, -11, 6, 3)
        np.testing.assert_allclose(
            fit_packet_pulse(trajectory, trajectory - pulse), trajectory, atol=1e-12
        )
        observed = trajectory + 1.5 * pulse
        np.testing.assert_allclose(
            fit_packet_pulse(observed, observed - pulse), trajectory, atol=1e-12
        )
        steady = np.repeat(trajectory[:1], 3 * PACKET_SAMPLES, axis=0)
        learned = pulse_template(steady, np.array([30, 70]))
        np.testing.assert_array_equal(learned, 0)

    def test_simulation_exposes_late_beat_limitation(self):
        result = simulation()
        self.assertEqual(result[LATE]["tail_mean_rmse_mg"], 0)
        self.assertLess(
            result[ACC]["tail_mean_rmse_mg"], result[BASE]["tail_mean_rmse_mg"]
        )
        self.assertAlmostEqual(
            result[ACC]["high_plateau_max_error_mg"],
            result[BASE]["high_plateau_max_error_mg"],
        )


if __name__ == "__main__":
    unittest.main()
