import unittest

import numpy as np
from benchmark_standing_chest_depth import previous_sample
from benchmark_standing_strap import PACKET_TICKS, path_length, simulate_rotor
from scipy.spatial.transform import Rotation


class StandingStrapTests(unittest.TestCase):
    def test_strap_path_responds_to_expansion_but_rejects_rigid_motion(self):
        marks = np.array(
            [[[0.0, 0, 0], [1, 0, 0], [1, 0, 2]], [[0, 0, 0], [3, 0, 0], [3, 0, 4]]]
        )
        shifted = Rotation.from_euler("xyz", [23, 17, -11], degrees=True).apply(
            marks.reshape(-1, 3)
        )
        shifted = (
            shifted.reshape(marks.shape)
            + np.array([[-3, 2, 1], [1, 2, -3]])[:, None, :]
        )
        np.testing.assert_allclose(path_length(shifted), [3, 7])

    def test_rotor_emits_only_completed_packets_and_retains_held_levels(self):
        levels = np.repeat([-3.0, 4.0, 3.75, -3.0], 200)
        wave = simulate_rotor(levels, np.zeros(len(levels)), gain=2)
        self.assertTrue(np.isnan(wave[:PACKET_TICKS]).all())
        self.assertAlmostEqual(wave[PACKET_TICKS], -3, delta=0.01)
        self.assertLess(float(np.ptp(wave[500:599])), 1e-10)
        self.assertGreater(float(wave[380] - wave[580]), 0.15)
        self.assertGreater(float(wave[380]), 3.9)
        altered = levels.copy()
        altered[21] = 50
        np.testing.assert_array_equal(
            wave[:22], simulate_rotor(altered, np.zeros(len(levels)), gain=2)[:22]
        )

    def test_scoring_never_interpolates_from_a_future_emission(self):
        wave = previous_sample(
            np.array([0.0, 0.2, 0.4]), np.array([0.0, 0.0, 10.0]), np.array([0.39, 0.4])
        )
        np.testing.assert_array_equal(wave, [0.0, 10.0])

    def test_timing_correction_needs_motion_and_leaves_settled_holds(self):
        levels = np.r_[
            np.linspace(0, 4, 100),
            np.full(200, 4.0),
            np.linspace(4, -3, 100),
            np.full(200, -3.0),
        ]
        still = np.zeros(len(levels))
        direct = simulate_rotor(levels, still, gain=0.5)
        lead = simulate_rotor(levels, still, gain=0.5, lead_span=4)
        self.assertGreater(float(lead[74]), float(direct[74]))
        self.assertLess(float(lead[365]), float(direct[365]))
        np.testing.assert_array_equal(lead[130:250], direct[130:250])
        np.testing.assert_array_equal(lead[430:550], direct[430:550])
        mean = simulate_rotor(levels, still, gain=0.5, average_packet=True)
        mean_lead = simulate_rotor(
            levels, still, gain=0.5, lead_span=4, average_packet=True
        )
        self.assertGreater(float(mean_lead[74]), float(mean[74]))
        self.assertLess(float(mean_lead[365]), float(mean[365]))
        np.testing.assert_array_equal(mean_lead[130:250], direct[130:250])
        np.testing.assert_array_equal(mean_lead[430:550], direct[430:550])
