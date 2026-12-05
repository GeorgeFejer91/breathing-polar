import unittest

import numpy as np
from benchmark_packet_motion_fit import BASE, NAMES, packet_bank, simulated_packets
from reconstruct_pilot_feedback import PACKET_SAMPLES


class PacketMotionFitTests(unittest.TestCase):
    def test_completed_packet_prefix_is_unchanged(self):
        rng = np.random.default_rng(5156)
        stamps = np.arange(2 * PACKET_SAMPLES + 8) / 100
        samples = rng.integers(-1000, 1000, (len(stamps), 3))
        end, full = packet_bank(stamps, samples, 100)
        cut = 2 * PACKET_SAMPLES - 1
        earlier, first = packet_bank(stamps[:cut], samples[:cut], 100)
        np.testing.assert_array_equal(earlier, end[:1])
        for name in NAMES:
            np.testing.assert_allclose(full[name][:1], first[name], atol=1e-14)

    def test_robust_fit_preserves_linear_motion_and_softens_pulses(self):
        result = simulated_packets()
        ramp, pulse, step = (
            result[key]
            for key in (
                "clean_ramp_max_error_mg",
                "pulsed_ramp_max_error_mg",
                "clean_step_max_error_mg",
            )
        )
        tail, ordinary, robust, blend = NAMES[2:]
        for name in (BASE, tail, ordinary, robust, blend):
            self.assertLess(ramp[name], 1e-10)
        self.assertLess(pulse[robust], pulse[ordinary])
        self.assertLess(pulse[robust], pulse[BASE])
        self.assertGreater(step[robust], step[BASE] + 1)
        self.assertAlmostEqual(step[blend], step[BASE], places=10)


if __name__ == "__main__":
    unittest.main()
