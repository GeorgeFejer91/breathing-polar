import unittest

import numpy as np
from benchmark_native_impulse_repair import repair_packets
from benchmark_polar_only import packet_grid
from reconstruct_pilot_feedback import PACKET_SAMPLES


class NativeImpulseRepairTest(unittest.TestCase):
    def test_isolated_xyz_spikes_on_a_ramp_use_the_surrounding_chord(self):
        time = np.arange(PACKET_SAMPLES)
        clean = np.column_stack((0.002 * time, -0.003 * time, 1 + 0.001 * time))
        raw = np.repeat(clean[None, :, :], 2, axis=0)
        raw[0, 10] += [0.09, -0.06, 0.03]
        raw[1, 23:25] += [0.04, -0.08, 0.09]
        singles, flags = repair_packets(raw, 0.025, 1)
        self.assertEqual(int(flags.sum()), 1)
        np.testing.assert_allclose(singles[0], clean)
        fixed, flags = repair_packets(raw, 0.025, 2)
        self.assertEqual(int(flags.sum()), 3)
        np.testing.assert_allclose(fixed, np.broadcast_to(clean, raw.shape))

    def test_preserves_a_real_step_a_hold_and_packet_edges(self):
        raw = np.zeros((3, PACKET_SAMPLES, 3))
        raw[:, :, 2] = 1.0
        raw[0, 30:, :2] = [-0.08, 0.04]
        raw[1, :, 0] = 0.20
        raw[2, [0, -1], 0] = 0.2
        result, flags = repair_packets(raw, 0.01, 2)
        self.assertFalse(flags.any())
        np.testing.assert_array_equal(result, raw)

    def test_later_packet_cannot_change_an_emitted_value(self):
        rng = np.random.default_rng(42)
        raw = rng.normal(0.0, 0.01, (7, PACKET_SAMPLES, 3))
        raw[:, :, 2] += 1
        raw[:, -6, 0] += 0.12
        receipts = np.arange(len(raw)) * 0.36
        ticks = np.arange(0, receipts[4], 0.1)
        full = repair_packets(raw, 0.02, 2)[0][:, -12:].mean(axis=1)
        prefix = repair_packets(raw[:4], 0.02, 2)[0][:, -12:].mean(axis=1)
        np.testing.assert_array_equal(
            packet_grid(receipts, full, ticks)[0],
            packet_grid(receipts[:4], prefix, ticks)[0],
        )


if __name__ == "__main__":
    unittest.main()
