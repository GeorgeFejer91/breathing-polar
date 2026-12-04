import unittest

import numpy as np
from polar_setup_motion_screen import alternatives
from test_repeat_setup import gravity_fixture


class MotionAlternativeTests(unittest.TestCase):
    def test_four_second_box_holds_at_the_end_of_each_ramp(self):
        for noisy in (False, True):
            packet, xyz, anchors, clock, start, raw = gravity_fixture(noisy=noisy)
            waves = alternatives(packet, xyz, anchors, clock, start, raw, 100)
            for name in ("completed-packet history", "localized motion 1/0.03"):
                with self.subTest(noisy=noisy, name=name):
                    high = waves[name][(clock >= 24) & (clock < 28)]
                    low = waves[name][(clock >= 32) & (clock < 36)]
                    self.assertEqual(len(high), 40)
                    self.assertEqual(len(low), 40)
                    self.assertGreater(high.min(), 1)
                    self.assertLess(low.max(), 0)
                    # Measure the final second within each hold. Earlier samples
                    # still reflect the change from moving to holding still.
                    tolerance = 0.01 if noisy else 0.0001
                    self.assertLess(np.ptp(high[-10:]), tolerance)
                    self.assertLess(np.ptp(low[-10:]), tolerance)

    def test_completed_packets_only_and_no_drift_after_settling(self):
        packet, _, anchors, clock, start, raw = gravity_fixture()
        batches = raw.reshape(-1, 36, 3).copy()
        for a, b, tilt in ((30, 45, 0.095), (45, 60, -0.095), (60, 75, 0.0)):
            batches[(packet >= a) & (packet < b)] = 1000 * np.array(
                [np.sin(tilt), 0.0, np.cos(tilt)]
            )
        # A two-second outage splits the low hold. The old history must clear.
        keep = (packet < 48) | (packet >= 50)
        packet, batches = packet[keep], batches[keep]
        xyz = batches[:, -12:].mean(axis=1) / 1000
        waves = alternatives(
            packet, xyz, anchors, clock, start, batches.reshape(-1, 3), 100
        )
        # The cutoff is inside the next incoming batch. Its native rows may already
        # have been sampled by the device, but they are unavailable to this prefix.
        cutoff = packet[np.searchsorted(packet, 42)] + 0.19
        previous, ticks = packet <= cutoff, clock <= cutoff
        before = alternatives(
            packet[previous],
            xyz[previous],
            anchors,
            clock[ticks],
            start,
            batches[previous].reshape(-1, 3),
            100,
        )
        for name, wave in waves.items():
            np.testing.assert_allclose(wave[ticks], before[name], rtol=0, atol=1e-10)
            self.assertTrue(np.isnan(wave[(clock >= 49) & (clock < 50)]).all())
            held = []
            for a in (37, 54, 68):
                levels = wave[(clock >= a) & (clock < a + 4)]
                self.assertEqual(len(levels), 40)
                self.assertLess(float(np.ptp(levels)), 1e-7)
                held.append(float(levels.mean()))
            self.assertGreater(held[0], 1)
            self.assertLess(held[1], 0)
            self.assertTrue(held[1] < held[2] < held[0])


if __name__ == "__main__":
    unittest.main()
