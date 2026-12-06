import unittest

import numpy as np
from benchmark_circumference_baselines import (
    HZ,
    MOUNT_MODES,
    compare,
    first_acquisition,
    pressure_windows,
    virtual_polar,
)


class CircumferenceBaselineTests(unittest.TestCase):
    def test_waveform_correlation_does_not_hide_loss_of_the_sustained_level(self):
        time = np.arange(220 * HZ) / HZ
        shape = np.sin(2 * np.pi * time / 4)
        raised = (time >= 74) & (time < 175)
        pressure = 2 * raised
        reference = shape + raised * 1.5
        windows = pressure_windows(pressure)
        scored = compare(
            time, {"motion": shape, "reference copy": reference}, reference, windows
        )
        self.assertEqual(scored["windows"], 3)
        self.assertEqual(scored["return_windows"], 1)
        motion = scored["scores"]["motion"]
        self.assertAlmostEqual(motion["waveform_r"], 1)
        self.assertEqual(motion["settled_change_mae"], 1.5)
        self.assertAlmostEqual(motion["settled_change_gain"], 0)
        self.assertEqual(scored["scores"]["reference copy"]["settled_change_mae"], 0)

    def test_future_motion_does_not_change_prefix_and_out_of_range_blanks(self):
        native = np.arange(4000) / 100
        motion = np.where(native < 20, 4 * np.sin(2 * np.pi * native / 5), 10)
        raw = np.column_stack(
            (native, np.zeros((len(native), 3)), 800 + motion, 700 + motion)
        )
        time = native[::5]
        control = virtual_polar(time, raw)
        raw[native >= 35, 4:] += 200
        changed = virtual_polar(time, raw)
        lower = virtual_polar(time, raw, ratios=(2,), modes=("50% chest",))
        self.assertEqual(list(lower), ["50% chest"])
        self.assertTrue(np.isnan(lower["50% chest"][time >= 35]).all())
        for mode in MOUNT_MODES:
            np.testing.assert_array_equal(
                control[mode][time < 35], changed[mode][time < 35]
            )
            self.assertTrue(np.isnan(changed[mode][time >= 35]).all())
            self.assertGreater(np.min(control[mode][time >= 25]), 1)
            self.assertAlmostEqual(np.ptp(control[mode][time >= 25]), 0)

    def test_acquisition_does_not_bridge_padding_or_clock_restart(self):
        raw = np.array([[0, 1], [1, 2], [1, 3], [0, 4], [-1, 5]])
        np.testing.assert_array_equal(first_acquisition(raw), raw[:3])


if __name__ == "__main__":
    unittest.main()
