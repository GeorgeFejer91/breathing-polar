import tempfile
import unittest
from pathlib import Path

import numpy as np
from audit_foster_holds import (
    INPUT_HZ,
    estimates,
    hold_summary,
    load_recording,
    reference_pair,
)
from polar_signal_processing import HZ


class FosterHoldTests(unittest.TestCase):
    def test_completed_acquisition_block_uses_its_final_timestamp(self):
        hop = INPUT_HZ // HZ
        samples = np.arange(2 * hop + 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.csv"
            np.savetxt(
                path,
                np.column_stack((samples / INPUT_HZ, samples, -samples)),
                fmt=("%.4f", "%d", "%d"),
                delimiter=",",
                header="Time,ACC,ERB",
                comments="",
            )
            time, measured, reference = load_recording(path)
        np.testing.assert_array_equal(
            time, [(hop - 1) / INPUT_HZ, (2 * hop - 1) / INPUT_HZ]
        )
        np.testing.assert_array_equal(measured, [(hop - 1) / 2, (3 * hop - 1) / 2])
        np.testing.assert_array_equal(reference, -measured)

    def test_known_plateaus_are_selected_from_the_reference_in_order(self):
        time = np.arange(340 * HZ) / HZ
        reference = 0.3 * np.sin(2 * np.pi * time / 3)
        reference[(time >= 300) & (time < 306)] = 2
        reference[(time >= 306) & (time < 312)] = -2
        reference[(time >= 324) & (time < 330)] = -1
        pair = reference_pair(time, reference)
        self.assertIsNotNone(pair)
        high, low = pair
        self.assertGreaterEqual(time[high.start], 300)
        self.assertGreaterEqual(time[low.start], 324)
        scores = hold_summary(2 * reference + 0.5, reference, pair)
        self.assertAlmostEqual(scores["high_to_low_gain"], 2)
        self.assertAlmostEqual(scores["high_level_error"], 2.5)
        self.assertAlmostEqual(scores["low_level_error"], -0.5)
        self.assertEqual(scores["low_drift"], 0)

    def test_estimators_are_causal_and_keep_steady_out_of_range_levels(self):
        samples = np.r_[np.zeros(20), np.full(120, 2.5), np.full(120, -2.0)]
        changed = samples.copy()
        changed[180:] += 1
        for name, wave in estimates(samples).items():
            np.testing.assert_allclose(wave[:180], estimates(changed)[name][:180])
            self.assertAlmostEqual(wave[139], 2.5)
            self.assertAlmostEqual(wave[-1], -2.0)
