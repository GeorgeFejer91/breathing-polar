import unittest

import numpy as np

from export_waveform_reference import causal_indices, phan_detector


class WaveformReferenceTest(unittest.TestCase):
    def test_alignment_uses_previous_source_and_explicit_freshness(self):
        index, age = causal_indices(np.array([1., 2., 4.]), np.array([.5, 1., 1.5, 3.1, 4.]))
        np.testing.assert_array_equal(index, [-1, 0, 0, -1, 2])
        np.testing.assert_allclose(age, [np.nan, 0., .5, 1.1, 0.])

    def test_phan_uses_absolute_axis_differences_and_previous_detection(self):
        xyz = np.zeros((242, 3))
        xyz[80, :2] = [.8, -.7]
        score, threshold, events, rate, ready, differences = phan_detector(xyz, 100)
        self.assertAlmostEqual(score[80], (0.8 + 0.7) * (1 / 20 - 1 / 81))
        self.assertFalse(events[79])
        self.assertTrue(events[80])
        self.assertAlmostEqual(threshold[81] - threshold[80], 0.000003)
        self.assertEqual(rate[80], 1)
        self.assertFalse(ready.any())
        changed = xyz.copy()
        changed[120:, 0] = 4
        for a, b in zip(phan_detector(changed, 100), (score, threshold, events, rate, ready, differences), strict=True):
            np.testing.assert_array_equal(a[:120], b[:120])
