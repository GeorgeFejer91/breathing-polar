import unittest

import numpy as np
from benchmark_deviation_transfer import (
    DELAYS,
    MOTION_LIMIT,
    estimate,
    features,
    fit_motion,
)
from benchmark_volitional_posture import lag_deltas


class DeviationTransferTests(unittest.TestCase):
    def test_pair_training_rejects_shared_cue_and_shuffled_traces(self):
        rng = np.random.default_rng(16)
        cue = np.sin(np.arange(400) * 0.063)
        idx = np.arange(len(cue))
        groups = {"same condition": [(1, 2, idx, idx)]}
        data = {}
        for n in (1, 2):
            motion = cue + rng.normal(0, 0.15, len(cue))
            base = 0.2 * cue
            belt = 0.5 + base + 0.3 * motion + 0.8 * cue
            data[n] = base, motion[:, None], belt
        paired = fit_motion(groups, data, 1, 0, "paired")
        absolute = fit_motion(groups, data, 1, 0, "absolute")
        shuffled = fit_motion(groups, data, 1, 0, "shuffled")
        self.assertAlmostEqual(paired[0], 0.3)
        self.assertGreater(absolute[0], 0.9)
        self.assertAlmostEqual(shuffled[0], 0.0)
        # Both assignments have the very same shared cue. Reversing the belt
        # trace assignments reverses the paired coefficient.
        swapped = {a: (*data[a][:2], data[3 - a][2]) for a in (1, 2)}
        self.assertAlmostEqual(fit_motion(groups, swapped, 1, 0, "paired")[0], -0.3)

    def test_sustained_level_and_finite_motion_correction(self):
        time = np.arange(351) / 10
        x = np.interp(
            time,
            [0, 4, 8, 12, 16, 20, 24, 27, 35],
            [0, 1.4, 1.4, -0.7, -0.7, 0.3, 0.3, 2.0, 2.0],
        )
        motion = lag_deltas(np.c_[x, -0.2 * x], DELAYS)
        extreme_fit = np.linspace(-12, 24, motion.shape[1])
        for gain in (1.0, 1.4):
            base = 0.5 + gain * x
            output = estimate(x, motion, gain, extreme_fit)
            self.assertLessEqual(np.max(abs(output - base)), MOTION_LIMIT + 1e-12)
            for start, stop in ((4, 8), (12, 16), (20, 24), (27, 35)):
                settled = (time >= start + max(DELAYS) / 10) & (time <= stop)
                np.testing.assert_array_equal(output[settled], base[settled])
            self.assertGreater(output[-1], 2.0)
            self.assertLess(output[155], 0)

    def test_frozen_features_depend_only_on_received_packets(self):
        packet = np.arange(306) * 0.36
        clock = np.arange(1090) / 10
        angle = 0.04 * np.sin(2 * np.pi * 0.1 * (packet - 35))
        xyz = np.c_[np.sin(angle), 0.003 * np.cos(0.83 * packet), np.cos(angle)]
        xyz *= (1 + 0.002 * np.sin(1.3 * packet))[:, None]
        raw = np.repeat(xyz * 1000, 36, axis=0)
        anchors = {30: xyz[(np.arange(300) / 10 / 0.36).astype(int)]}
        windows = [(1, "setup", 1, 35.0, 75.0)]

        def run(p, v, r, t):
            return features((p, v, anchors, windows, t, None, (None, r, 100)))

        base, history = run(packet, xyz, raw, clock)
        cutoff = 86.41
        keep = packet < cutoff
        prefix = clock < cutoff
        changed = xyz.copy()
        changed[~keep] = changed[~keep, ::-1] + 0.5
        different = run(packet, changed, np.repeat(changed * 1000, 36, axis=0), clock)
        limited = run(packet[keep], xyz[keep], raw[: 36 * sum(keep)], clock[prefix])
        for original, replaced, truncated in zip(
            (base, history), different, limited, strict=True
        ):
            np.testing.assert_array_equal(original[prefix], replaced[prefix])
            np.testing.assert_allclose(original[prefix], truncated, rtol=0, atol=1e-13)
            self.assertTrue(np.all(np.isnan(original[clock < 55.0])))
            self.assertTrue(np.all(np.isfinite(original[(clock >= 55.0) & prefix])))
        self.assertGreater(np.max(abs(different[0][~prefix] - base[~prefix])), 1.0)


if __name__ == "__main__":
    unittest.main()
