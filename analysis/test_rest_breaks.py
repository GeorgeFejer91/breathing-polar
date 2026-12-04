import unittest

import numpy as np
from benchmark_rest_breaks import METHODS, block_scores, rest_breaks


class RestBreakTests(unittest.TestCase):
    def test_scored_rest_is_between_the_right_trials_with_no_target_samples(self):
        trials = [(n, "test", 1, n * 100, n * 100 + 5) for n in range(1, 37)]
        times = np.array([910, 990, 1810, 1890, 2710, 2790])
        labels = []
        for block, after in enumerate((9, 18, 27), 1):
            labels.extend(
                (
                    f"rest_start|block={block}|after_trial={after}",
                    f"rest_end|block={block}|outcome=timeout",
                )
            )
        rests = rest_breaks(times, labels, trials, times[1::2])
        self.assertEqual(rests[0], (9, 910, 990, "timeout"))
        self.assertEqual([r[0] for r in rests], [9, 18, 27])
        with self.assertRaisesRegex(ValueError, "Target samples"):
            rest_breaks(times, labels, trials, np.array([910]))
        for changed in (
            [labels[0], "rest_end|block=2", *labels[2:]],
            ["rest_start|block=1|after_trial=8", *labels[1:]],
            labels[:-1],
        ):
            with self.assertRaises(ValueError):
                rest_breaks(times[: len(changed)], changed, trials, np.array([]))
        with self.assertRaisesRegex(ValueError, "after trial 9"):
            rest_breaks(np.r_[900, times[1:]], labels, trials, np.array([]))

    def test_signed_gains_offsets_and_phase_preserve_the_fixed_scale(self):
        t = np.arange(900) / 10
        belt = 0.4 * np.sin(2 * np.pi * t / 6)
        waves = dict(
            zip(METHODS, (2 * belt + 0.7, -0.5 * belt, np.ones_like(belt)), strict=True)
        )
        waves[METHODS[1]][-1] = np.nan
        report = block_scores(t, belt, waves)
        self.assertEqual((report["ticks"], report["shared_ticks"]), (900, 899))
        a, b, flat = list(report["methods"].values())
        self.assertEqual((a["polar_ticks"], b["polar_ticks"]), (900, 899))
        for row, gain, sign in ((a, 2, 1), (b, -0.5, -1)):
            self.assertAlmostEqual(row["r"], sign)
            self.assertAlmostEqual(row["plv"], 1)
            self.assertAlmostEqual(row["depth_ratio_at_vernier_turns"], gain)
            self.assertAlmostEqual(row["return_ratio_at_vernier_turns"], gain)
        error = belt[:-1] + 0.7
        self.assertAlmostEqual(a["mean_level_difference"], error.mean())
        self.assertAlmostEqual(a["level_rmse"], np.sqrt(np.mean(error**2)))
        self.assertIsNone(flat["r"])
        self.assertIsNone(flat["plv"])
        self.assertAlmostEqual(flat["depth_ratio_at_vernier_turns"], 0)
        with self.assertRaisesRegex(ValueError, "10 Hz"):
            block_scores(np.r_[t[:100], t[101:]], belt, waves)
        waves[METHODS[1]][500] = np.nan
        with self.assertRaisesRegex(ValueError, "continuous"):
            block_scores(t, belt, waves)


if __name__ == "__main__":
    unittest.main()
