import json
import unittest

import numpy as np
from benchmark_marked_rest_offset import METRICS, anchor_level, compare, error_power
from benchmark_paired_deviations import released_estimates
from benchmark_polar_correlation import load_trials
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from reconstruct_pilot_feedback import ROOT


class MarkedRestOffsetTest(unittest.TestCase):
    def test_selectable_replay_reproduces_the_scored_belt_comparison(self):
        replay = ROOT / "docs/replay"
        release = json.loads((replay / "pilot-rest-gain.json").read_bytes())
        trials = load_trials(replay, include_setup=True)
        bank, columns = released_estimates(replay, trials)
        rows = {(row["pilot"], row["number"]): row for row in release["trials"]}
        self.assertEqual(len(rows), len(trials))
        measures = [OUTCOMES.index(key) for key in METRICS]
        verified = []
        for t in trials:
            row = rows[t.pilot, t.number]
            setup = release["pilots"][str(t.pilot)]
            self.assertEqual((row["condition"], row["repeat"]), (t.condition, t.repeat))
            self.assertEqual(
                row["recent_rest"] is None, t.number <= setup["gain_setup_trial"]
            )
            self.assertEqual(row["scores"] is not None, t.repeat in (5, 6))
            if row["scores"] is None:
                continue
            parent = bank[t.pilot, t.number][
                t.score_span, columns.index(release["parent"])
            ]
            adjusted = setup["first_rest"] + setup["gain"] * (
                parent - row["recent_rest"]
            )
            belt = t.references[t.score_span, 1]
            measured = vernier_scores(belt, adjusted[:, None])[0, measures]
            # The public parent trace is rounded to six decimal places.
            np.testing.assert_allclose(
                measured, [row["scores"][k] for k in METRICS], rtol=0, atol=8e-6
            )
            verified.append(measured)
        self.assertEqual(len(verified), 24)
        np.testing.assert_allclose(
            np.mean(verified, axis=0),
            [release["scores"][k] for k in METRICS],
            rtol=0,
            atol=8e-6,
        )

    def test_only_preceding_half_open_rest_determines_anchor(self):
        clock = np.arange(400) / 10
        x = clock.copy()
        # A later posture displacement or missing future samples cannot change this median.
        x[200:] = np.nan
        self.assertAlmostEqual(anchor_level(x, clock, 10, 20, 20), 14.95)
        with self.assertRaises(ValueError):
            anchor_level(x, clock, 10, 20, 19.9)
        with self.assertRaises(ValueError):
            anchor_level(x, clock, 10, 19.7, 20)
        for missing in (100, 145, 199):
            keep = np.arange(len(clock)) != missing
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                anchor_level(x[keep], clock[keep], 10, 20, 21)
        x[145] = np.nan
        with self.assertRaises(ValueError):
            anchor_level(x, clock, 10, 20, 21)

    def test_one_constant_corrects_height_but_preserves_gains_and_time_agreement(self):
        reference = 0.5 + np.sin(np.arange(400) * 2 * np.pi / 80)
        old, new = compare(reference, reference + 1.7, -1.7)["methods"].values()
        for key in (
            "upper_mae_at_vernier_peak",
            "lower_mae_at_vernier_trough",
            "level_rmse",
        ):
            self.assertAlmostEqual(old[key], 1.7)
            self.assertAlmostEqual(new[key], 0)
        for key in (
            "r",
            "plv",
            "depth_ratio_at_vernier_turns",
            "return_ratio_at_vernier_turns",
        ):
            self.assertAlmostEqual(old[key], new[key])
            self.assertAlmostEqual(new[key], 1)

    def test_decomposition_weights_unequal_slots_by_ticks(self):
        error = np.array([3, 5, 4, 0, 2])
        parts = error_power(error, np.array([0, 0, 0, 1, 1]))
        self.assertAlmostEqual(parts["block_offset"], 2.8**2)
        self.assertAlmostEqual(parts["within_10s"], 4 / 5)
        self.assertAlmostEqual(sum(parts.values()), np.mean(error**2))

    def test_gain_around_the_recent_rest_recovers_variable_depth(self):
        y = 0.1 + np.sin(np.arange(400) * 2 * np.pi / 80)
        recent_rest = 0.75
        x = recent_rest + (y - 0.1) / 1.4
        result = compare(y, x, 0.1 - recent_rest, rest_level=recent_rest, gain=1.4)[
            "methods"
        ]
        self.assertAlmostEqual(
            result["rest_offset"]["depth_ratio_at_vernier_turns"], 1 / 1.4
        )
        self.assertAlmostEqual(result["rest_offset_and_gain"]["level_rmse"], 0)
        self.assertAlmostEqual(
            result["rest_offset_and_gain"]["return_ratio_at_vernier_turns"], 1
        )


if __name__ == "__main__":
    unittest.main()
