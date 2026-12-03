import json
from pathlib import Path
import unittest

import numpy as np

from benchmark_replay_shortlist import direct_waveforms
from export_replay_winners import winner_catalog, trial_rows


class WinnerReplayTest(unittest.TestCase):
    def test_selects_six_overall_and_ten_other_recorded_winners(self):
        root = Path(__file__).resolve().parents[1]
        scores = json.loads((root / "docs/replay/pilot-feedback-agreement.json").read_bytes())
        catalog = winner_catalog(scores)
        overall = [row for row in catalog if row["group"] == "overall"]
        other = [row for row in catalog if row["group"] == "other"]
        self.assertEqual(len(overall), 6)
        self.assertEqual(len(other), 10)
        self.assertEqual(sorted(row["rank"] for row in overall), list(range(1, 7)))
        self.assertEqual(sorted(row["rank"] for row in other), list(range(7, 17)))
        self.assertEqual(len({row["id"] for row in catalog}), 16)
        self.assertIn("Vernier correlation", next(
            row["wins"] for row in catalog if row["label"] == "Paced tilt · 10 s"
        ))
        self.assertIn("Negative-X tilt · no setup", {row["label"] for row in overall})

    def test_preview_positions_follow_the_balanced_display_joint_rank(self):
        root = Path(__file__).resolve().parents[1]
        scores = json.loads((root / "docs/replay/pilot-feedback-agreement.json").read_bytes())
        catalog = winner_catalog(scores)
        positions = {tuple(entry["method"]): entry["rank"] for entry in catalog}
        replay = scores["groups"]["Later trials · replay ranking"]
        self.assertEqual((replay["scored"], replay["trials"]), (70, 70))
        display = replay["display"]
        self.assertEqual({row[1] for row in display}, {70})
        ranked = sorted(display, key=lambda row: (-row[1], row[8] if row[8] is not None else float("inf")))
        shortlist = [tuple(scores["methods"][row[0]]) for row in ranked if tuple(scores["methods"][row[0]]) in positions]
        self.assertEqual([positions[method] for method in shortlist], list(range(1, 17)))

    def test_projection_preserves_inference_time_and_missing_samples(self):
        time = np.array([4.99, 5.09, 5.19, 5.29, 5.39])
        samples = np.arange(10.).reshape(5, 2)
        available = np.array([True, True, False, True, True])
        self.assertEqual(trial_rows(time, samples, available, 5., 5.35),
                         [[90, 2., 3.], [190, None, None], [290, 6., 7.]])

    def test_direct_trackers_keep_the_latest_change_and_reset_after_a_gap(self):
        samples = np.array([[0., 0., 1.], [.04, 0., 1.], [0., 0., 0.], [.03, 0., 1.]])
        available = np.array([True, True, False, True])
        full = dict(direct_waveforms(samples, available))
        prefix = dict(direct_waveforms(samples[:2], available[:2]))
        for key, wave in full.items():
            np.testing.assert_array_equal(wave[:2], prefix[key])
            self.assertLess(wave[1], .1)
            self.assertTrue(np.isnan(wave[2]))
            self.assertEqual(wave[3], .5)
