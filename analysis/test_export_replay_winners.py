import json
from pathlib import Path
import unittest

import numpy as np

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
        self.assertIn("Deep breathing · color target", next(
            row["wins"] for row in other if row["method"] == ["MesmerPrism-inspired", "XZ PCA, adaptive bounds"]
        ))

    def test_preview_positions_follow_the_balanced_display_joint_rank(self):
        root = Path(__file__).resolve().parents[1]
        scores = json.loads((root / "docs/replay/pilot-feedback-agreement.json").read_bytes())
        catalog = winner_catalog(scores)
        positions = {tuple(entry["method"]): entry["rank"] for entry in catalog}
        display = scores["groups"]["Condition-balanced pilot ranking"]["display"]
        ranked = sorted(display, key=lambda row: (-row[1], row[8] if row[8] is not None else float("inf")))
        shortlist = [tuple(scores["methods"][row[0]]) for row in ranked if tuple(scores["methods"][row[0]]) in positions]
        self.assertEqual([positions[method] for method in shortlist], list(range(1, 17)))

    def test_projection_preserves_inference_time_and_missing_samples(self):
        time = np.array([4.99, 5.09, 5.19, 5.29, 5.39])
        samples = np.arange(10.).reshape(5, 2)
        available = np.array([True, True, False, True, True])
        self.assertEqual(trial_rows(time, samples, available, 5., 5.35),
                         [[90, 2., 3.], [190, None, None], [290, 6., 7.]])
