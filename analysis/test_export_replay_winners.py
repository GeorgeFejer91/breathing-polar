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
        self.assertEqual(len({row["id"] for row in catalog}), 16)
        self.assertIn("Deep breathing · color target", next(
            row["wins"] for row in other if row["method"] == ["MesmerPrism-inspired", "XZ PCA, adaptive bounds"]
        ))

    def test_projection_preserves_inference_time_and_missing_samples(self):
        time = np.array([4.99, 5.09, 5.19, 5.29, 5.39])
        samples = np.arange(10.).reshape(5, 2)
        available = np.array([True, True, False, True, True])
        self.assertEqual(trial_rows(time, samples, available, 5., 5.35),
                         [[90, 2., 3.], [190, None, None], [290, 6., 7.]])
