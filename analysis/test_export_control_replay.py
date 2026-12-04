import json
import subprocess
import unittest

import numpy as np
from benchmark_polar_correlation import ROOT, balanced, load_trials
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from export_control_replay import COLUMNS


class ControlReplayTest(unittest.TestCase):
    def test_scored_waveforms_use_the_original_clock_and_match_the_display_table(self):
        replay = ROOT / "docs/replay"
        projection = json.loads((replay / "pilot-winners-control.json").read_bytes())
        metadata = json.loads((replay / "pilot-control-scores.json").read_bytes())
        catalog = subprocess.check_output(
            [
                "node",
                "--input-type=module",
                "-e",
                (
                    "import {CONTROL_CHANNELS} from './docs/replay/comparison.js';"
                    "console.log(JSON.stringify(CONTROL_CHANNELS.map(channel=>channel.id)));"
                ),
            ],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(list(COLUMNS), projection["columns"])
        self.assertEqual(json.loads(catalog), projection["columns"])
        slots = {
            (row["condition"], row["repeat"]): row["tracks"]
            for row in projection["trials"]
        }
        self.assertEqual(len(slots), 36)
        reserved, scores = [], []
        for trial in load_trials(replay, include_setup=True):
            rows = slots[trial.condition, trial.repeat][trial.pilot - 1]
            self.assertEqual([row[0] for row in rows], trial.elapsed_ms.tolist())
            values = np.asarray([row[1:] for row in rows], dtype=float)
            if trial.number == 1:
                self.assertTrue(np.isnan(values).all())
                continue
            if trial.repeat >= 5:
                reserved.append(trial)
                region = trial.score_span
                scores.append(
                    vernier_scores(trial.references[region, 1], values[region])
                )
        self.assertEqual(len(reserved), metadata["reserved_trials"])
        aggregates = balanced(np.asarray(scores), reserved, range(len(reserved)))
        # The browser traces are rounded to six decimal places after scoring.
        score_keys = (
            "r",
            "plv",
            "depth_ratio_at_vernier_turns",
            "return_ratio_at_vernier_turns",
            "level_rmse",
        )
        for label, results in zip(COLUMNS, aggregates, strict=True):
            for name in score_keys:
                self.assertAlmostEqual(
                    results[OUTCOMES.index(name)],
                    metadata["scores"][label][name],
                    places=5,
                )
