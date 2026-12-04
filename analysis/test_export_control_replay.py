import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from benchmark_paired_deviations import evaluate, released_estimates
from benchmark_polar_correlation import ROOT, balanced, load_trials
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from export_control_replay import COLUMNS


class ControlReplayTest(unittest.TestCase):
    def test_in_memory_control_projection_can_be_scored_before_an_old_file_exists(self):
        trial = SimpleNamespace(
            condition="normal",
            repeat=5,
            pilot=1,
            number=12,
            elapsed_ms=np.array([50, 150]),
            references=np.array([[0.4, 0.01], [0.5, 0.02]]),
        )

        def projection(key, levels):
            return {
                "columns": [key],
                "trials": [
                    {
                        "condition": "normal",
                        "repeat": 5,
                        "tracks": [[[50, levels[0]], [150, levels[1]]]],
                    }
                ],
            }

        with tempfile.TemporaryDirectory() as temp:
            replay = Path(temp)
            (replay / "pilot-winners-harmonic.json").write_text(
                json.dumps(projection("harmonic_guarded", [0.6, 0.7]))
            )
            estimates, methods = released_estimates(
                replay, [trial], control_projection=projection("fresh", [0.2, 0.3])
            )
        self.assertEqual(methods, ["fresh", "harmonic_guarded", "recorded_cue"])
        np.testing.assert_array_equal(
            estimates[1, 12], [[0.2, 0.6, 0.4], [0.3, 0.7, 0.5]]
        )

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
        estimates, names = released_estimates(replay, reserved)
        paired = evaluate(reserved, estimates, names)["balanced"]
        display = metadata["repeat_differences"]
        self.assertEqual(set(display), {"pairs", "scored_ticks", "scores"})
        self.assertEqual(display["pairs"], paired["pairs"])
        self.assertEqual(display["scored_ticks"], paired["scored_ticks"])
        self.assertEqual(
            list(display["scores"]), [*COLUMNS, "harmonic_guarded", "recorded_cue"]
        )
        for key in names:
            self.assertEqual(
                display["scores"][key],
                {
                    measure: paired["methods"][key][measure]
                    for measure in ("delta_r", "delta_slope")
                },
            )
