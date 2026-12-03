import json
import subprocess
import unittest

from benchmark_feedback_agreement import REFERENCE
from benchmark_polar_correlation import ROOT, load_trials
from export_reserved_leaderboard import (
    HARMONIC,
    RESERVED,
    add_reserved_scores,
    harmonic_projection,
    harmonic_waveforms,
)


class ReservedLeaderboardTest(unittest.TestCase):
    def test_reserved_scope_matches_report_and_rebuilds_without_renumbering(self):
        replay = ROOT / "docs/replay"
        benchmark = json.loads((replay / "pilot-feedback-agreement.json").read_bytes())
        expected = benchmark["groups"].pop(RESERVED)
        original_first = next(iter(benchmark["groups"]))
        original_methods = benchmark["methods"].copy()
        catalog = json.loads((replay / "pilot-winners.json").read_bytes())["entries"]
        report = json.loads((ROOT / "docs/polar-tracking/correlation/scores.json").read_bytes())
        recordings = load_trials(replay, include_setup=True)
        waveforms = harmonic_waveforms(recordings)
        result = add_reserved_scores(benchmark, catalog, recordings, waveforms)
        score_group = result["groups"][RESERVED]

        self.assertEqual(next(iter(result["groups"])), original_first)
        self.assertEqual(result["methods"], list(map(tuple, original_methods)))
        self.assertEqual(score_group, expected)
        self.assertEqual(score_group["scored"], 24)
        for mode in ("raw", "display"):
            self.assertEqual(len(score_group[mode]), len(catalog) + len(HARMONIC) + 1)
            self.assertTrue(all(row[1] == 24 for row in score_group[mode]))

        raw = {result["methods"][row[0]]: row for row in score_group["raw"]}
        for key, method in zip(("motion_guard", "frozen_candidate", "rate_fallback"), HARMONIC, strict=True):
            scores = report[key]["reserved"]
            self.assertAlmostEqual(raw[method][2], scores["target_r"], places=6)
            self.assertAlmostEqual(raw[method][5], scores["belt_r"], places=6)
        self.assertAlmostEqual(
            raw[REFERENCE][2],
            report["extended_setup_comparison"]["belt_selected_reserved"]["vernier_target_r"],
            places=6,
        )

        projection = harmonic_projection(recordings, waveforms)
        self.assertEqual(projection, json.loads((replay / "pilot-winners-harmonic.json").read_bytes()))
        columns = subprocess.check_output(
            [
                "node",
                "--input-type=module",
                "-e",
                (
                    "import {HARMONIC_CHANNELS} from './docs/replay/comparison.js';"
                    "console.log(JSON.stringify(HARMONIC_CHANNELS.map(channel=>channel.id)));"
                ),
            ],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(json.loads(columns), projection["columns"])
        tracks = {(slot["condition"], slot["repeat"]): slot["tracks"] for slot in projection["trials"]}
        self.assertEqual(len(tracks), 36)
        for t in recordings:
            rows = tracks[t.condition, t.repeat][t.pilot - 1]
            self.assertEqual([row[0] for row in rows], t.elapsed_ms.tolist())
            self.assertEqual(any(value is not None for row in rows for value in row[1:]), t.number != 1)
