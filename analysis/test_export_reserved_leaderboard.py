import json
import unittest

from benchmark_feedback_agreement import REFERENCE
from benchmark_polar_correlation import ROOT, load_trials
from export_reserved_leaderboard import HARMONIC, RESERVED, add_reserved_scores


class ReservedLeaderboardTest(unittest.TestCase):
    def test_reserved_scope_matches_report_and_rebuilds_without_renumbering(self):
        replay = ROOT / "docs/replay"
        benchmark = json.loads((replay / "pilot-feedback-agreement.json").read_bytes())
        expected = benchmark["groups"].pop(RESERVED)
        original_first = next(iter(benchmark["groups"]))
        original_methods = benchmark["methods"].copy()
        catalog = json.loads((replay / "pilot-winners.json").read_bytes())["entries"]
        report = json.loads((ROOT / "docs/polar-tracking/correlation/scores.json").read_bytes())
        result = add_reserved_scores(benchmark, catalog, load_trials(replay, include_setup=True))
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
