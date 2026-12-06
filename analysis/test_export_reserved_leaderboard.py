import json
import subprocess
import unittest

from benchmark_feedback_agreement import REFERENCE
from benchmark_polar_correlation import ROOT, load_trials
from export_reserved_leaderboard import (
    CONTROL_FAMILY,
    HARMONIC,
    RESERVED,
    REST_GAIN,
    add_reserved_scores,
    control_waveforms,
    harmonic_projection,
    harmonic_waveforms,
)


class ReservedLeaderboardTest(unittest.TestCase):
    def test_reserved_scope_matches_report_and_rebuilds_without_renumbering(self):
        replay = ROOT / "docs/replay"
        benchmark = json.loads((replay / "pilot-feedback-agreement.json").read_bytes())
        expected = benchmark["groups"].pop(RESERVED)
        original_groups = benchmark["groups"].copy()
        original_methods = benchmark["methods"].copy()
        catalog = json.loads((replay / "pilot-winners.json").read_bytes())["entries"]
        report = json.loads((ROOT / "docs/polar-tracking/correlation/scores.json").read_bytes())
        recordings = load_trials(replay, include_setup=True)
        waveforms = harmonic_waveforms(recordings)
        control = control_waveforms(replay, recordings)
        result = add_reserved_scores(benchmark, catalog, recordings, {**waveforms, **control})
        score_group = result["groups"][RESERVED]

        self.assertEqual(next(iter(result["groups"])), RESERVED)
        self.assertEqual({name: group for name, group in result["groups"].items() if name != RESERVED}, original_groups)
        self.assertEqual(result["methods"], list(map(tuple, original_methods)))
        self.assertEqual(score_group, expected)
        self.assertEqual(score_group["scored"], 24)
        for mode in ("raw", "display"):
            self.assertEqual(len(score_group[mode]), len(catalog) + len(HARMONIC) + len(control) + 1)
            for row in score_group[mode]:
                if mode == "display" and row[1] < 24:
                    self.assertEqual(row[2:], [None] * 7)
                else:
                    self.assertEqual(row[1], 24)
                    self.assertNotIn(None, row[2:8])
                    self.assertEqual(row[8] is None, result["methods"][row[0]] == REFERENCE)

        raw = {result["methods"][row[0]]: row for row in score_group["raw"]}
        display = {result["methods"][row[0]]: row for row in score_group["display"]}
        self.assertLess(display[CONTROL_FAMILY, "control_stage_range"][1], 24)
        published = json.loads((replay / "pilot-control-scores.json").read_bytes())["scores"]
        published[REST_GAIN] = json.loads((replay / "pilot-rest-gain.json").read_bytes())["scores"]
        for method in control:
            self.assertAlmostEqual(raw[method][5], published[method[1]]["r"], places=5)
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
                    "import {ADDITIONAL_RANKED_TRACKERS} from './docs/replay/comparison.js';"
                    "console.log(JSON.stringify(ADDITIONAL_RANKED_TRACKERS.map(({id,method})=>[id,method])));"
                ),
            ],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
        )
        registered = json.loads(columns)
        self.assertEqual([identifier for identifier, _ in registered[:len(HARMONIC)]], projection["columns"])
        self.assertEqual([tuple(method) for _, method in registered], [*HARMONIC, *control])
        tracks = {(slot["condition"], slot["repeat"]): slot["tracks"] for slot in projection["trials"]}
        self.assertEqual(len(tracks), 36)
        for t in recordings:
            rows = tracks[t.condition, t.repeat][t.pilot - 1]
            self.assertEqual([row[0] for row in rows], t.elapsed_ms.tolist())
            self.assertEqual(any(value is not None for row in rows for value in row[1:]), t.number != 1)
