import json
import unittest
from pathlib import Path

import numpy as np
from benchmark_replay_shortlist import direct_waveforms
from export_control_replay import (
    COLUMNS,
    COUPLING_COLUMN,
    PACKET_MEAN_COLUMNS,
    POSE_MIDPOINT_COLUMN,
    POSE_STEP_COLUMN,
    POSTURE_COLUMNS,
    RECALIBRATION_COLUMNS,
)
from export_replay_winners import trial_rows, winner_catalog


class WinnerReplayTest(unittest.TestCase):
    def test_control_projection_preserves_unclipped_levels_on_the_same_clock(self):
        replay = Path(__file__).resolve().parents[1] / "docs/replay"

        def read(name):
            return json.loads((replay / f"pilot-{name}.json").read_bytes())

        control = read("winners-control")
        previous = read("winners-harmonic")
        scores = read("control-scores")
        normal_setup = [COLUMNS.index(name) for name in ("control_stage_normal_center", "control_hold_stable")]
        rest_anchored = [COLUMNS.index(name) for name in (COUPLING_COLUMN, *PACKET_MEAN_COLUMNS, *POSTURE_COLUMNS, *RECALIBRATION_COLUMNS, POSE_STEP_COLUMN, POSE_MIDPOINT_COLUMN)]
        parent, centered = map(COLUMNS.index, (POSE_STEP_COLUMN, POSE_MIDPOINT_COLUMN))
        shifts = {1: -0.1023472186568126, 2: -0.27618742120242623}
        coupling_unavailable = {(t["pilot"], t["condition"], t["repeat"])
                                for t in read("rest-gain")["trials"] if t["recent_rest"] is None}
        setup_trials = []
        for recording in read("original-replay")["recordings"]:
            keys = [(trial["condition"], trial["repeat"]) for trial in recording]
            setup_trials.append(set(keys[: keys.index(("normal", 1)) + 1]))
        self.assertEqual(control["columns"], list(COLUMNS))
        self.assertEqual(scores["reserved_trials"], 24)
        expected = {(t["condition"], t["repeat"]): t["tracks"] for t in previous["trials"]}
        self.assertEqual(len(control["trials"]), len(expected))
        pairs = (
            (COLUMNS.index("control_tilt"), COLUMNS.index("control_tilt_high")),
            (COLUMNS.index("control_gravity"), COLUMNS.index("control_gravity_high")),
        )
        emitted = []
        for trial in control["trials"]:
            previous_tracks = expected[trial["condition"], trial["repeat"]]
            for pilot, (new, old, setup) in enumerate(zip(trial["tracks"], previous_tracks, setup_trials, strict=True), 1):
                self.assertEqual([row[0] for row in new], [row[0] for row in old])
                values = np.asarray([row[1:] for row in new], dtype=float)
                finite = np.isfinite(values)
                expected_mask = np.broadcast_to(finite[:, :1], finite.shape).copy()
                if (trial["condition"], trial["repeat"]) in setup:
                    expected_mask[:, normal_setup] = False
                if (pilot, trial["condition"], trial["repeat"]) in coupling_unavailable:
                    expected_mask[:, rest_anchored] = False
                np.testing.assert_array_equal(finite, expected_mask)
                np.testing.assert_allclose(values[:, centered], values[:, parent] + shifts[pilot], atol=1e-6)
                usable = values[np.isfinite(values[:, 0])]
                for standard, high in pairs:
                    np.testing.assert_allclose(usable[:, high] - 0.5, (usable[:, standard] - 0.5) * 1.75, atol=2e-6)
                emitted.extend(values[finite])
        self.assertLess(scores["scale"][0], min(emitted))
        self.assertLess(min(emitted), 0)
        self.assertGreater(scores["scale"][1], max(emitted))
        self.assertGreater(max(emitted), 1)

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
