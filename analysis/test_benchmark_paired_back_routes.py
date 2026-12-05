import unittest
from unittest.mock import patch

import numpy as np
from benchmark_paired_back_routes import ROUTES, hold_route_scores, route_scores
from benchmark_paired_rotor_geometry import setup
from benchmark_straight_back_support import AXLES


class PairedBackRoutesTest(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(60) / 50
        self.reference = np.column_stack((self.time * 1000, self.time))
        self.motion = np.zeros((len(self.time), len(AXLES) + 3))
        self.tracks = {}
        for i, route in enumerate(ROUTES, 1):
            self.tracks[route] = {
                "subject": {
                    "span": i,
                    "setup_input": i * np.linspace(-1, 1, len(self.time)),
                    "setup_angle": self.motion,
                    "reference_scale": (3, 5),
                    "trials": [
                        (
                            self.time,
                            i * self.time,
                            self.motion,
                            self.time,
                            51,
                            self.reference,
                        ),
                    ],
                }
            }

    @patch("benchmark_paired_back_routes.summarize_standing")
    @patch("benchmark_paired_back_routes.paired_trial")
    @patch("benchmark_paired_back_routes.standing_waves")
    def test_routes_share_one_trial_and_keep_their_own_setup_scales(
        self, waves, trial, summary
    ):
        waves.side_effect = lambda t, travel, *_args, **_kwargs: {
            method: travel
            for method in ("optical width", "0 ms offset", "90 ms offset")
        }
        route_scores(self.tracks, axis=0, geometry=setup(20), quiet=(None, None))

        trial.assert_called_once()
        (_, series, _), reference = trial.call_args.args
        self.assertIs(reference, self.reference)
        self.assertTrue(trial.call_args.kwargs["match_waveforms"])
        self.assertEqual(len(series), len(ROUTES) * 3)
        self.assertEqual(trial.call_args.kwargs["step_signals"], series)
        scales = trial.call_args.kwargs["phase_calibration"]
        self.assertEqual(scales["reference"], (3, 5))
        self.assertEqual(scales["guided / optical path"], (0, 2))
        self.assertGreater(
            scales["guided / 0 ms offset"][1], scales["straight / 0 ms offset"][1]
        )
        self.assertEqual(tuple(series), summary.call_args.args[1])

    def test_reports_misaligned_trials_instead_of_combining_different_breaths(self):
        trial = self.tracks["guided"]["subject"]["trials"]
        trial[0] = (self.time + 0.02, *trial[0][1:])
        with self.assertRaisesRegex(ValueError, "same standing trial"):
            route_scores(self.tracks, axis=0, geometry=setup(20), quiet=(None, None))

    def test_isolated_guide_shift_looks_like_breath_motion_only_on_guided_paths(self):
        scores = hold_route_scores(setup(20), (None, None))
        straight = scores["straight"]
        self.assertEqual(straight["false_step_mm"], [0.0, 0.0])
        self.assertGreater(max(scores["guided"]["false_step_mm"]), 0.07)
        self.assertGreater(min(scores["guide_out_10"]["false_step_mm"]), 0.35)
        for result in scores.values():
            self.assertEqual(result["complete_holds"], 2)
            low, high = sorted(result["held_level_mm"])
            self.assertLess(low, -29)
            self.assertGreater(high, 29)
            self.assertGreater(min(result["reversal_mm"]), 0.5)
