import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from benchmark_pilot_height_transfer import earlier_recording, fixed_maps
from score_wearer_control import waveform


class PilotHeightTransferTest(unittest.TestCase):
    def test_fit_uses_only_complete_samples_before_the_first_reserved_trial(self):
        reference = np.array([0.0, 0.8, 0.5, 0.9, 0.2])
        observed = (reference + 0.3)[:, None]
        observed[1] = np.nan
        trials = [
            SimpleNamespace(
                pilot=1,
                number=number,
                condition="normal",
                score_span=slice(None),
                references=np.column_stack((reference, reference)),
            )
            for number in range(1, 7)
        ]
        with patch(
            "benchmark_pilot_height_transfer.trial_levels", return_value=observed
        ) as levels:
            maps, coverage = earlier_recording(
                1, trials, [trials[3], trials[5]], {}, {}
            )
        self.assertEqual(
            [call.args[0].number for call in levels.call_args_list], [2, 3]
        )
        self.assertEqual(coverage, {"trials_by_condition": {"normal": 2}, "samples": 8})
        np.testing.assert_allclose(maps["offset"][1], [-0.3])

    def test_fixed_gain_and_offset_transfers_without_changing_correlation(self):
        reference = np.array([0.0, 0.8, 0.5, 0.9, 0.2])
        setup = (1.5 * reference + 0.25)[:, None]
        maps = fixed_maps(reference, setup)
        held_reference = np.array([-0.2, 1.4, 1.4, 1.4, 0.2, -0.2])
        held = 1.5 * held_reference + 0.25
        for key in ("offset", "least_squares", "variance_match"):
            low_gain, zero = maps[key]
            adjusted = held * low_gain[0] + zero[0]
            self.assertAlmostEqual(waveform(held_reference, adjusted)["signed_r"], 1.0)
            self.assertEqual(adjusted[1], adjusted[3])
            if key != "offset":
                np.testing.assert_allclose(adjusted, held_reference)
