import unittest

import numpy as np
from benchmark_paired_angular_depth import chord_depth, summarize


class PairedAngularDepthTest(unittest.TestCase):
    def test_direction_is_rotation_invariant_and_projected_chord_uses_the_same_packets(
        self,
    ):
        hi = np.array([0.5, 0, np.sqrt(0.75)])
        lo = np.array([-0.5, 0, np.sqrt(0.75)])
        # A large minority artifact and per-packet scale differences leave both medians at 60 degrees.
        high = np.vstack([hi, 2 * hi, 0.5 * hi, hi, -hi])
        low = np.vstack([lo, 1.2 * lo, lo])
        axis = np.array([1.0, 0, 0])
        np.testing.assert_allclose(chord_depth(high, low, axis), [60.0, 60.0])
        np.testing.assert_allclose(chord_depth(high, low, [0.0, 1, 0]), [60.0, 0])
        rotation, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))
        np.testing.assert_allclose(
            chord_depth(high @ rotation, low @ rotation, axis @ rotation), [60.0, 60.0]
        )
        partial = chord_depth(high, low, [np.sqrt(0.5), np.sqrt(0.5), 0])
        self.assertAlmostEqual(partial[1], np.rad2deg(2 * np.arcsin(np.sqrt(0.5) / 2)))
        with self.assertRaises(ValueError):
            chord_depth(high, low, [3, 0, 0])

    def test_raw_and_projected_sign_disagreement_and_missing_own_turns_are_counted(
        self,
    ):
        # First example increased on the belt; the second decreased. The third is unobservable.
        a = {
            "belt_delta": 0.2,
            "belt_turns": [[1.0, 0.1, 0.3], [0.5, 0.2, 0.4]],
            "own_turns": [[1.0, 0.1, 0.3], [0.5, 0.2, 0.4]],
            "whole_slot": [[0.4], [0.4]],
        }
        b = {"belt_delta": -0.1, "belt_turns": [[1.0, 0.3, 0.2], [0.9, 0.4, 0.45]]}
        c = {"belt_delta": None}
        out = summarize([a, b], [a, b, c])
        self.assertEqual(
            (
                out["nominal_pairs"],
                out["belt_unique_pairs"],
                out["material_belt_pairs"],
            ),
            (3, 2, 2),
        )
        ends = out["belt_turns"]
        self.assertEqual(
            (ends["raw_correct_but_pause_not"], ends["pause_correct_but_raw_not"]),
            (1, 1),
        )
        self.assertEqual(ends["methods"]["projected_angle_deg"]["correct"], 1)
        self.assertEqual(out["own_turns"]["missing"], 1)
        self.assertEqual(out["whole_slot"]["methods"]["raw_angle_deg"]["tied"], 1)


if __name__ == "__main__":
    unittest.main()
