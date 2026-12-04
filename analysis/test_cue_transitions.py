import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from benchmark_cue_transitions import (
    METHODS,
    cue_windows,
    events,
    summary,
    window_levels,
)
from benchmark_polar_correlation import CONDITIONS


class CueTransitionsTest(unittest.TestCase):
    def test_target_samples_identify_countdown_and_require_continuous_cue(self):
        stamps = np.r_[np.arange(100, 110, 0.1), np.arange(150, 160, 0.1)]
        trials = [(1, "deep", 1, 103, 109.92), (2, "normal", 1, 153, 159.92)]
        windows = cue_windows(stamps, trials)
        np.testing.assert_allclose(windows[1], [100, 109.9])
        np.testing.assert_allclose(windows[2], [150, 159.9])
        with self.assertRaisesRegex(ValueError, "continuous target"):
            cue_windows(stamps[(stamps < 104) | (stamps > 106)], trials)
        with self.assertRaisesRegex(ValueError, "tracking interval"):
            cue_windows(stamps, [trials[0], (2, "normal", 1, 153, 162)])

    def test_gaps_preserve_unknown_coverage_and_original_offsets(self):
        clock = np.arange(120) / 10 + 0.01
        values = np.column_stack((clock, clock + 10, -clock))
        values[39, 1] = np.nan
        before, after = [window_levels(clock, values, start) for start in (0, 4)]
        self.assertIsNone(before[1])
        np.testing.assert_allclose(
            [after[0] - before[0], after[2] - before[2]], [4, -4]
        )
        self.assertAlmostEqual(after[1], after[0] + 10)
        with self.assertRaisesRegex(ValueError, "10 Hz"):
            window_levels(np.delete(clock, 8), np.delete(values, 8, axis=0), 0)
        rows = [
            {"change": v, "gap_s": 0}
            for v in (
                [0.2, 0.4, -0.1],
                [-0.3, -0.6, 0.15],
                [0.05, None, -0.025],
                [0, 0, 0],
                [None, 0, 0],
            )
        ]
        result = summary(rows)
        self.assertEqual(
            (result["opportunities"], result["reference_available"]), (5, 4)
        )
        self.assertEqual(
            (result["material_belt_rises"], result["material_belt_falls"]), (2, 1)
        )
        direct, reversed_axis = result["methods"].values()
        self.assertEqual(
            (
                direct["material_correct_and_resolved"],
                direct["material_reference_pairs"],
            ),
            (2, 3),
        )
        self.assertEqual(direct["material_median_signed_gain"], 2)
        self.assertEqual(reversed_axis["material_correct_sign"], 0)
        self.assertEqual(reversed_axis["material_median_signed_gain"], -0.5)

    def test_initial_setup_excluded_and_marked_rest_gaps_remain_elapsed(self):
        clock = np.arange(72400) / 10 + 0.02
        trials, cues, markers, labels = [], [], [], []
        for n in range(1, 37):
            start = float(n * 200)
            cue = start + np.arange(100) / 10
            cues.extend(cue)
            trials.append((n, CONDITIONS[(n - 1) % 6], 1, start + 3, cue[-1] + 0.016))
            if n in (9, 18, 27):
                markers.extend([start + 30, start + 120])
                labels.extend(
                    (
                        f"rest_start|block={n // 9}|after_trial={n}",
                        f"rest_end|block={n // 9}",
                    )
                )
        timeline = SimpleNamespace(
            clock=clock, windows=trials, periods={"post_baseline": (7226, 7406)}
        )
        streams = {
            "Accelerometer": (None, None, 100),
            "markers": (markers, labels, None),
            "stim": (np.array(cues), None, None),
        }
        belt = 0.1 * clock
        outputs = dict(zip(METHODS, (2 * belt + 5, 0.5 * belt - 300), strict=True))
        with (
            patch(
                "benchmark_cue_transitions.prepare_baselines",
                return_value=(timeline, belt),
            ),
            patch(
                "benchmark_cue_transitions.repeat_setup_readouts",
                return_value=(outputs, {}),
            ) as frozen,
        ):
            rows, timing = events(streams, 1)
        frozen.assert_called_once()
        self.assertEqual(len(rows), 77)
        self.assertFalse(any(row["trial"] == 1 for row in rows))
        self.assertEqual(timing["first_target_to_tracking_start_s"], [3, 3])
        for row in rows:
            change = 0.1 * (4 + row["gap_s"])
            np.testing.assert_allclose(
                row["change"], [change, 2 * change, 0.5 * change], atol=1e-10
            )
        self.assertEqual(
            sum(r["phase"] == "cue_on" and r["repeat"] >= 5 for r in rows), 12
        )
        self.assertEqual(sum(r["phase"] == "block_rest_to_cue" for r in rows), 3)
        self.assertTrue(
            all(r["gap_s"] > 0 for r in rows if r["phase"] not in ("cue_on", "cue_off"))
        )


if __name__ == "__main__":
    unittest.main()
