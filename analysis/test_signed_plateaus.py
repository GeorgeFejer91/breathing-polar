import unittest
from io import BytesIO, StringIO
from zipfile import ZipFile

import numpy as np
from benchmark_signed_plateaus import analyze_archive, score_record, summarize


class SignedPlateausTest(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(500) / 10
        self.signal = 0.5 + 0.5 * np.sin(self.time)
        self.signal[self.time >= 20] = 1.8
        self.signal[self.time >= 30] = -0.5
        self.tags = np.full(500, 999)
        self.tags[210:251] = 2
        self.tags[310:351] = 0

    def score(self, acceleration=None, gauge=None):
        return score_record(
            (self.time, self.signal if acceleration is None else acceleration),
            (self.time, self.signal if gauge is None else gauge),
            (np.zeros(len(self.tags)), self.tags, self.time),
        )

    def test_exact_four_seconds_after_inhale_and_exhale(self):
        bouts = self.score()
        self.assertEqual([b["state"] for b in bouts], ["after_inhale", "after_exhale"])
        self.assertEqual([b["status"] for b in bouts], ["scored", "scored"])
        comparison = summarize(bouts, 0.05)
        self.assertEqual(comparison["contrast"]["direct"]["difference_gain"], 1)
        self.assertEqual(
            comparison["contrast"]["direct"]["direction_matches_strain"], 1
        )
        self.assertGreater(bouts[0]["direct"]["level"], 1)
        self.assertLess(bouts[1]["direct"]["level"], 0)
        self.assertAlmostEqual(bouts[1]["smooth_0.12s"]["drift"], 0, places=3)

    def test_independent_reference_selection_and_no_fitted_polarity(self):
        gauge = self.signal.copy()
        gauge[210:251] += np.linspace(0, 0.5, 41)
        bouts = self.score(acceleration=-self.signal, gauge=gauge)
        self.assertGreater(bouts[0]["strain"]["drift"], 0.25)
        self.assertEqual(bouts[0]["direct"]["drift"], 0)
        comparison = summarize(bouts, None)
        self.assertLess(comparison["contrast"]["direct"]["difference_gain"], 0)
        self.assertEqual(
            comparison["contrast"]["direct"]["direction_matches_strain"], 0
        )
        strict = summarize(bouts, 0.10)
        self.assertEqual(strict["by_state"]["after_inhale"]["n"], 0)
        self.assertIsNone(strict["contrast"])

    def test_keep_setup_short_and_interrupted_bouts(self):
        self.tags[150:205] = 2
        self.tags[229] = 999
        self.tags[350] = 1
        bouts = self.score()
        self.assertEqual(
            [b["status"] for b in bouts],
            ["began_during_setup", "short", "short", "short"],
        )

    def test_fixed_channel_anchors_and_missing_input(self):
        original = self.score()
        transformed = self.score(
            acceleration=4 + 8 * self.signal, gauge=self.signal / 2
        )
        self.assertAlmostEqual(
            original[0]["direct"]["level"], transformed[0]["direct"]["level"]
        )
        acc = self.signal.copy()
        acc[225:230] = np.nan
        missing = self.score(acceleration=acc)
        self.assertEqual([b["status"] for b in missing], ["missing_signal", "scored"])

    def test_archive_uses_labelled_gauge_and_original_scalar_values(self):
        readings, annotations = StringIO(), StringIO()
        np.savetxt(
            readings,
            np.column_stack((self.time, self.signal)),
            delimiter=",",
            header="seconds,data",
            comments="",
        )
        np.savetxt(
            annotations,
            np.column_stack((np.zeros(len(self.tags)), self.tags, self.time)),
            delimiter=",",
        )
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            for sensor in ("inode_acc", "wit_motion_acc"):
                prefix = f"data/tens/synchronous_with_{sensor}/"
                archive.writestr(
                    prefix + "labelled/tens_test.txt", annotations.getvalue()
                )
                archive.writestr(prefix + "raw/tens_test.csv", readings.getvalue())
                archive.writestr(f"data/{sensor}/raw/acc_test.csv", readings.getvalue())
        report = analyze_archive(data, details=True)
        for result in report.values():
            record = result["test"]
            self.assertEqual(record["counts"]["after_inhale"]["scored"], 1)
            self.assertEqual(record["counts"]["after_exhale"]["scored"], 1)
            self.assertEqual(
                record["stability"]["0.05"]["contrast"]["direct"]["difference_gain"], 1
            )
            self.assertEqual(len(record["bouts"]), 2)


if __name__ == "__main__":
    unittest.main()
