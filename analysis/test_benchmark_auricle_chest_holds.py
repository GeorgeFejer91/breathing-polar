import tempfile
import unittest
from pathlib import Path

import numpy as np
from audit_auricle_reference import read_channels
from benchmark_auricle_chest_holds import (
    activity_runs,
    calibrate,
    compare_record,
    score_hold,
    trailing_mean,
)


class AuricleChestHoldsTest(unittest.TestCase):
    def test_completed_blocks_use_their_own_samples_and_expose_missing_data(self):
        with tempfile.TemporaryDirectory() as folder:
            header = Path(folder) / "fixture.hea"
            header.write_text(
                "fixture 2 1000 201\n"
                "fixture.dat 32 2(0)/mV 32 0 0 0 0 Accel\n"
                "fixture.dat 32 1(0)/code 32 0 0 0 0 Activity\n",
                encoding="ascii",
            )
            samples = np.zeros((201, 2), dtype="<i4")
            samples[:50, 0] = 4
            samples[100, 0] = np.iinfo(np.int32).min
            samples[99, 1] = 1
            samples[200] = 999
            samples.tofile(header.with_suffix(".dat"))
            time, values = read_channels(
                header, ("Accel", "Activity"), average_channels=("Accel",)
            )
            np.testing.assert_array_equal(time, [0.099, 0.199])
            np.testing.assert_array_equal(values["Accel"], [1.0, np.nan])
            np.testing.assert_array_equal(values["Activity"], [1.0, 0.0])

    def test_future_acceleration_does_not_change_frozen_setup_or_earlier_trace(self):
        time = np.arange(1200) / 10
        activity = np.zeros(len(time))
        activity[500:600] = 1
        activity[1000:1100] = 1
        accel = np.zeros((len(time), 3))
        accel[:, 0] = np.sin(time * np.pi / 2)
        accel[500:600, 0] = 2
        accel[1000:1100, 0] = 3
        runs = activity_runs(activity)
        _, available, full = calibrate(trailing_mean(accel), runs)
        _, prefix_available, prefix = calibrate(
            trailing_mean(accel[:800]), activity_runs(activity[:800])
        )
        self.assertEqual(available, 530)
        self.assertEqual(available, prefix_available)
        for name in full:
            np.testing.assert_array_equal(full[name][:800], prefix[name])
            self.assertGreater(full[name][1060], full[name][560])
            self.assertEqual(full[name][1060], full[name][1080])
        belt = accel[:, 0].copy()
        scored = compare_record(time, accel, belt, activity)
        self.assertEqual(scored["eligible_holds"], 1)
        self.assertEqual(scored["eligible_rest_segments"], 1)
        self.assertTrue(
            scored["outputs"]["hold_axis"]["holds"][0]["chest_steady_to_0_10_span"]
        )

    def test_matching_entry_and_end_levels_can_hide_mid_hold_motion(self):
        belt = np.zeros(200)
        chest = np.zeros(200)
        belt[50:] = 0.60
        chest[50:] = 0.55
        chest[85:95] = 0.85
        result = score_hold(belt, chest, 50)
        self.assertTrue(result["entry_same_direction"])
        self.assertEqual(result["chest_drift"], 0.0)
        self.assertFalse(result["chest_steady_to_0_10_span"])


if __name__ == "__main__":
    unittest.main()
