import unittest

import numpy as np

from audit_aeration_holds import flow_blocks, score_recording


class AerationHoldTest(unittest.TestCase):
    def test_batch_of_identical_airflow_timestamps_is_not_coverage(self):
        time = np.r_[np.full(75, 2.25), np.arange(250, 300) / 100]
        _, speed = flow_blocks(time, np.full_like(time, 0.1))
        self.assertTrue(np.isnan(speed[0]))
        self.assertAlmostEqual(speed[1], 0.1)

    def test_quiet_airflow_is_scored_even_when_aeration_moves(self):
        time = np.arange(6000) / 100
        flow = 0.6 * np.sign(np.sin(time))
        flow[(time >= 25) & (time < 35)] = 0.1
        aeration_time = np.arange(3000) / 50
        aeration = np.sin(aeration_time)
        central_hold = (aeration_time >= 25) & (aeration_time < 35)
        aeration[central_hold] = 4 - 0.15 * (aeration_time[central_hold] - 25)

        holds = score_recording(time, flow, aeration_time, aeration, flow_limit=0.25)
        self.assertEqual(len(holds), 1)
        self.assertEqual(holds[0]["quiet_start_s"], 25)
        self.assertLess(holds[0]["signed_drift_spans"], -0.2)
        self.assertGreater(holds[0]["minimum_range_over_offsets_spans"], 0.1)

    def test_truncated_airflow_and_padded_zeros_do_not_create_a_hold(self):
        time = np.arange(6000) / 100
        flow = np.full_like(time, 0.6)
        flow[(time >= 25) & (time < 35)] = 0.1
        flow[(time >= 29) & (time < 31)] = np.nan
        time[time >= 40] = 0
        flow[time == 0] = 0
        aeration_time = np.arange(3000) / 50
        aeration = np.sin(aeration_time)

        self.assertEqual(
            score_recording(time, flow, aeration_time, aeration, flow_limit=0.25), []
        )

    def test_aeration_dropout_prevents_a_flatness_claim(self):
        time = np.arange(6000) / 100
        flow = np.full_like(time, 0.6)
        flow[(time >= 25) & (time < 35)] = 0.1
        aeration_time = np.arange(3000) / 50
        aeration = np.sin(aeration_time)
        aeration[(aeration_time >= 27) & (aeration_time < 33)] = np.nan

        self.assertEqual(
            score_recording(time, flow, aeration_time, aeration, flow_limit=0.25), []
        )


if __name__ == "__main__":
    unittest.main()
