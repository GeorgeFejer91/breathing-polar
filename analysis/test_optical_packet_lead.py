import unittest

import numpy as np
from benchmark_optical_packet_lead import (
    DONORS,
    SITES,
    donor_polarities,
    first_hold_setup,
    patch_levels,
)


class OpticalPacketLeadTest(unittest.TestCase):
    def test_patch_uses_completed_packets_and_retains_overrange_hold(self):
        t = np.arange(6000) / 100
        pitch = 0.02 * np.sin(t)
        pitch[t >= 39] = 0.08
        rows, cols = np.indices((4, 4))
        markers = np.empty((len(t), 4, 4, 3))
        markers[..., 0] = 60 * cols
        markers[..., 1] = -70 * rows
        markers[..., 2] = markers[..., 1] * np.tan(pitch[:, None, None])
        markers = markers.reshape(-1, 16, 3)
        time, levels, _ = patch_levels(markers, "lower_center")
        # A partial final packet contributes nothing even if its raw frames change.
        n = 4587
        truncated_time, truncated, _ = patch_levels(markers[:n], "lower_center")
        np.testing.assert_array_equal(time[: len(truncated_time)], truncated_time)
        for name, wave in levels.items():
            np.testing.assert_allclose(
                wave[: len(truncated_time)], truncated[name], atol=1e-12
            )
            self.assertGreater(wave[-1], 1)
            self.assertLess(np.ptp(wave[time > 45]), 1e-10)
        self.assertLessEqual(
            np.max(abs(levels["bounded"] - levels["no_lead"])), 0.2500001
        )

    def test_first_hold_polarity_and_bound_are_sensor_only(self):
        t = np.arange(700) / 10
        x = np.where(t < 12, 0.3, -0.2)
        x[t > 35] = -1.2
        base = {
            "time": t,
            "bouts": [(12, 20), (49, 58)],
            "levels": {"no_lead": x, "unbounded": x + 0.4},
            "span_deg": 2,
            "reference_span": 3,
            "reference": -x,
        }
        a = first_hold_setup(base)
        b = first_hold_setup({**base, "reference": 3 * x + 10})
        self.assertEqual(a["bouts"], [(49, 58)])
        np.testing.assert_allclose(a["levels"]["bounded"], b["levels"]["bounded"])
        self.assertAlmostEqual(a["levels"]["no_lead"][-1], 3)
        self.assertAlmostEqual(a["levels"]["bounded"][-1], 2.75)
        self.assertAlmostEqual(a["levels"]["no_lead"][180], 1)

    def test_polarity_uses_donor_setup_only(self):
        t = np.arange(500) / 10
        ref = np.sin(t)
        sample = {
            "time": t,
            "reference": ref,
            "levels": {"no_lead": np.where(t < 35, -ref, ref)},
        }
        records = [
            {"wearer": w, "patches": {site: sample for site in SITES}} for w in DONORS
        ]
        reserved = {
            "wearer": 11,
            "patches": {site: {**sample, "levels": {"no_lead": ref}} for site in SITES},
        }
        self.assertEqual(
            donor_polarities(records), donor_polarities([reserved, *records])
        )
        for sign in donor_polarities(records).values():
            self.assertEqual(sign["sign"], -1)
