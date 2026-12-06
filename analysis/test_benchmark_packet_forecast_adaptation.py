import unittest

import numpy as np
from benchmark_packet_forecast_adaptation import (
    forecast_rates,
    packet_readouts,
    render,
)
from benchmark_setup_packet_forecast import CORRECTION_LIMIT, NOMINAL_PERIOD, RATE
from polar_repeat_setup import MAX_AGE
from reconstruct_pilot_feedback import PACKET_SAMPLES


class PacketForecastAdaptationTest(unittest.TestCase):
    def test_motion_forecast_responds_to_a_ramp_and_keeps_mature_holds(self):
        time = np.arange(30 * PACKET_SAMPLES) / RATE
        receipts = time[PACKET_SAMPLES - 1 :: PACKET_SAMPLES]
        ramp = 0.2 * time - 0.8
        packets = ramp.reshape(-1, PACKET_SAMPLES)
        center, rates, _ = packet_readouts(packets, receipts)
        self.assertTrue(np.all(rates[-1, 2:] > 0.1))
        ticks = receipts[-2:] + 0.2
        traces = render(center, rates, receipts, receipts, ticks)
        self.assertTrue(np.all(traces[:, 2:] > traces[:, :1]))
        for value in (-1.9, 2.4):
            stopped = packets.copy()
            stopped[-3:] = value
            center, rates, _ = packet_readouts(stopped, receipts)
            np.testing.assert_array_equal(rates[-3:], 0)
            np.testing.assert_allclose(
                render(center, rates, receipts, receipts, ticks), value
            )

    def test_future_packets_and_their_delivery_cannot_change_earlier_output(self):
        rng = np.random.default_rng(42)
        packets = rng.normal(0.0, 0.1, size=(14, PACKET_SAMPLES))
        ends = np.arange(14) * NOMINAL_PERIOD
        receipts = ends + np.resize([0.03, 0.11, 0.05], len(ends))
        tick = np.arange(0.15, receipts[8], 0.05)
        whole = render(*packet_readouts(packets, ends)[:2], ends, receipts, tick)
        prefix = render(
            *packet_readouts(packets[:8], ends[:8])[:2], ends[:8], receipts[:8], tick
        )
        np.testing.assert_array_equal(whole, prefix)

    def test_gap_resets_forecast_and_stale_sample_blanks(self):
        ends = np.array([0.0, 0.36, 0.72, 1.8, 2.16])
        packets = np.tile(np.linspace(-0.2, 0.2, PACKET_SAMPLES), (len(ends), 1))
        center, rates, _ = packet_readouts(packets, ends)
        np.testing.assert_array_equal(rates[3], 0)
        ticks = np.array([1.62, 1.9, 2.33, ends[-1] + MAX_AGE + 0.1])
        traces = render(center, rates, ends, ends, ticks)
        self.assertTrue(np.isnan(traces[[0, -1]]).all())
        np.testing.assert_allclose(traces[1], center[3])
        self.assertLessEqual(np.max(abs(traces[2] - center[-1])), CORRECTION_LIMIT)

    def test_mature_check_can_favor_the_short_or_long_slope(self):
        ends = np.arange(16) * NOMINAL_PERIOD
        choices = np.tile([0.0, 0.6, 0.2, 0.0], (len(ends), 1))
        center = 0.6 * ends
        recent_target = center[:, None] - np.array([0.24, 0.12, 0.0]) * 0.6
        rates = forecast_rates(center, choices, recent_target, ends)
        self.assertTrue(np.all(rates[-1, 2:] > rates[-1, 1]))
        idle = np.zeros_like(center)
        rates = forecast_rates(idle, choices, np.zeros_like(recent_target), ends)
        self.assertTrue(np.all(rates[-1, 2:] < rates[-1, 1]))


if __name__ == "__main__":
    unittest.main()
