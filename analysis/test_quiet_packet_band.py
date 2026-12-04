import json
import unittest
from pathlib import Path

import numpy as np
from benchmark_quiet_packet_band import band_limits, quantile_width, report
from scipy.optimize import linprog


class PacketBandTest(unittest.TestCase):
    def test_interpolated_tail_ranks_can_force_positive_width(self):
        static = np.array([-0.5] * 2 + [0.0] * 36 + [0.5] * 2)
        self.assertLess(quantile_width(static), 0.1)
        opt, trace, _ = band_limits(static, -0.5)
        self.assertAlmostEqual(opt["p95_minus_p05"], 0.045)
        self.assertAlmostEqual(quantile_width(trace), 0.045)
        self.assertAlmostEqual(opt["range"], 0.9)
        self.assertAlmostEqual(opt["max_from_entry"], 0.95)
        # A width-optimal trace need not preserve the first displayed height.
        self.assertNotEqual(trace[0], static[0])

    def test_witness_and_minima_against_independent_ordered_linear_program(self):
        rng = np.random.default_rng(42)
        n = 40
        ranks = np.arange(n)
        identity = np.eye(n)
        ranks_in_order = identity[:-1] - identity[1:]
        objective = np.array(
            [np.diff(np.interp([1.95, 37.05], ranks, row))[0] for row in identity]
        )
        for static in (
            np.ones(n),
            rng.uniform(-0.02, 0.02, n),
            *rng.normal(0, 0.07, (12, n)),
        ):
            rng.shuffle(static)
            radius = 0.05
            entry = static[0] + radius
            opt, trace, center = band_limits(static, entry, radius)
            lo, hi = static - radius, static + radius
            np.testing.assert_array_equal(trace, np.clip(center, lo, hi))
            self.assertTrue(((trace >= lo) & (trace <= hi)).all())
            bounds = np.column_stack((np.sort(lo), np.sort(hi)))
            lp = linprog(
                objective, A_ub=ranks_in_order, b_ub=np.zeros(n - 1), bounds=bounds
            )
            self.assertTrue(lp.success)
            self.assertAlmostEqual(opt["p95_minus_p05"], lp.fun, places=10)
            range_witness = np.clip((static.max() + static.min()) / 2, lo, hi)
            self.assertAlmostEqual(opt["range"], np.ptp(range_witness))
            entry_witness = np.clip(entry, lo, hi)
            self.assertEqual(entry_witness[0], entry)
            self.assertAlmostEqual(
                opt["max_from_entry"], max(abs(entry_witness - entry))
            )
        with self.assertRaisesRegex(ValueError, "admissible"):
            band_limits(static, static[0] + 1)

    def test_native_archive_feasibility_and_actual_counts(self):
        root = Path(__file__).resolve().parents[1]
        data = root / "data/xdf-csv"
        if not any(data.glob("*/metadata.json")):
            self.skipTest("Original Polar pilot recordings unavailable")
        replay = root / "docs/replay/pilot-quiet-windows.json"
        study = report(data, replay)
        asset = report(data, replay, for_replay=True)
        self.assertEqual(
            asset,
            json.loads(replay.with_name("pilot-quiet-packet-band.json").read_bytes()),
        )
        radius = asset["radius"]
        published = json.loads(replay.read_bytes())
        j = published["columns"].index("control_hold_stable")
        for w, source, full in zip(
            asset["windows"], published["windows"], study["windows"], strict=True
        ):
            self.assertEqual(
                [w[k] for k in ("pilot", "after", "start_s")],
                [source[k] for k in ("pilot", "after", "start_s")],
            )
            static = np.array(w["static"])
            self.assertEqual(static.shape, (40,))
            np.testing.assert_array_equal(static, static.round(6))
            limited = np.asarray(source["polar"][j])
            # The plotted hold-stable readout has 4 decimals; packet centers have 6.
            self.assertTrue((abs(limited - static) <= radius + 5.1e-5).all())
            expected = full["scores"]["band_minimum"]
            self.assertEqual(w["min_spread"], expected["p95_minus_p05"])
            self.assertEqual(w["min_range"], expected["range"])
            self.assertEqual(w["min_from_entry"], expected["max_from_entry"])
            self.assertEqual(w["witness_center"], full["quantile_witness_center"])
            plotted = np.clip(w["witness_center"], static - radius, static + radius)
            self.assertAlmostEqual(
                quantile_width(plotted), w["min_spread"], delta=1.01e-6
            )
        for pilot, feasible, bounded, direct in (("1", 0, 0, 0), ("2", 7, 2, 6)):
            methods = study["pilots"][pilot]["methods"]
            for name, count in (
                ("band_minimum", feasible),
                ("hold_stable", bounded),
                ("smoothed_direct", direct),
                ("normal_parent", 0),
            ):
                self.assertEqual(methods[name]["p95_minus_p05"]["within_010"], count)
        actual = study["both"]["methods"]
        self.assertEqual(actual["band_minimum"]["range"]["within_010"], 7)
        self.assertEqual(actual["band_minimum"]["max_from_entry"]["within_010"], 6)
        self.assertEqual(actual["hold_stable"]["max_from_entry"]["within_010"], 2)
        for window in study["windows"]:
            minimum, observed = (
                window["scores"][name] for name in ("band_minimum", "hold_stable")
            )
            for metric, value in minimum.items():
                self.assertLessEqual(value, observed[metric] + 1e-12)
            if window["scores"]["smoothed_direct"]["p95_minus_p05"] <= 0.1:
                self.assertTrue(window["direct_within_band_on_all_ticks"])
