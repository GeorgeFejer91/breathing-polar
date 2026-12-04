import json
import unittest

import numpy as np
from benchmark_depth_axis import ROOT, fit_depth_axis, report, track
from test_repeat_setup import gravity_fixture


class DepthAxisTests(unittest.TestCase):
    def test_freeze_holds_and_future_substitution(self):
        packet, xyz, anchors, clock, cue, _ = gravity_fixture(noisy=True)
        # Two guided 20 s setups followed by distinct high, low and intermediate positions.
        pitch = np.zeros(len(packet))
        for start, amplitude in ((21, 0.06), (42, 0.015)):
            inside = (packet >= start) & (packet < start + 20)
            pitch[inside] = amplitude * np.sin(
                2 * np.pi * (packet[inside] - start) / 10
            )
        pitch[(packet >= 64) & (packet < 73)] = 0.11
        pitch[(packet >= 73) & (packet < 82)] = -0.11
        selection = packet >= 20
        xyz[selection] = np.column_stack(
            (np.sin(pitch), np.zeros_like(pitch), np.cos(pitch))
        )[selection]
        geometry, params = fit_depth_axis(packet, xyz, anchors, clock, cue, 21, 42)
        full = track(geometry, params, packet, xyz, clock)
        self.assertTrue(np.isnan(full[clock < 62]).all())
        self.assertTrue(np.isfinite(full[clock >= 62]).all())
        held = []
        for start in (69, 78, 87):
            last = full[(clock >= start) & (clock < start + 4)]
            self.assertEqual(len(last), 40)
            self.assertLess(np.ptp(last, axis=0).max(), 1e-7)
            held.append(last.mean(axis=0))
        self.assertTrue(np.all(held[0] > 1) and np.all(held[1] < 0))
        self.assertTrue(np.all(held[1] < held[2]) and np.all(held[2] < held[0]))
        changed = xyz.copy()
        changed[packet >= 72] = [0.2, 0.3, 0.9]
        g2, p2 = fit_depth_axis(packet, changed, anchors, clock, cue, 21, 42)
        self.assertEqual(params, p2)
        np.testing.assert_array_equal(
            track(g2, p2, packet, changed, clock)[clock < 72], full[clock < 72]
        )
        before = packet < 62
        _, truncated = fit_depth_axis(
            packet[before], xyz[before], anchors, clock[clock < 62], cue, 21, 42
        )
        self.assertEqual(truncated, params)
        keep = (packet < 66) | (packet >= 68)
        gap = track(geometry, params, packet[keep], xyz[keep], clock)
        self.assertTrue(np.isnan(gap[(clock >= 67) & (clock < 68)]).all())
        with self.assertRaisesRegex(ValueError, "continuous"):
            keep = (packet < 49) | (packet >= 51)
            fit_depth_axis(packet[keep], xyz[keep], anchors, clock, cue, 21, 42)

    def test_original_pilots_match_released_benchmark_and_depth_opportunities(self):
        data, replay = ROOT / "data/xdf-csv", ROOT / "docs/replay"
        if not list(data.glob("*/metadata.json")):
            self.skipTest("Original native pilots unavailable")
        result = report(data, replay)
        public = json.loads((replay / "pilot-control-scores.json").read_text())
        actual = result["reserved"]["balanced"]["methods"]["matched"]
        for metric, expected in public["scores"]["control_projection_matched"].items():
            self.assertAlmostEqual(actual[metric], expected, places=5)
        half = result["depth"]["scores"]["both"]["half rotation"]
        self.assertEqual((half["own_turns_correct"], half["material_breaths"]), (9, 21))
        self.assertAlmostEqual(
            result["reserved"]["balanced"]["methods"]["half rotation"]["r"],
            0.60388,
            places=4,
        )
        self.assertTrue(
            all(
                rest["after_9"] == {"before_freeze": True}
                for rest in result["rests"].values()
            )
        )
        self.assertTrue(
            all(
                fit["reserved_first_tick_after_freeze_s"] > 330
                for fit in result["setup"].values()
            )
        )


if __name__ == "__main__":
    unittest.main()
