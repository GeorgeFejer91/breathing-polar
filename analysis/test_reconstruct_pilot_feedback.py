import importlib.util
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from reconstruct_pilot_feedback import (
    belt_calibration,
    fit_polar_calibration,
    polar_packet_snapshots,
    previous_indices,
    render_feedback,
)


class FeedbackReplayTest(unittest.TestCase):
    def test_packet_time_and_filters(self):
        # Sample times overlap, while completion times preserve packet order.
        times = np.r_[np.arange(36) / 100, 0.31 + np.arange(36) / 100]
        axes = np.repeat(np.arange(72, dtype=float)[:, None], 3, axis=1)
        ends, ema, detrended = polar_packet_snapshots(times, axes, 100)
        np.testing.assert_allclose(ends, [0.35, 0.66])
        np.testing.assert_array_equal(previous_indices(ends, [0.34, 0.35, 0.65, 0.66]), [-1, 0, 0, 1])
        expected = 0.0
        for i in range(1, 72):
            expected += (i - expected) / 19
            if i in (35, 71):
                j = i // 36
                np.testing.assert_allclose(ema[j], expected)
                np.testing.assert_allclose(detrended[j], (i - 19 / 2) - i / 2)

    def test_belt_window_matches_marker_and_stays_inside_phase(self):
        times = np.arange(501) / 10
        force = np.linspace(0, 50, len(times))
        result = belt_calibration(times, force, 0., 49., 19.4, 5.36)
        self.assertAlmostEqual(result["start_s"], 12.)
        self.assertAlmostEqual(result["center_n"], 19.4)
        self.assertAlmostEqual(result["display_max_n"] - result["display_min_n"], 18.76)

    def test_outputs_match_live_patch_for_known_calibration_pairs(self):
        patch = Path(__file__).resolve().parents[1] / "experiment" / "mpi-feedback-comparison.patch"
        relative = "src/mpi_respyra/feedback_comparison.py"
        with TemporaryDirectory() as tmp:
            subprocess.run(["git", "apply", f"--include={relative}", str(patch)], cwd=tmp, check=True)
            spec = importlib.util.spec_from_file_location("live_comparison", Path(tmp) / relative)
            live_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(live_module)

        force = np.linspace(2, 12, 100)
        ema = np.column_stack((force, force ** 2 / 50, -force / 4))
        detrended = -ema * 0.3
        live = live_module.FeedbackComparison.__new__(live_module.FeedbackComparison)
        live._range_pairs = list(zip(force, ema, detrended, strict=True))
        live._polar_cal = None
        live.accept_range(SimpleNamespace(percentile_lo=5, percentile_hi=95))
        calibration = fit_polar_calibration(force, ema, detrended)
        targets = [9, 65, -1]
        for gain in (0.5, 1.0, 1.5):
            sample_ema, sample_dt = ema[targets], detrended[targets]
            result = render_feedback(force[targets], sample_ema, sample_dt, calibration, 7., 0., 14., gain)
            for i, row in enumerate(result):
                live._polar = SimpleNamespace(snapshot=lambda: (sample_ema[i], sample_dt[i]))
                displayed = 7 + gain * (force[targets[i]] - 7)
                np.testing.assert_allclose(row, live.frame_values([0, displayed], 0, 14, gain), atol=1e-7)


if __name__ == "__main__":
    unittest.main()
