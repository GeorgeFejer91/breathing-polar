import json
from pathlib import Path
import subprocess
import unittest

import numpy as np

from benchmark_feedback_agreement import feedback_candidates
from benchmark_replay_shortlist import SETUPS, comparison_signals
from export_waveform_reference import WAVES, causal_indices, phan_detector
from reconstruct_pilot_feedback import PACKET_SAMPLES
from validate_pilot_breathing import load_recording


class WaveformReferenceTest(unittest.TestCase):
    def test_displayed_polar_waveforms_use_only_calibration_and_available_acceleration(self):
        channels = subprocess.run(
            ["node", "--input-type=module", "-e",
             "import {readFileSync} from 'node:fs';"
             "import {CHANNELS,readWinnerCatalog} from './docs/replay/comparison.js';"
             "const catalog=readWinnerCatalog(JSON.parse(readFileSync('./docs/replay/pilot-winners.json','utf8')));"
             "console.log(JSON.stringify([CHANNELS.map(channel=>channel.id),catalog]));"],
            cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True, text=True,
            encoding="utf-8",
        )
        built_in, catalog = json.loads(channels.stdout)
        candidates = {tuple(entry["method"]) for entry in catalog}
        self.assertTrue(candidates)
        self.assertTrue({WAVES[key] for key in built_in if key != "vernier_calibrated"} <= candidates)
        for entry in catalog:
            if entry["legacy"]:
                self.assertEqual(tuple(entry["method"]), WAVES[entry["id"]])

        acc_time = np.arange(250 * PACKET_SAMPLES) / 100
        belt_time = np.arange(900) / 10
        axes = np.column_stack((
            20 * np.sin(.62 * acc_time),
            12 * np.cos(.64 * acc_time),
            1000 + 8 * np.sin(.69 * acc_time),
        ))
        force = (5 + np.sin(.62 * belt_time))[:, None]
        target = (5 + np.sin(.6 * belt_time))[:, None]
        markers = (
            "session_start", "range_cal_start", "range_cal_end", "calibration_accepted|center=5|amplitude=1",
            "trial_start|n=1|cond=normal|feedback=1", "tracking_start", "tracking_end", "trial_end",
        )
        streams = {
            "Accelerometer": (acc_time, axes, 100),
            "Respiration": (belt_time, force, 10),
            "stim": (belt_time, target, 10),
            "markers": (np.array([0, 2, 35, 36, 39, 40, 85, 86]), markers, 0),
        }
        calibration = {"start_s": 3, "end_s": 18, "center_n": 5, "display_min_n": 3, "display_max_n": 7}
        metadata = {"recording_id": "test", "calibration": calibration}
        full = load_recording(None, metadata, streams=streams)
        first, expected = feedback_candidates(full, calibration)
        paired = {key for key in candidates if key[0] not in SETUPS}
        self.assertLessEqual(paired, expected.keys())

        # Replay an input prefix, with a different target and post-calibration belt stream.
        cutoff = 78
        packet_ends = acc_time[PACKET_SAMPLES - 1::PACKET_SAMPLES]
        keep = np.searchsorted(packet_ends, cutoff, side="right") * PACKET_SAMPLES
        # Leave the immediately adjacent force sample used to interpolate the calibration boundary.
        changed_force = force + 10 * (belt_time >= calibration["end_s"] + .2)[:, None]
        partial = dict(
            streams,
            Accelerometer=(acc_time[:keep], axes[:keep], 100),
            Respiration=(belt_time, changed_force, 10),
            stim=(belt_time, np.zeros_like(target), 10),
        )
        shortened = load_recording(None, metadata, streams=partial)
        shortened_first, observed = feedback_candidates(shortened, calibration)

        self.assertEqual(first, shortened_first)
        self.assertEqual(expected.keys(), observed.keys())
        tracking = (full.trial[first:] > 0) & (full.time[first:] < cutoff)
        full_available = full.available[first:]
        np.testing.assert_array_equal(full_available[tracking], shortened.available[shortened_first:][tracking])
        compared = tracking & full_available
        self.assertGreater(compared.sum(), 100)
        for key in sorted(expected):
            with self.subTest(candidate=key):
                np.testing.assert_allclose(observed[key][compared], expected[key][compared], atol=1e-10)
        for candidate in paired:
            self.assertGreater(np.ptp(expected[candidate][compared]), .01)

        # Polar-only setup can use the cue through its prescribed first-trial window.
        original_replay, full_waves = comparison_signals(streams, metadata, paired, None)
        partial["stim"] = (belt_time, np.where(belt_time[:, None] < 70, target, 0.), 10)
        _, prefix_waves = comparison_signals(partial, metadata, paired, None)
        self.assertLessEqual(candidates, full_waves.keys())
        prefix = original_replay.time < cutoff
        for key in sorted(candidates):
            with self.subTest(shortlist_candidate=key):
                samples = full_waves[key][prefix]
                self.assertGreater(np.isfinite(samples).sum(), 50)
                np.testing.assert_allclose(prefix_waves[key][prefix], samples, atol=1e-10)

    def test_alignment_uses_previous_source_and_explicit_freshness(self):
        index, age = causal_indices(np.array([1., 2., 4.]), np.array([.5, 1., 1.5, 3.1, 4.]))
        np.testing.assert_array_equal(index, [-1, 0, 0, -1, 2])
        np.testing.assert_allclose(age, [np.nan, 0., .5, 1.1, 0.])

    def test_phan_uses_absolute_axis_differences_and_previous_detection(self):
        xyz = np.zeros((242, 3))
        xyz[80, :2] = [.8, -.7]
        score, threshold, events, rate, ready, differences = phan_detector(xyz, 100)
        self.assertAlmostEqual(score[80], (0.8 + 0.7) * (1 / 20 - 1 / 81))
        self.assertFalse(events[79])
        self.assertTrue(events[80])
        self.assertAlmostEqual(threshold[81] - threshold[80], 0.000003)
        self.assertEqual(rate[80], 1)
        self.assertFalse(ready.any())
        changed = xyz.copy()
        changed[120:, 0] = 4
        for a, b in zip(phan_detector(changed, 100), (score, threshold, events, rate, ready, differences), strict=True):
            np.testing.assert_array_equal(a[:120], b[:120])
