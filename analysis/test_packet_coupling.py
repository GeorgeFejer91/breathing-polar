import json
import unittest
from dataclasses import replace

import numpy as np
from benchmark_emowear_back_reference import h10_posture_readouts
from benchmark_packet_coupling import (
    REPLAY_RECIPE,
    describe,
    levels,
    previous_contiguous,
    replay_levels,
    spectral_matrices,
    trailing_matrices,
)
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import packet_grid
from benchmark_vibration_motion import build as guarded_motion
from benchmark_vibration_motion import simulation as motion_simulation
from export_control_replay import COUPLING_COLUMN, POSTURE_COLUMNS
from polar_packet_readout import Packet
from polar_posture_correction import PostureCorrection
from polar_repeat_setup import MAX_AGE
from polar_vibration import VibrationCorrection
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT, read_recording
from threadpoolctl import threadpool_limits
from verify_rest_gain_live import incremental_parent


def streamed_vibration(timeline, raw, parent, gain_start):
    model = VibrationCorrection()
    stop = gain_start + 20
    design, setup = [], []
    latest = 0
    result = np.full_like(parent, np.nan)
    for i, now in enumerate(timeline.clock):
        while latest < len(timeline.packet) and timeline.packet[latest] <= now:
            model.observe(Packet(latest + 1, timeline.packet[latest], raw[latest]))
            latest += 1
        if gain_start <= now < stop:
            design.append(model.snapshot())
            setup.append(parent[i])
        elif now >= stop:
            if model.coefficient is None:
                model.fit(design, np.array(setup))
            fresh = model.received is not None and now - model.received <= MAX_AGE
            result[i] = parent[i] + (model.correction() if fresh else 0)
    return result


class PacketCouplingTests(unittest.TestCase):
    def test_published_trace_matches_h10_and_uses_only_arrived_packets(self):
        replay = ROOT / "docs/replay"
        asset = json.loads((replay / "pilot-winners-control.json").read_bytes())
        calibration = json.loads((replay / "pilot-rest-gain.json").read_bytes())[
            "pilots"
        ]
        column = 1 + asset["columns"].index(COUPLING_COLUMN)
        posture_columns = [1 + asset["columns"].index(name) for name in POSTURE_COLUMNS]
        slots = {
            (row["condition"], row["repeat"]): row["tracks"] for row in asset["trials"]
        }
        trials = load_trials(replay, include_setup=True)
        folders = sorted((ROOT / "data/xdf-csv").glob("*/metadata.json"))
        with threadpool_limits(1):
            for pilot, file in enumerate(folders, 1):
                streams = read_recording(file.parent)
                timeline, _ = prepare_baselines(streams)
                settings = calibration[str(pilot)]
                expected = replay_levels(streams, timeline, settings)
                subset = [trial for trial in trials if trial.pilot == pilot]
                indices = timeline.trial_indices(subset)
                for trial in subset:
                    rows = np.asarray(
                        slots[trial.condition, trial.repeat][pilot - 1], dtype=float
                    )
                    np.testing.assert_array_equal(rows[:, 0], trial.elapsed_ms)
                    np.testing.assert_array_equal(
                        rows[:, column], expected[indices[trial.number]].round(6)
                    )

                reserved = next(t for t in subset if t.repeat == 5)
                cutoff = timeline.clock[indices[reserved.number][100]]
                keep = timeline.clock <= cutoff
                packets = timeline.packet.searchsorted(cutoff, side="right")
                short = replace(
                    timeline,
                    packet=timeline.packet[:packets],
                    xyz=timeline.xyz[:packets],
                    clock=timeline.clock[keep],
                )
                stamp, xyz, rate = streams["Accelerometer"]
                native = packets * PACKET_SAMPLES
                changed = dict(
                    streams, Accelerometer=(stamp[:native], xyz[:native], rate)
                )
                for key in ("Respiration", "stim"):
                    time, samples, rate = streams[key]
                    changed[key] = time, np.full_like(samples, -1234), rate
                parent, tracker = incremental_parent(timeline)
                short_parent, short_tracker = incremental_parent(short)
                posture = h10_posture_readouts(streams, timeline, parent, tracker, settings)[:, [2, 1]]
                earlier_posture = h10_posture_readouts(changed, short, short_parent, short_tracker, settings)[:, [2, 1]]
                np.testing.assert_allclose(earlier_posture, posture[keep], atol=1e-10, rtol=0, equal_nan=True)
                for trial in subset:
                    rows = np.asarray(slots[trial.condition, trial.repeat][pilot - 1], dtype=float)
                    np.testing.assert_array_equal(rows[:, posture_columns], posture[indices[trial.number]].round(6))
                full = levels(
                    timeline,
                    streams,
                    parent,
                    settings,
                    tilt_training=True,
                    recipe=REPLAY_RECIPE,
                )
                start = timeline.windows[settings["gain_setup_trial"] - 1][-2]
                streamed = streamed_vibration(
                    timeline, xyz.reshape(-1, PACKET_SAMPLES, 3), parent, start
                )
                after = timeline.clock >= start + 20
                np.testing.assert_allclose(
                    settings["gain"] * streamed[after], full[after, 1],
                    atol=1e-10, rtol=0, equal_nan=True,
                )
                # The live posture state advances on the same received-only
                # acceleration grid and freezes on the completed gain breaths.
                grid, fresh, _ = packet_grid(timeline.packet, timeline.xyz, timeline.clock, max_age=MAX_AGE)
                first, last = np.searchsorted(timeline.clock, [start, start + 20])
                gaps = np.flatnonzero(~fresh[:first])
                begin = gaps[-1] + 1 if len(gaps) else 0
                live = PostureCorrection()
                live.fit(grid[begin:last], full[first:last, 1], tracker.tangent @ tracker.direction)
                delta = np.array([
                    live.step(grid[i] if fresh[i] else None, full[i, 1])
                    for i in range(last, len(grid))
                ])
                use = np.isfinite(expected[last:]) & np.isfinite(delta)
                self.assertGreater(use.sum(), 9000)
                predicted = expected[last:, None] - np.column_stack((0.5 * delta, delta))
                np.testing.assert_allclose(predicted[use], posture[last:][use], atol=1e-10, rtol=0)
                prior = levels(
                    short,
                    changed,
                    short_parent,
                    settings,
                    tilt_training=True,
                    recipe=REPLAY_RECIPE,
                )
                np.testing.assert_allclose(
                    prior, full[keep], atol=1e-10, rtol=0, equal_nan=True
                )
                guarded = guarded_motion(streams, timeline, parent, tracker, settings)
                guarded_prior = guarded_motion(
                    changed, short, short_parent, short_tracker, settings
                )
                np.testing.assert_allclose(
                    guarded_prior, guarded[keep], atol=1e-10, rtol=0, equal_nan=True
                )

    def test_motion_bounded_timing_returns_to_measured_hold_height(self):
        wave = motion_simulation()[
            "native + packet step, half weight at 0.03, all timing"
        ]
        for hold, target in (
            ("low", -1.4),
            ("small rise", -1.28),
            ("middle", 0.6),
            ("high", 2.2),
        ):
            self.assertAlmostEqual(wave[hold]["settled"], target)
            self.assertAlmostEqual(
                wave[hold]["entry"] + wave[hold]["signed_change_4s"], target
            )
            self.assertEqual(wave[hold]["last_second_p95_minus_p05"], 0)

    def test_equal_axis_power_can_hide_opposite_motion_coupling(self):
        time = np.arange(36) / 100
        tone = 0.02 * np.sin(2 * np.pi * 15 * time)
        quiet = np.zeros_like(tone)
        same = np.column_stack((tone, tone, quiet))
        opposite = np.column_stack((tone, -tone, quiet))
        trend = np.column_stack((0.3 + time, -0.5 * time**2, 1 + time**2))
        features = describe(
            spectral_matrices(np.array([same + trend, opposite + trend]), 100)
        )
        np.testing.assert_allclose(features[0, :3], features[1, :3])
        self.assertGreater(features[0, 3], 0.9)
        self.assertLess(features[1, 3], -0.9)

    def test_coupling_history_uses_no_future_packets_and_resets_at_gaps(self):
        stamps = np.array([0.0, 0.36, 0.72, 4.0, 4.36])
        matrices = np.arange(5)[:, None, None] * np.eye(3)
        values = trailing_matrices(stamps, matrices, 3)
        np.testing.assert_allclose(
            values[:3], trailing_matrices(stamps[:3], matrices[:3], 3)
        )
        np.testing.assert_allclose(values[3], matrices[3])
        np.testing.assert_allclose(values[4], (matrices[3] + matrices[4]) / 2)
        np.testing.assert_array_equal(previous_contiguous(stamps, 2), [0, 0, 0, 3, 3])

    def test_live_vibration_history_rejects_an_unsupported_packet_width(self):
        model = VibrationCorrection()
        rows = np.zeros((36, 3))
        model.observe(Packet(1, 0.0, rows))
        self.assertTrue(np.isfinite(model.snapshot()).all())
        model.observe(Packet(2, 0.36, rows[:-1]))
        self.assertTrue(np.isnan(model.snapshot()).all())
        model.observe(Packet(3, 0.72, rows))
        self.assertEqual(len(model.matrices), 1)


if __name__ == "__main__":
    unittest.main()
