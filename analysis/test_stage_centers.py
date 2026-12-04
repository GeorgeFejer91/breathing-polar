import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from benchmark_pilot_baselines import prepare_baselines, score_reserved
from benchmark_polar_correlation import load_trials
from export_replay_winners import trial_rows
from polar_stage_centers import (
    NORMAL_LEVELS,
    PAUSE_LEVELS,
    STAGE_LEVELS,
    NormalCenterTracker,
    PauseSetupTracker,
    StageCenterTracker,
    limit_timing_to_packet,
    packet_static_level,
    pause_setup_readout,
    pre_baseline_period,
    stage_center_readouts,
)
from reconstruct_pilot_feedback import ROOT, read_recording


def fixture():
    clock = np.arange(-2200, 620) / 10
    packet = np.arange(-1101, 311) / 5
    phase = packet * (2 * np.pi / 10)
    pitch = 0.035 * np.sin(phase)
    roll = np.zeros_like(pitch)
    rest = (-183.0, -3.0)
    relaxed = (packet >= rest[0]) & (packet < rest[1])
    roll[relaxed] = 0.008
    pitch[relaxed] += 0.010
    for start, stop, angle in ((20, 32, 0.12), (32, 44, -0.12), (44, 58, 0)):
        pitch[(packet >= start) & (packet < stop)] = angle
    xyz = np.column_stack(
        (np.sin(pitch) * np.cos(roll), np.sin(roll), np.cos(pitch) * np.cos(roll))
    )
    anchors = xyz[
        np.searchsorted(packet, np.arange(-2190, -1890) / 10, side="right") - 1
    ]
    return packet, xyz, anchors, clock, rest, 0.0


class StageCentersTests(unittest.TestCase):
    def test_packet_bound_keeps_static_pose_and_small_voluntary_steps(self):
        tracker = NormalCenterTracker.fit(*fixture())
        tracker.normal_shift = -0.07
        angles = np.array((-0.15, 0, 0.007, 0.15))
        xyz = np.column_stack((np.sin(angles), np.zeros_like(angles), np.cos(angles)))
        static = packet_static_level(tracker, xyz)
        marked = tracker.check_marked_levels(xyz[[0, 1, 3]])[NORMAL_LEVELS[1]]["levels"]
        np.testing.assert_allclose(static[[0, 1, 3]], list(marked.values()), atol=1e-12)
        self.assertLess(static[0], 0)
        self.assertGreater(static[-1], 1)
        self.assertTrue(0.04 < static[2] - static[1] < 0.06)
        limited_at_least_once = False
        for i in (0, 3, 1, 2, 1, 0):
            parent = np.array([tracker.step(xyz[i])[1] for _ in range(60)])
            stable = limit_timing_to_packet(parent, packet_static_level(tracker, xyz[i]))
            self.assertLessEqual(np.max(abs(stable - stable[0])), 0.1 + 1e-12)
            self.assertAlmostEqual(stable[-1], static[i], places=9)
            limited_at_least_once |= not np.allclose(stable, parent)
        self.assertTrue(limited_at_least_once)
        self.assertTrue(np.isnan(limit_timing_to_packet(tracker.step(None)[1], packet_static_level(tracker, None))))
        recovered = tracker.step(xyz[2])[1]
        self.assertAlmostEqual(limit_timing_to_packet(recovered, static[2]), static[2])

    def test_bound_broadcasts_and_propagates_missing_levels(self):
        actual = limit_timing_to_packet([[0, 0.48, 1], [1, np.nan, np.inf]], [0.2, 0.5, 0.8])
        np.testing.assert_allclose(actual, [[0.15, 0.48, 0.85], [0.25, np.nan, np.nan]])
        self.assertTrue(np.isnan(limit_timing_to_packet(0.4, np.nan)))
        tracker = NormalCenterTracker.fit(*fixture())
        tracker.normal_shift = 0
        rows = np.array([[[0.0, 0, 1], [np.inf, 0, 1]]])
        static = packet_static_level(tracker, rows)
        self.assertEqual(static.shape, (1, 2))
        self.assertTrue(np.isfinite(static[0, 0]) and np.isnan(static[0, 1]))

    def test_live_steps_preserve_small_commands_and_reset_on_missing_input(self):
        self.check_levels(StageCenterTracker.fit(*fixture()), STAGE_LEVELS)

    def test_pause_fitted_steps_preserve_small_commands_and_reset_on_missing_input(self):
        tracker = PauseSetupTracker.fit(*fixture())
        self.check_levels(tracker, PAUSE_LEVELS)
        self.assertAlmostEqual(tracker.pause_gain, 0.8264535161780046)

    def test_pause_setup_requires_both_frozen_gains_to_be_positive(self):
        for gains, reason in (((None, None), "rest-adjusted"), ((1.0, -0.5), "pause-trained")):
            with self.subTest(gains=gains), patch(
                "polar_stage_centers.two_cycle_scale", side_effect=[(v, 0.0) for v in gains]
            ), self.assertRaisesRegex(ValueError, "positive " + reason):
                PauseSetupTracker.fit(*fixture())

    def check_levels(self, tracker, labels):
        before = tracker.parameters()
        steady = []
        # 0.007 rad is one tenth of the synthetic 0.07 rad peak-to-peak setup
        # breath, whose paced instruction traverses half a display setup span.
        for angle in (0, 0.007, 0, -0.007, 0, 0.12, -0.12):
            xyz = [np.sin(angle), 0.0, np.cos(angle)]
            samples = np.asarray([tracker.step(xyz) for _ in range(80)])
            np.testing.assert_allclose(
                samples[-40:], np.broadcast_to(samples[-1], (40, 2)), atol=1e-7, rtol=0
            )
            steady.append(samples[-1])
        steady = np.asarray(steady)
        np.testing.assert_allclose(
            steady[[0, 2, 4]], np.broadcast_to(steady[0], (3, 2)), atol=1e-10
        )
        self.assertTrue(
            ((steady[1] - steady[0] > 0.04) & (steady[1] - steady[0] < 0.06)).all()
        )
        self.assertTrue(
            ((steady[0] - steady[3] > 0.04) & (steady[0] - steady[3] < 0.06)).all()
        )
        self.assertTrue((steady[5] > 1).all() and (steady[6] < 0).all())
        self.assertTrue(np.isnan(tracker.step(None)).all())
        np.testing.assert_allclose(tracker.step([0, 0, 1]), steady[0], atol=1e-10)
        self.assertEqual(tracker.parameters(), before)
        ordered = tracker.check_marked_levels(
            [[np.sin(angle), 0.0, np.cos(angle)] for angle in (-0.007, 0, 0.007)]
        )
        for i, name in enumerate(labels):
            self.assertEqual(ordered[name]["ordering"], "increasing")
            np.testing.assert_allclose(
                list(ordered[name]["levels"].values()), steady[[3, 0, 1], i], atol=1e-10
            )

    def test_pause_archive_and_bounded_steps_match_through_a_gap_and_future_truncation(self):
        packet, xyz, anchors, clock, rest, start = fixture()
        keep = (packet < 40) | (packet >= 42)
        packet, xyz = packet[keep], xyz[keep]
        inputs = packet, xyz, anchors, clock, rest, start
        wave = pause_setup_readout(*inputs)
        tracker = PauseSetupTracker.fit(*inputs)
        mask = clock >= start + 20
        latest = np.searchsorted(packet, clock[mask], side="right") - 1
        levels = np.asarray([
            tracker.step(xyz[j] if t - packet[j] <= 0.75 else None)
            for t, j in zip(clock[mask], latest, strict=True)
        ])
        self.assertTrue(np.isnan(wave[~mask]).all())
        self.assertTrue(np.isnan(wave[(clock >= 40.8) & (clock < 42)]).all())
        self.assertTrue(np.isfinite(wave[clock >= 42]).all())
        np.testing.assert_allclose(levels[:, 1], wave[mask], rtol=0, atol=1e-12)
        np.testing.assert_allclose(levels[:, 0], stage_center_readouts(*inputs)[1][mask], rtol=0, atol=1e-12)
        cutoff = 45
        early = pause_setup_readout(packet[packet < cutoff], xyz[packet < cutoff], anchors,
                                    clock[clock < cutoff], rest, start)
        np.testing.assert_allclose(early, wave[clock < cutoff], rtol=0, atol=1e-12)

    def test_marker_pair_clock_correction_and_ambiguous_marker_rejection(self):
        with TemporaryDirectory() as work:
            path = Path(work)
            stream = {
                "csv": "marker.csv",
                "header": {"stream_id": 6, "type": ["markers"]},
            }
            (path / "metadata.json").write_text(json.dumps({"streams": [stream]}))
            (path / "clock-offsets.csv").write_text(
                "stream_id,clock_time_s,offset_s\n6,1,1.1\n6,3,1.3\n"
            )
            rows = "lsl_timestamp_s,channel_1\n10,pre_baseline_start\n12,irrelevant\n190,pre_baseline_end\n"
            (path / "marker.csv").write_text(rows)
            np.testing.assert_allclose(pre_baseline_period(path), [12, 210], atol=1e-10)
            (path / "marker.csv").write_text(rows + "191,pre_baseline_end\n")
            with self.assertRaisesRegex(ValueError, "ordered"):
                pre_baseline_period(path)

    def test_setup_gaps_and_incomplete_relaxation_fail_closed(self):
        packet, xyz, anchors, clock, rest, cue = fixture()
        for start in (-70, 5):
            keep = (packet < start) | (packet >= start + 2)
            with self.assertRaisesRegex(ValueError, "continuous"):
                stage_center_readouts(
                    packet[keep], xyz[keep], anchors, clock, rest, cue
                )
        with self.assertRaisesRegex(ValueError, "180 continuous seconds"):
            stage_center_readouts(packet, xyz, anchors, clock, (-100, -3), cue)
        with self.assertRaisesRegex(ValueError, "thirty seconds"):
            stage_center_readouts(packet, xyz, anchors[1:], clock, rest, cue)

    def test_prefix_stale_packets_and_three_sustained_levels(self):
        packet, xyz, anchors, clock, rest, cue = fixture()
        full = np.column_stack(
            stage_center_readouts(packet, xyz, anchors, clock, rest, cue)
        )
        self.assertTrue(np.isnan(full[clock < 20]).all())
        held = [full[(clock >= at) & (clock < at + 4)] for at in (26, 38, 50)]
        for interval in held:
            self.assertLess(float(np.max(np.ptp(interval, axis=0))), 1e-8)
        self.assertTrue((held[0] > 1).all() and (held[1] < 0).all())
        self.assertTrue((held[1] < held[2]).all() and (held[2] < held[0]).all())
        changed = xyz.copy()
        changed[packet >= 38] = (0, 1, 0)
        other = np.column_stack(
            stage_center_readouts(packet, changed, anchors, clock, rest, cue)
        )
        np.testing.assert_allclose(
            other[clock < 38], full[clock < 38], atol=1e-12, rtol=0
        )
        shortened = np.column_stack(
            stage_center_readouts(
                packet[packet < 38],
                xyz[packet < 38],
                anchors,
                clock[clock < 38],
                rest,
                cue,
            )
        )
        np.testing.assert_allclose(shortened, full[clock < 38], atol=1e-12, rtol=0)
        keep = (packet < 34) | (packet >= 37)
        out = np.column_stack(
            stage_center_readouts(packet[keep], xyz[keep], anchors, clock, rest, cue)
        )
        self.assertTrue(np.isnan(out[(clock >= 35) & (clock < 37)]).all())
        np.testing.assert_allclose(
            out[(clock >= 38) & (clock < 43)],
            full[(clock >= 38) & (clock < 43)],
            atol=1e-8,
            rtol=0,
        )

    def test_original_pilots_reproduce_reserved_trial_results(self):
        files = sorted((ROOT / "data/xdf-csv").glob("*/metadata.json"))
        if not files:
            self.skipTest("Original Polar pilot recordings unavailable")
        self.assertEqual(len(files), 2)
        replay = ROOT / "docs/replay"
        all_trials = load_trials(replay, include_setup=True)
        trials = [t for t in all_trials if t.repeat in (5, 6)]
        repeats = {(t.pilot, t.number): t.repeat for t in all_trials}
        public = json.loads((replay / "pilot-winners-control.json").read_bytes())
        columns = [
            0,
            *(
                1 + public["columns"].index(k)
                for k in ("control_stage_range", "control_stage_cue")
            ),
        ]
        slots = {(s["condition"], s["repeat"]): s["tracks"] for s in public["trials"]}
        attempts = {}
        for pilot, file in enumerate(files, 1):
            timeline, _ = prepare_baselines(read_recording(file.parent))
            rest = pre_baseline_period(file.parent)
            self.assertEqual(rest, timeline.periods["pre_baseline"])
            waves = np.column_stack(
                stage_center_readouts(
                    timeline.packet,
                    timeline.xyz,
                    timeline.range_setup,
                    timeline.clock,
                    rest,
                    timeline.windows[0][-2],
                )
            )
            clock = timeline.clock
            start = timeline.windows[0][-2]
            tracker = StageCenterTracker.fit(
                timeline.packet, timeline.xyz, timeline.range_setup, clock, rest, start
            )
            active = clock >= start + 20
            latest = np.searchsorted(timeline.packet, clock[active], side="right") - 1
            streamed = np.asarray(
                [
                    tracker.step(
                        timeline.xyz[j]
                        if j >= 0 and tick - timeline.packet[j] <= 0.75
                        else None
                    )
                    for tick, j in zip(clock[active], latest, strict=True)
                ]
            )
            np.testing.assert_allclose(streamed, waves[active], atol=2e-13, rtol=0)
            continuous = np.full_like(waves, np.nan)
            continuous[active] = streamed
            available = clock >= timeline.windows[0][-1]
            for number, condition, _, start, end in timeline.windows:
                repeat = repeats[pilot, number]
                rendered = np.asarray(
                    trial_rows(clock, continuous, available, start, end), dtype=float
                )
                released = np.asarray(slots[condition, repeat][pilot - 1], dtype=float)[
                    :, columns
                ]
                np.testing.assert_array_equal(rendered, released)
            indices = timeline.trial_indices(t for t in trials if t.pilot == pilot)
            attempts.update({(pilot, n): waves[ix] for n, ix in indices.items()})
        absolute, paired = score_reserved(trials, attempts, ("range", "cue"))
        for name, rmse in (("range", 1.1030855275), ("cue", 0.7891368355)):
            scores = absolute["balanced"]["methods"][name]
            self.assertAlmostEqual(scores["r"], 0.752390433, places=8)
            self.assertAlmostEqual(scores["level_rmse"], rmse, places=8)
            self.assertAlmostEqual(
                paired["balanced"]["methods"][name]["delta_r"], 0.249175649, places=8
            )
