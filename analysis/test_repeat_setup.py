"""Verify repeat-setup control on a known, independently generated gravity signal."""

import hashlib
import json
import unittest

import numpy as np
from benchmark_repeat_setup import PRIMARY, repeat_setup_inputs
from polar_repeat_setup import MATCHED_TIMING, RepeatSetupTracker

STRONG = "repeat setup 0.03"
METHODS = tuple(
    name + variant
    for name in (PRIMARY, STRONG)
    for variant in ("", " cue scale", " cue anchors")
)
# 4 s inhale, high hold, exhale and low hold, then independently prescribed
# intermediate levels and changes in rate and amplitude. Positions in radians.
KNOTS = [20, 24, 28, 32, 36, 39, 45, 50, 58, 60, 65, 66.8, 70, 75.5, 78, 83, 91]
PITCH = [
    -0.08,
    0.08,
    0.08,
    -0.08,
    -0.08,
    0.0,
    0.0,
    0.04,
    0.04,
    -0.04,
    -0.04,
    0.065,
    -0.02,
    0.035,
    -0.06,
    0.0,
    0.0,
]


def gravity_fixture(*, noisy=False, pose_shift=0, roll_shift=0, flat_after_setup=False):
    """Simulated 100 Hz proper acceleration, packed in groups of 36 as in the pilots."""
    native_ticks = np.arange(-3035, 9200)
    t = native_ticks[: (len(native_ticks) // 36) * 36] / 100
    phase = 2 * np.pi * t / 10
    pitch = 0.035 * np.sin(phase)
    roll = np.zeros_like(t)
    if noisy:
        # Half a second of phase error and a reduced excursion in the second
        # setup cycle. Add a sideways movement with a component along pitch.
        repeat = (t >= 10) & (t < 20)
        pitch[repeat] = 0.030 * np.sin(phase[repeat] - np.pi / 10) + 0.004
        nuisance = 0.008 * np.sin(2 * phase[repeat])
        pitch[repeat] += nuisance
        roll[repeat] += 1.5 * nuisance
    tracking = t >= 20
    pitch[tracking] = 0.0 if flat_after_setup else np.interp(t[tracking], KNOTS, PITCH)
    # A trunk pitch on the same axis changes gravity exactly like chest pitch.
    pitch[(t >= 52) & (t < 58)] += pose_shift
    roll[(t >= 52) & (t < 58)] += roll_shift
    gravity = np.column_stack(
        (np.sin(pitch) * np.cos(roll), np.sin(roll), np.cos(pitch) * np.cos(roll))
    )
    if noisy:
        gravity += np.random.default_rng(411).normal(0, 0.0007, gravity.shape)
    native_mg = 1000 * gravity.reshape(-1, 36, 3)
    packets = t[35::36]
    means = native_mg[:, -12:].mean(axis=1) / 1000
    anchors = means[packets < 0]
    clock = np.arange(-300, 915) / 10
    return packets, means, anchors, clock, 0.0, native_mg.reshape(-1, 3)


def window(wave, clock, begin, end):
    return wave[(clock >= begin) & (clock < end)]


class RepeatSetupPhysicsTests(unittest.TestCase):
    def test_matched_projection_preserves_legacy_pair_and_held_marks(self):
        packet, xyz, anchors, clock, start, _ = gravity_fixture(noisy=True)
        default = RepeatSetupTracker.fit(packet, xyz, anchors, clock, start)
        setup = packet < start + 20
        tracker = RepeatSetupTracker.fit(
            packet[setup],
            xyz[setup],
            anchors,
            clock[clock < start + 20],
            start,
            projection_matched=True,
        )
        self.assertEqual(default.parameters(), tracker.parameters())
        with self.assertRaisesRegex(ValueError, "projection_matched=True"):
            default.projection_matched_level()
        params = tracker.projection_matched_parameters()
        self.assertGreater(params["gain"], 0)
        self.assertFalse(np.allclose(params["coefficients"], default.coefficients))
        self.assertTrue(np.isnan(tracker.projection_matched_level()))

        pitch = np.array([-0.095, 0.0, 0.095])
        marks = np.column_stack((np.sin(pitch), np.zeros(3), np.cos(pitch)))
        report = tracker.check_marked_levels(marks)
        expected = report.pop(MATCHED_TIMING)
        self.assertEqual(report, default.check_marked_levels(marks))
        self.assertEqual(expected["ordering"], "increasing")
        self.assertLess(expected["levels"]["low"], 0)
        self.assertGreater(expected["levels"]["high"], 1)
        for label, mark in zip(("low", "middle", "high"), marks, strict=True):
            held = []
            for _ in range(120):
                np.testing.assert_array_equal(tracker.step(mark), default.step(mark))
                held.append(tracker.projection_matched_level())
                self.assertEqual(held[-1], tracker.projection_matched_level())
            # Four consecutive seconds after settling at each independently marked level.
            np.testing.assert_allclose(
                held[-40:], expected["levels"][label], atol=1e-12, rtol=0
            )
        for absent in (None, np.full(3, np.nan)):
            self.assertTrue(np.isnan(tracker.step(absent)).all())
            self.assertTrue(np.isnan(tracker.projection_matched_level()))
            tracker.step(marks[1])
            self.assertAlmostEqual(
                tracker.projection_matched_level(), expected["levels"]["middle"]
            )
        self.assertEqual(params, tracker.projection_matched_parameters())

    def test_independent_marked_levels_detect_reversed_setup_without_changing_tracking(
        self,
    ):
        packet, xyz, anchors, clock, start, _ = gravity_fixture()
        setup = (packet >= start) & (packet < start + 20)
        tilt = np.array([-0.08, 0.0, 0.08])
        marks = np.column_stack((np.sin(tilt), np.zeros(3), np.cos(tilt)))
        # A stray row and a missing row leave the finite-row median unchanged.
        captures = (
            np.array([marks[0], marks[0], marks[2], [np.nan] * 3]),
            marks[1],
            marks[2],
        )
        for flipped, expected_order in ((False, "increasing"), (True, "reversed")):
            means = xyz.copy()
            if flipped:
                means[setup, 0] *= -1
            tracker = RepeatSetupTracker.fit(packet, means, anchors, clock, start)
            control = RepeatSetupTracker.fit(packet, means, anchors, clock, start)
            previous = tracker.parameters()
            for latest in (marks[1], marks[0], marks[2]):
                np.testing.assert_array_equal(
                    tracker.step(latest), control.step(latest)
                )
            report = tracker.check_marked_levels(captures)
            json.dumps(report, allow_nan=False)
            self.assertEqual(report, tracker.check_marked_levels(marks))
            self.assertEqual(previous, tracker.parameters())
            for latest in (marks[0], marks[1], None, marks[2]):
                np.testing.assert_array_equal(
                    tracker.step(latest), control.step(latest)
                )
            # Compare the reported medians' steady values with the ordinary
            # live readout after it has settled on each individual observation.
            for index, (label, mark) in enumerate(
                zip(("low", "middle", "high"), marks, strict=True)
            ):
                for _ in range(100):
                    held = tracker.step(mark)
                for name, actual in zip(
                    (PRIMARY, STRONG + " cue anchors"), held, strict=True
                ):
                    row = report[name]
                    self.assertEqual(row["ordering"], expected_order)
                    self.assertAlmostEqual(row["levels"][label], actual, places=10)
                    if index:
                        step_label = ("low_to_middle", "middle_to_high")[index - 1]
                        previous_label = ("low", "middle")[index - 1]
                        self.assertAlmostEqual(
                            row["steps"][step_label],
                            actual - row["levels"][previous_label],
                        )
            self.assertGreater(
                abs(
                    report[PRIMARY]["levels"]["high"] - report[PRIMARY]["levels"]["low"]
                ),
                1.0,
            )
        for ambiguous in (
            (marks[0], marks[2], marks[1]),
            (marks[0], marks[0], marks[2]),
        ):
            for row in tracker.check_marked_levels(ambiguous).values():
                self.assertEqual(row["ordering"], "mixed/tied")
        incomplete = tracker.check_marked_levels(([], marks[1], marks[2]))
        for row in incomplete.values():
            self.assertEqual(row["ordering"], "unavailable")
            self.assertIsNone(row["levels"]["low"])
            self.assertIsNone(row["steps"]["low_to_middle"])
            self.assertIsNotNone(row["steps"]["middle_to_high"])

    def test_tracker_accepts_fresh_packet_means_and_resets_at_gaps(self):
        packet, xyz, anchors, clock, start, raw = gravity_fixture(noisy=True)
        keep = (packet < 38) | (packet >= 42)
        xyz, raw, packet = xyz[keep], raw.reshape(-1, 36, 3)[keep], packet[keep]
        after = clock - start >= 20
        setup_packets = packet < start + 20
        tracker = RepeatSetupTracker.fit(
            packet[setup_packets], xyz[setup_packets], anchors, clock[~after], start
        )
        calibration = json.dumps(tracker.parameters(), allow_nan=False)
        before = np.searchsorted(packet, clock[after], side="right") - 1
        live = np.array(
            [
                tracker.step(xyz[i] if t - packet[i] <= 0.75 else None)
                for t, i in zip(clock[after], before, strict=True)
            ]
        )
        waves, _ = repeat_setup_inputs(
            packet, xyz, anchors, clock, start, raw.reshape(-1, 3)
        )
        expected = np.column_stack((waves[PRIMARY], waves[STRONG + " cue anchors"]))
        np.testing.assert_allclose(live, expected[after], rtol=0, atol=1e-12)
        self.assertEqual(calibration, json.dumps(tracker.parameters(), allow_nan=False))

    def test_live_pair_matches_both_original_native_pilots_at_replay_precision(self):
        from benchmark_pilot_baselines import prepare_baselines
        from reconstruct_pilot_feedback import ROOT, read_recording

        # Frozen before extracting the live implementation. The digests encode
        # both legacy waveforms side-by-side at the replay's six decimal places.
        original = [
            (
                31037,
                1801,
                "e454d592eece7bf7d5c2ae3f16eb893f6653d19bf4041401a68b42175efe60e0",
                "0262130cecd966d1c95e5ac2d9488c1b4227c6a38b58e23864464ba26c41a611",
            ),
            (
                31384,
                1800,
                "01a8b948aba98e9919db559b8b8030bd5bd16b381a4de2b9948897c3463dc55f",
                "5f5636333bd2b3396bef76ab8a1c80c24709c31560a102b66e615204f672b24d",
            ),
        ]
        recordings = sorted((ROOT / "data/xdf-csv").glob("*/metadata.json"))
        if not recordings:
            self.skipTest("Original native pilots unavailable")
        for recording, (nticks, nbase, all_hash, base_hash) in zip(
            recordings, original, strict=True
        ):
            trial, _ = prepare_baselines(read_recording(recording.parent))
            start = trial.windows[0][-2]
            setup = trial.packet < start + 20
            active = trial.clock - start >= 20
            tracker = RepeatSetupTracker.fit(
                trial.packet[setup],
                trial.xyz[setup],
                trial.range_setup,
                trial.clock[~active],
                start,
            )
            clock = trial.clock[active]
            before = np.searchsorted(trial.packet, clock, side="right") - 1
            levels = np.array(
                [
                    tracker.step(trial.xyz[i] if t - trial.packet[i] <= 0.75 else None)
                    for t, i in zip(clock, before, strict=True)
                ]
            )
            encoded = np.nan_to_num(np.rint(levels * 1e6), nan=-2147483648).astype(
                "<i4"
            )
            begin, stop = trial.periods["post_baseline"]
            baseline = encoded[(clock >= begin) & (clock < stop)]
            self.assertEqual((len(encoded), len(baseline)), (nticks, nbase))
            self.assertEqual(hashlib.sha256(encoded.tobytes()).hexdigest(), all_hash)
            self.assertEqual(hashlib.sha256(baseline.tobytes()).hexdigest(), base_hash)

    def test_four_second_box_and_graded_levels(self):
        inputs = gravity_fixture()
        clock = inputs[3]
        waves, _ = repeat_setup_inputs(*inputs, projection_matched=True)
        for name in (*METHODS, MATCHED_TIMING):
            with self.subTest(method=name):
                wave = waves[name]
                self.assertTrue(np.all(np.isnan(wave[clock < 20])))
                self.assertTrue(np.all(np.isfinite(wave[clock >= 20])))
                # Score the end of actual four-second holds after filter settling.
                levels = [
                    np.median(window(wave, clock, end - 0.5, end))
                    for end in (36, 65, 45, 58, 28)
                ]
                self.assertTrue(np.all(np.diff(levels) > 0.1))
                self.assertLess(levels[0], 0)
                self.assertGreater(levels[-1], 1)
                for end in (28, 36, 45, 58, 65):
                    self.assertLess(np.ptp(window(wave, clock, end - 1, end)), 0.001)
                irregular = (clock >= 65) & (clock < 83)
                expected = np.interp(clock[irregular], KNOTS, PITCH)
                self.assertGreater(np.corrcoef(wave[irregular], expected)[0, 1], 0.95)
        for name in (PRIMARY, STRONG):
            np.testing.assert_allclose(
                window(waves[name], clock, 53, 58),
                window(waves[name + " static"], clock, 53, 58),
                atol=0.001,
            )

    def test_setup_errors_noise_and_same_axis_posture(self):
        inputs = gravity_fixture(noisy=True)
        clock = inputs[3]
        waves, weights = repeat_setup_inputs(*inputs)
        shifted, _ = repeat_setup_inputs(*gravity_fixture(noisy=True, pose_shift=0.035))
        for name in (PRIMARY, STRONG):
            with self.subTest(method=name):
                self.assertGreater(abs(weights[name]), 0.05)
                self.assertGreater(weights[name + " cue gain"], 0)
        # A posture shift in the coupled pitch/roll direction seen during setup
        # lets us compare the learned rejection with a single frozen axis.
        oblique, _ = repeat_setup_inputs(
            *gravity_fixture(noisy=True, pose_shift=0.035, roll_shift=0.0525)
        )

        def oblique_bias(name):
            return abs(np.median(window(oblique[name] - waves[name], clock, 56, 58)))

        self.assertLess(oblique_bias(STRONG), oblique_bias(PRIMARY))
        self.assertLess(oblique_bias(PRIMARY), oblique_bias("one axis"))
        for name in METHODS:
            with self.subTest(method=name):
                wave = waves[name]
                high = np.median(window(wave, clock, 27, 28))
                low = np.median(window(wave, clock, 35, 36))
                middle = np.median(window(wave, clock, 44, 45))
                self.assertLess(low, middle)
                self.assertLess(middle, high)
                self.assertGreater(high - low, 0.9)
                self.assertLess(np.ptp(window(wave, clock, 27, 28)), 0.02)
                # Constant prescribed breathing, but a held trunk pitch still moves the output.
                bias = window(shifted[name] - wave, clock, 56, 58)
                self.assertGreater(np.median(bias) / (high - low), 0.15)
                np.testing.assert_array_equal(
                    wave[clock < 52], shifted[name][clock < 52]
                )
        flat, _ = repeat_setup_inputs(*gravity_fixture(flat_after_setup=True))
        for name in METHODS:
            self.assertLess(np.ptp(window(flat[name], clock, 24, 91)), 0.0001)

    def test_dropout_recovery_and_prefix_causality(self):
        packet, xyz, anchors, clock, start, raw = gravity_fixture(noisy=True)
        raw = raw.reshape(-1, 36, 3)
        full, fits = repeat_setup_inputs(
            packet,
            xyz,
            anchors,
            clock,
            start,
            raw.reshape(-1, 3),
            projection_matched=True,
        )
        prefix = clock <= 58
        past = packet <= clock[prefix][-1]
        partial, before = repeat_setup_inputs(
            packet[past],
            xyz[past],
            anchors,
            clock[prefix],
            start,
            None,  # Native rows are redundant once the completed packet means are known.
            projection_matched=True,
        )
        self.assertEqual(fits, before)
        keep = (packet < 38) | (packet >= 42)
        gapped, after = repeat_setup_inputs(
            packet[keep],
            xyz[keep],
            anchors,
            clock,
            start,
            raw[keep].reshape(-1, 3),
            projection_matched=True,
        )
        self.assertEqual(fits, after)
        resume = np.flatnonzero(clock >= packet[packet >= 42][0])[0]
        for name in (*METHODS, MATCHED_TIMING):
            with self.subTest(method=name):
                np.testing.assert_allclose(
                    full[name][prefix], partial[name], rtol=0, atol=1e-12
                )
                np.testing.assert_array_equal(
                    gapped[name][clock < 38], full[name][clock < 38]
                )
                self.assertTrue(np.all(np.isnan(window(gapped[name], clock, 39, 42))))
                self.assertTrue(np.all(np.isfinite(gapped[name][resume:])))
                np.testing.assert_allclose(
                    gapped[name][clock >= 46], full[name][clock >= 46], atol=1e-7
                )
        setup_gap = (packet < 2) | (packet >= 5)
        with self.assertRaisesRegex(ValueError, "continuous Polar coverage"):
            repeat_setup_inputs(
                packet[setup_gap],
                xyz[setup_gap],
                anchors,
                clock,
                start,
                raw[setup_gap].reshape(-1, 3),
            )


if __name__ == "__main__":
    unittest.main()
