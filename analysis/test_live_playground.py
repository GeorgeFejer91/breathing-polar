"""Exercise the browser tracker adapter with generated packet arrivals."""

import json
from pathlib import Path
import unittest

import numpy as np

from live_playground import SUPPORTED, Tracker, setup_plan, target, trial_scores


class LivePlaygroundTests(unittest.TestCase):
    def test_target_matches_participant_scale_and_period(self):
        np.testing.assert_allclose(target(np.array([0, 2.5, 5, 7.5, 10])),
                                   [0.5, 0.5 + 2 / 7, 0.5, 0.5 - 2 / 7, 0.5])

    def test_fixed_tilt_reacts_to_packets_and_clears_on_gap(self):
        tracker = Tracker('winner_183')
        tracker.begin('trial')
        packet = np.tile([0, 0, 1000], (36, 1))
        self.assertEqual(tracker.step(packet.tolist(), 0), 0.5)
        packet[:, 0] = -30
        self.assertGreater(tracker.step(packet.tolist(), 0), 0.5)
        self.assertIsNone(tracker.step(packet.tolist(), 0.751))
        self.assertEqual(tracker.step(packet.tolist(), 0), 0.5)

    def test_setup_with_missing_samples_is_rejected(self):
        tracker = Tracker('winner_176')
        tracker.begin('pace')
        for _ in range(100):
            tracker.step(None, None)
        with self.assertRaisesRegex(ValueError, 'coverage'):
            tracker.finish('pace')

    def test_trial_scores_use_display_scale_and_contiguous_coverage(self):
        cue = target(np.arange(400) / 10)
        correlation, locking, _, seconds = trial_scores(cue)
        self.assertAlmostEqual(correlation, 1.0)
        self.assertAlmostEqual(locking, 1.0)
        self.assertEqual(seconds, 40)
        cue[200] = np.nan
        self.assertEqual(trial_scores(cue), [])

    def test_every_polar_only_ranked_candidate_runs_from_its_own_setup(self):
        replay = Path(__file__).resolve().parents[1] / 'docs' / 'replay'
        benchmark = json.loads((replay / 'pilot-feedback-agreement.json').read_bytes())
        winners = json.loads((replay / 'pilot-winners.json').read_bytes())['entries']
        winner_ids = {tuple(winner['method']): winner['id'] for winner in winners}
        harmonic_ids = {'Unguarded': 'harmonic_unguarded',
                        'With motion guard': 'harmonic_guarded',
                        'Motion guard and off-rate fallback': 'harmonic_off_rate'}
        expected = set()
        for key in ('Reserved repeats · all replay candidates', 'Later trials · replay ranking'):
            rows = benchmark['groups'][key]['raw']
            expected.update(self.expected_candidates(benchmark, rows, winner_ids, harmonic_ids))
        self.assertEqual(expected, SUPPORTED)
        for method in sorted(expected):
            with self.subTest(method=method):
                self.check_tracker(method)

    @staticmethod
    def expected_candidates(benchmark, rows, winner_ids, harmonic_ids):
        expected = set()
        for index, *_ in rows:
            family, name = benchmark['methods'][index]
            mode = benchmark['trackingModes'].get(str(index))
            if not mode or mode[0] == 'paired':
                continue
            expected.add(name if family == 'Fixed-scale Polar' else harmonic_ids[name]
                         if family == 'Paced harmonic' else winner_ids.get((family, name), f'benchmark-{index}'))
        return expected

    def check_tracker(self, method):
        tracker = Tracker(method)
        for phase, duration in [*setup_plan(method), ('trial', 8)]:
            tracker.begin(phase)
            levels = []
            for _ in range(duration * 10):
                stamp = tracker.clock / 10
                receipt = np.floor(stamp / .36) * .36
                native_t = receipt - np.arange(35, -1, -1) / 100
                t = native_t - tracker.start_tick / 10
                period = 8 if phase == 'range' else 10
                breath = np.sin(2 * np.pi * t / period - .1)
                depth = .047 if phase == 'range' else (
                    .008 if phase in {'rest', 'reference', 'mark', 'profile_rest'} else .035)
                angle = -.07 - depth * breath
                vibration = .8 * (2 + breath) * np.sin(2 * np.pi * 17 * native_t)
                packet = np.column_stack((1000 * np.sin(angle) + vibration,
                    12 + 6 * np.sin(angle * 10) + 2 * np.sin(native_t) + vibration,
                    1000 * np.cos(angle) + 2 * vibration)).astype(int)
                levels.append(tracker.step(packet.tolist(), stamp - receipt))
            tracker.finish(phase)
        self.assertTrue(all(value is not None for value in levels))
        self.assertGreater(np.ptp(levels), 0.001)
        self.assertIsNone(tracker.step(None, None))


if __name__ == '__main__':
    unittest.main()
