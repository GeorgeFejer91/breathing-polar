import unittest

from export_waveform_replay import COLUMNS, project


class WaveformReplayTest(unittest.TestCase):
    def fixture(self):
        for pilot in ('pilot-01', 'pilot-02'):
            for condition in ('normal', 'deep', 'shallow', 'normal_no_feedback',
                              'deep_no_feedback', 'shallow_no_feedback'):
                for repeat in range(1, 7):
                    values = dict.fromkeys(COLUMNS, '')
                    yield dict(values, row_type='plot', recording_id=pilot, condition=condition,
                               condition_repeat=str(repeat), trial_time_s='0.1234',
                               vernier_calibrated='0.6543217', vernier_force_n='SECRET',
                               source_lsl_timestamp_s='123456.78', metadata_json_chunk='SECRET')

    def test_release_contains_only_relative_timing_and_allowlisted_values(self):
        rows = [dict(row_type='polar_ecg', polar_ecg_uv='SECRET'), *self.fixture()]
        result = project(rows)
        self.assertEqual(len(result['trials']), 36)
        self.assertEqual(result['columns'], list(COLUMNS))
        self.assertEqual(set(result), {'format', 'columns', 'trials'})
        first = result['trials'][0]
        self.assertEqual(set(first), {'condition', 'repeat', 'tracks'})
        self.assertEqual(first['tracks'][0][0][:3], [123, .654322, None])
        self.assertNotIn('SECRET', repr(result))
        self.assertNotIn('123456.78', repr(result))

    def test_missing_match_and_nonfinite_values_are_rejected(self):
        rows = list(self.fixture())
        with self.assertRaises(ValueError):
            project(rows[:-1])
        rows[0]['vernier_calibrated'] = 'inf'
        with self.assertRaises(ValueError):
            project(rows)

    def test_rows_beyond_the_replay_duration_are_excluded(self):
        rows = list(self.fixture())
        rows.append(dict(rows[0], trial_time_s='40.01'))
        self.assertEqual(len(project(rows)['trials'][0]['tracks'][0]), 1)
