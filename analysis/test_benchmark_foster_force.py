import io
import unittest

import numpy as np
from benchmark_foster_force import (
    INPUT_HZ,
    load_recording,
    oracle_time_shift,
    phase_agreement,
    select,
    vibration_adjustment,
)


class FosterForceTest(unittest.TestCase):
    def test_completed_bins_and_band_energy_ignore_future_samples(self):
        time = np.arange(4000) / INPUT_HZ
        acc = np.sin(2 * np.pi * 12 * time)
        louder = acc.copy()
        louder[2000:] *= 10
        records = []
        for wave in (acc, louder):
            source = io.StringIO()
            np.savetxt(
                source,
                np.column_stack((time, wave, 2 * wave, 3 * wave, 4 * wave)),
                delimiter=",",
                header="Time,ACC,PVDF,PZT,ERB",
                comments="",
            )
            source.seek(0)
            records.append(load_recording(source))
        clock, levels, energy = records[0]
        np.testing.assert_allclose(clock, [0.0999, 0.1999, 0.2999, 0.3999])
        np.testing.assert_array_equal(levels[:2], records[1][1][:2])
        np.testing.assert_array_equal(energy[:2], records[1][2][:2])
        self.assertGreater(records[1][2][-1], energy[-1])

    def test_vibration_raises_no_correction_during_a_constant_high_or_low_level(self):
        energy = np.linspace(1, 5, 200)
        setup = np.arange(len(energy)) < 60
        for level in (-1.6, 2.4):
            correction = vibration_adjustment(
                np.full(len(energy), level), energy, setup
            )
            np.testing.assert_array_equal(correction, np.zeros(len(energy)))

    def test_extra_correlation_cannot_buy_a_larger_hold_level_error(self):
        baseline = {
            "r": 0.50,
            "abs_high_level_error": 0.2,
            "abs_low_level_error": 0.2,
            "abs_high_drift": 0.05,
            "abs_low_drift": 0.05,
        }
        choice = select(
            {
                "acceleration gated lead": baseline,
                "acceleration vibration 0.25": {**baseline, "r": 0.51},
                "acceleration vibration 1": {
                    **baseline,
                    "r": 0.56,
                    "abs_low_level_error": 0.30,
                },
                "PZT contact force": {**baseline, "r": 0.95},
            }
        )
        self.assertEqual(choice, "acceleration vibration 0.25")

    def test_locked_breathing_can_be_out_of_phase(self):
        time = np.arange(600) / 10
        belt = np.sin(2 * np.pi * 0.25 * time)
        wave = np.sin(2 * np.pi * 0.25 * (time - 1))
        phase = phase_agreement(wave, belt)
        self.assertGreater(phase["plv"], 0.95)
        self.assertGreater(phase["abs_phase_offset_deg"], 85)
        self.assertGreater(oracle_time_shift(wave, belt), 0.999)
