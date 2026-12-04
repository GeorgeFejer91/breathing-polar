import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from benchmark_wesad_breathing import (
    DEVELOPMENT,
    choose_axis,
    load_stream,
    protocol_blocks,
    sensor_estimates,
    setup_window,
)


class WESADTransferTests(unittest.TestCase):
    def test_schedule_uses_common_interior_and_recorded_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "S14_quest.csv"
            path.write_text(
                "# Subj;S14\n# ORDER;Base;Medi 2;Medi 1;fRead\n"
                "# START;2.5;62.22;84.29;99\n# END;22.5;69.19;91.26;100\n"
            )
            base, guided = protocol_blocks(path)
        self.assertEqual(base, (170, 1325))
        self.assertEqual(guided, [(3742, 4159), (5069, 5486)])
        ticks = np.arange(600, dtype=float) / 10 + base[0]
        self.assertEqual(setup_window(ticks, base).sum(), 300)

    def test_respiBAN_loader_follows_source_channels_and_rejects_counter_gaps(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "S2_respiban.txt"
            header = {
                "device": {
                    "sampling rate": 700,
                    "sensor": ["RESPIRATION", "XYZ", "ECG", "XYZ", "XYZ"],
                }
            }
            raw = np.tile([0, 0, 500, 30000, 221, 37000, 34000], (1400, 1))
            raw[:, 0] = np.arange(len(raw))

            def write(data):
                with path.open("w") as stream:
                    stream.write(
                        "# source\n# " + json.dumps(header) + "\n# EndOfHeader\n"
                    )
                    np.savetxt(stream, data, fmt="%d", delimiter="\t")

            write(raw)
            ticks, held, _, belt = load_stream(path)
            np.testing.assert_array_equal(
                held, np.tile([-600.0, 800.0, 200.0], (len(ticks), 1))
            )
            np.testing.assert_array_equal(belt, np.full(len(ticks), 500.0))
            write(np.delete(raw, 910, axis=0))
            with self.assertRaisesRegex(ValueError, "counter gap"):
                load_stream(path)

    def test_lead_settles_without_ceiling_and_prefix_is_causal(self):
        clock = np.arange(0.4, 65.0, 0.1)
        stamps = np.arange(0.35, clock[-1], 0.36)
        angle = np.where(
            stamps < 36, 0.04 * np.sin(stamps), np.where(stamps < 49, 0.16, -0.13)
        )
        readings = np.stack(
            (np.cos(angle), np.sin(angle), 0.2 * np.ones_like(angle)), axis=1
        )
        held = readings[np.searchsorted(stamps, clock, side="right") - 1]
        setup = (clock >= 5) & (clock < 35)
        output, span = sensor_estimates(clock, held, (stamps, readings), setup)
        self.assertTrue(np.isnan(output[clock < 35]).all())
        self.assertGreater(np.min(output[(clock > 41) & (clock < 49), 1]), 1.5)
        self.assertLess(np.max(output[clock > 53, 1]), -1.4)
        np.testing.assert_allclose(output[clock > 53, 1, 0], output[clock > 53, 1, 1])
        stop = clock < 46
        pst = stamps < 46
        shorter, span2 = sensor_estimates(
            clock[stop], held[stop], (stamps[pst], readings[pst]), setup[stop]
        )
        np.testing.assert_array_equal(span2, span)
        np.testing.assert_allclose(shorter, output[stop], rtol=0, atol=1e-12)

    def test_axis_and_sign_ignore_all_reserved_references_and_timing_outputs(self):
        v = np.sin(np.arange(340) * 0.08)
        estimates = np.stack(
            (np.cos(np.arange(len(v)) * 0.08), -v, np.sin(np.arange(len(v)) * 0.135)),
            axis=1,
        )
        modes = np.stack((estimates, np.zeros_like(estimates)), axis=2)
        records = {
            subject: {"seated guided": [(v, modes, None)]} for subject in DEVELOPMENT
        }
        records[6] = {"seated guided": [(-v, modes, None)]}
        axis, polarity, _ = choose_axis(records)
        self.assertEqual((axis, polarity), (1, -1))

    def test_signed_housing_rotation_preserves_direction_either_side_of_upright(self):
        clock = np.arange(0.4, 65.0, 0.1)
        stamps = np.arange(0.35, clock[-1], 0.36)
        excursion = 0.04 * np.sin(stamps)
        excursion[stamps > 38] = 0.14
        indices = np.searchsorted(stamps, clock, side="right") - 1
        setup = (clock >= 5) & (clock < 35)
        sides = []
        for mount in (-0.2, 0.2):
            angle = mount + excursion
            observed = np.column_stack(
                (np.cos(angle), 0.2 + 0.03 * np.cos(stamps), np.sin(angle))
            )
            trace, _ = sensor_estimates(
                clock, observed[indices], (stamps, observed), setup
            )
            sides.append(trace[:, 4])
        np.testing.assert_allclose(sides[0], sides[1], atol=1e-12)
        self.assertTrue(np.all(sides[0][clock > 40] < -1))
