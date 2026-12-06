import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from benchmark_tension_route import changing_bend, friction_budget, sheath_output
from check_polar_tension import check_transfer
from polar_voluntary_tracker import OUTLET_LABELS
from stream_combiner_gauges import TENSION_LABELS, TENSION_TYPE
from test_export_wearer_control import native_clock, xdf_chunk, xdf_stream


def force_values(time):
    upstream = np.select(
        [time < 12.2, time < 17, time < 21.2], [19, 18.8, 1], default=1.2
    )
    at_drum = np.select(
        [time < 12.35, time < 17, time < 21.35], [19, 18.95, 1], default=1.2
    )
    polar = np.select(
        [time < 12.55, time < 17, time < 21.55], [19, 18.95, 1], default=1.05
    )
    return upstream, at_drum, polar


PLATEAUS = [
    {"start_s": 8, "end_s": 12, "force_n": 19},
    {
        "start_s": 12.5,
        "end_s": 16.5,
        "force_n": 18.8,
        "check_reversal": True,
        "change_start_s": 12.2,
    },
    {"start_s": 17, "end_s": 21, "force_n": 1},
    {
        "start_s": 21.5,
        "end_s": 25.5,
        "force_n": 1.2,
        "check_reversal": True,
        "change_start_s": 21.2,
    },
]


class TensionTransferTests(unittest.TestCase):
    def test_sheath_can_erase_a_high_load_reversal_without_decay(self):
        x = [10, 19, 19, 18.8, 18.8]
        np.testing.assert_array_equal(sheath_output(x, 0), x)
        stuck = sheath_output(x, 0.01)
        self.assertAlmostEqual(stuck[1], 19 * np.exp(-0.01))
        np.testing.assert_array_equal(stuck[1:], np.repeat(stuck[1], 4))
        self.assertGreater(changing_bend()["19.0"], 0.16)
        self.assertAlmostEqual(friction_budget(19, 0.16), 0.001058, places=6)

    def test_independent_force_channels_attribute_cable_and_rotor_losses(self):
        time = np.arange(1401) / 50
        polar = force_values(time)[2]
        levels = 0.5 + (polar - 10) / 4.8
        gauge_time = np.arange(2801) / 100
        gauges = np.column_stack(force_values(gauge_time)[:2])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            xdf = root / "tension.xdf"
            setup = root / "tension-polar.setup.json"
            loads = root / "loads.json"
            setup.write_text(
                json.dumps(
                    {
                        "windows_lsl_s": {
                            name: [native_clock(begin, 1), native_clock(begin + 1, 1)]
                            for name, begin in (("low", 1), ("middle", 3), ("high", 5))
                        },
                        "calibration": {
                            "center": [1, 0, 0],
                            "tangent": [0, 1, 0],
                            "low_angle": -4 / 15,
                            "high_angle": 4 / 15,
                        },
                    }
                ),
                encoding="utf-8",
            )
            loads.write_text(
                json.dumps({"setup_loads_n": [7.6, 10.0, 12.4], "plateaus": PLATEAUS}),
                encoding="utf-8",
            )
            xdf.write_bytes(
                b"XDF:"
                + xdf_chunk(1, b"<info><version>1.0</version></info>")
                + xdf_stream(
                    1,
                    "PolarControl",
                    "tension-polar",
                    OUTLET_LABELS,
                    time,
                    np.column_stack((levels, time, time, time)),
                )
                + xdf_stream(
                    2,
                    TENSION_TYPE,
                    "tension-gauges",
                    TENSION_LABELS,
                    gauge_time,
                    gauges,
                )
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("check_polar_tension.py")),
                    str(xdf),
                    str(setup),
                    str(loads),
                    "--settle-s",
                    "0.5",
                    "--height-tolerance-n",
                    "0.10",
                    "--max-gap-s",
                    "0.05",
                    "--clock-tolerance-s",
                    "0.005",
                    "--gauge-source-id",
                    "tension-gauges",
                    "--gauge-max-gap-s",
                    "0.035",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)["force_transfer"]
        high, low = report["reversals"]
        self.assertTrue(high["input_step_pass"])
        self.assertTrue(low["input_step_pass"])
        self.assertAlmostEqual(high["cable_gain"], 0.25)
        self.assertAlmostEqual(high["rotor_readout_step_error_n"], 0)
        self.assertAlmostEqual(low["cable_gain"], 1)
        self.assertAlmostEqual(low["rotor_readout_step_error_n"], -0.15)
        self.assertAlmostEqual(low["overall_gain"], 0.25)
        self.assertTrue(high["timing"]["drum_force_n"]["first_second_covered"])
        self.assertIsNone(high["timing"]["drum_force_n"]["confirmed_s"])
        self.assertAlmostEqual(
            low["timing"]["drum_force_n"]["confirmed_s"], 0.35, delta=0.02
        )
        self.assertIsNone(low["timing"]["polar_force_n"]["confirmed_s"])

        # A gauge gap at the event leaves timing unqualified even if its late value is measured.
        gauges[(gauge_time >= 21.2) & (gauge_time < 21.7)] = np.nan
        gap = check_transfer(
            time,
            polar,
            gauge_time,
            gauges,
            PLATEAUS,
            settle=0.5,
            tolerance=0.10,
            max_gap=0.05,
            gauge_gap=0.035,
        )["reversals"][1]
        self.assertTrue(gap["input_step_pass"])
        self.assertFalse(gap["timing"]["drum_force_n"]["first_second_covered"])
        self.assertIsNone(gap["timing"]["drum_force_n"]["confirmed_s"])


if __name__ == "__main__":
    unittest.main()
