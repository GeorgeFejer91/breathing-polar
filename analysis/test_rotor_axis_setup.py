import io
import unittest
from contextlib import redirect_stderr

import numpy as np
from polar_voluntary_tracker import ThreeLevelCalibration, arguments


def oblique_axes(angle, inclination):
    angle = np.asarray(angle)
    return 1000 * np.column_stack(
        (
            np.cos(inclination) * np.cos(angle),
            np.cos(inclination) * np.sin(angle),
            np.broadcast_to(np.sin(inclination), angle.shape),
        )
    )


class RotorAxisSetupTest(unittest.TestCase):
    def test_rotor_setup_works_with_live_packets_and_three_level_lsl(self):
        csv_arg = ["--csv", "test.csv"]
        lsl = ["--stream", "Polar", *csv_arg]
        osc = ["--osc-acc-address", "/H10_ACC", "--osc-acc-rate", "200", *csv_arg]
        self.assertFalse(arguments(lsl).rotor_axis_setup)
        self.assertTrue(arguments([*lsl, "--rotor-axis-setup"]).rotor_axis_setup)
        self.assertTrue(
            arguments(
                [*osc, "--short-packet-comparison", "--rotor-axis-setup"]
            ).rotor_axis_setup
        )
        with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            arguments([*lsl, "--posture-setup", "--rotor-axis-setup"])
        self.assertIn("--rotor-axis-setup", errors.getvalue())

    def test_rotor_axis_fits_the_full_oblique_arc_beyond_setup(self):
        pitch = np.deg2rad(45)
        anchors = [oblique_axes(np.full(24, mm / 15), pitch) for mm in (-4, 0, 4)]
        incumbent = ThreeLevelCalibration.fit(*anchors)
        calibration = ThreeLevelCalibration.fit(*anchors, rotor_axis=True)
        travel = np.linspace(-20, 20, 81)
        vectors = oblique_axes(travel / 15, pitch)
        self.assertGreater(abs(8 * (incumbent.level(vectors[-1]) - 0.5) - 20), 2)
        np.testing.assert_allclose(
            8 * (calibration.levels(vectors) - 0.5), travel, atol=1e-10
        )

    def test_rotor_axis_keeps_a_held_angle_when_only_inclination_changes(self):
        pitch = np.deg2rad(30)
        anchors = [oblique_axes(np.full(24, mm / 15), pitch) for mm in (4, 0, -4)]
        calibration = ThreeLevelCalibration.fit(*anchors, rotor_axis=True)
        rows = oblique_axes(np.full(24, 20 / 15), np.deg2rad(np.linspace(18, 42, 24)))
        np.testing.assert_allclose(
            8 * (calibration.levels(rows) - 0.5), -20, atol=1e-10
        )

    def test_rotor_rejects_small_setup_arc_and_nearly_vertical_rotation(self):
        def captures(distances, pitch):
            return (
                oblique_axes(np.full(24, mm / 15), np.deg2rad(pitch))
                for mm in distances
            )

        with self.assertRaisesRegex(ValueError, "arc"):
            ThreeLevelCalibration.fit(*captures((-1, 0, 1), 0), rotor_axis=True)
        with self.assertRaisesRegex(ValueError, "gravity"):
            ThreeLevelCalibration.fit(*captures((-6, 0, 6), 82), rotor_axis=True)


if __name__ == "__main__":
    unittest.main()
