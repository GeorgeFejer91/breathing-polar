import io
import pickle
import unittest
from datetime import date

import numpy as np
from benchmark_standing_chest_depth import (
    DT,
    SITES,
    _Reader,
    back_frame,
    camera_waves,
    paired_trial,
    sample,
    setup_axes,
    sagittal_pitch,
    summarize,
    sync_event,
)


class StandingChestDepthTest(unittest.TestCase):
    def test_back_frame_retains_level_changes_and_ignores_rigid_rotations(self):
        from scipy.spatial.transform import Rotation

        tilt = np.repeat([-0.8, 1.7, 0.1, 0.22], 40)
        chest = np.column_stack(
            (np.zeros_like(tilt), -np.ones_like(tilt), np.tan(np.radians(tilt)))
        )
        rotation = Rotation.from_euler(
            "xyz",
            np.column_stack((np.linspace(-5, 6, len(tilt)), 2 * tilt, 3 * tilt)),
            degrees=True,
        )
        translation = np.column_stack((tilt, tilt**2, np.linspace(0, 3, len(tilt))))
        marks = {
            "L4_1": [1, 2, 0],
            "L7_1": [-1, 2, 0],
            "L4_7": [1, -2, 0],
            "L7_7": [-1, -2, 0],
        }
        xyz = {key: rotation.apply(point) + translation for key, point in marks.items()}
        corrected = sagittal_pitch(rotation.apply(chest), *back_frame(xyz))
        np.testing.assert_allclose(corrected, tilt, atol=1e-12)
        xyz["L4_1"][17] = np.nan
        _, front = back_frame(xyz)
        self.assertTrue(np.isnan(front[17]).all())
        self.assertTrue(np.isfinite(front[18]).all())

    def test_inert_reader_decodes_original_data_representation(self):
        # The source release uses numpy.core globals and protocol 3. NumPy 2
        # writes the equivalent numpy._core name; recreate the original spelling.
        values = np.array([3.125, -2.0], dtype="<f8")
        data = pickle.dumps(values, protocol=3).replace(
            b"cnumpy._core.", b"cnumpy.core."
        )
        array = _Reader(io.BytesIO(data)).load()
        np.testing.assert_array_equal(array.values(), values)
        # Ordinary Python classes are outside the public file schema.
        with self.assertRaises((ValueError, KeyError)):
            _Reader(io.BytesIO(pickle.dumps(date(2020, 1, 1), protocol=3))).load()

    def test_anatomical_pitch_sign_and_rigid_translation(self):
        t = np.arange(600) * DT
        up = np.array([0.0, 1.0, 0.0])
        front = np.array([0.0, 0.0, 1.0])
        xyz = {
            k: np.tile(np.asarray(v, dtype=float), (len(t), 1))
            for k, v in {
                "L1_1": [0, 180, 0],
                "L1_7": [0, -100, 0],
                "L1_3": [0, 30, 0],
                "L11_4": [-60, 0, 90],
                "L13_4": [60, 0, 90],
                "L11_3": [-60, 60, 90],
                "L9_3": [0, 60, 100],
                "L9_4": [0, 0, 100],
            }.items()
        }
        np.testing.assert_allclose(setup_axes(xyz), [up, front])
        xyz["L9_4"][:, 2] += 60 * np.tan(np.deg2rad(12.0))
        for positions in xyz.values():
            positions[:, 2] += np.sin(t)
        stamps = np.array([f"20000101-0000{x:06.3f}" for x in t])
        data = {
            "xyz": xyz,
            "time_merged": stamps,
            "time_front": stamps,
            "time_back": stamps,
            "volume_tet": t.copy(),
            "volumes_1Hz": t.copy(),
        }
        _, waves, _ = camera_waves(data, (up, front))
        np.testing.assert_allclose(waves["central"][30:-5], 12, atol=1e-10)
        np.testing.assert_allclose(waves["right"][30:-5], 0, atol=1e-10)

    def test_sync_maneuver_recovers_offset_and_is_excluded_from_depth(self):
        t = np.arange(0, 40, DT)
        v = 0.25 * np.sin(2 * np.pi * t / 4) + 1.8 * np.exp(-(((t - 34) / 0.7) ** 2))
        ce = sync_event(v)
        self.assertAlmostEqual(t[ce[1]], 34.0, delta=0.15)
        lag_ticks = 37
        camera_t = np.arange(len(t) + lag_ticks) * DT
        camera_v = np.r_[np.repeat(v[0], lag_ticks), v]
        waves = {k: camera_v.copy() for k in (*SITES, "shape", "thickness")}
        spiro = np.column_stack([t * 1000, v, np.gradient(v, DT)])
        result = paired_trial((camera_t, waves, camera_v), spiro)
        self.assertAlmostEqual(result["sync_lag_s"], lag_ticks * DT)
        batch = result["shifts"][0]
        self.assertGreaterEqual(len(batch["breaths"]), 5)
        for breath in batch["breaths"]:
            self.assertLess(breath["liters"], 0.55)
            self.assertAlmostEqual(breath["central"], breath["liters"], places=9)
        self.assertEqual(len(batch["breaths"]), len(result["shifts"][0.25]["breaths"]))
        self.assertIsNone(sync_event(np.zeros(500)))

    def test_gaps_and_setup_sign_do_not_change_reference_opportunities(self):
        stamps = np.array([0.0, 0.02, 0.04, 0.5, 0.52])
        sampled = sample(stamps, stamps * 5, np.array([0.03, 0.20, 0.51]))
        self.assertTrue(np.isnan(sampled[1]))
        np.testing.assert_allclose(sampled[[0, 2]], [0.15, 2.55])
        breaths = [
            {
                "liters": v,
                "central": -v if v != 3 else None,
                "right": v,
                "shape": v,
                "thickness": v,
            }
            for v in [1.0, 2.0, 3.0, 4.0]
        ]
        batch = {
            "wave_r": dict.fromkeys((*SITES, "shape", "thickness"), 0.5),
            "breaths": breaths,
        }
        people = {
            "s": {
                "setup_sign": {"central": -1, "right": 1},
                "trials": {"Test2": {"shifts": {0.0: batch}}},
            }
        }
        scores = summarize(people)
        self.assertEqual(scores["central"]["reference_expirations"], 4)
        self.assertEqual(scores["central_setup_sign"]["covered_expirations"], 3)
        self.assertEqual(scores["central_setup_sign"]["direction_correct"], 3)
        same = summarize(people, required=("central", "shape"))
        self.assertEqual(same["shape"]["covered_expirations"], 3)
        self.assertEqual(same["shape"]["reference_expirations"], 4)
        self.assertAlmostEqual(scores["central"]["depth_r"]["median"], -1)
        self.assertAlmostEqual(scores["central_setup_sign"]["depth_r"]["median"], 1)


if __name__ == "__main__":
    unittest.main()
