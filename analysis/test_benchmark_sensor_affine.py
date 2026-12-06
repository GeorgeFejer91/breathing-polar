import unittest

import numpy as np
from benchmark_sensor_affine import (
    AXIS_RESPONSE,
    BIAS_MG,
    FACE_DIRECTIONS,
    FACES,
    OBLIQUE_DIRECTIONS,
    best_direction_match,
    check_faces,
    correct,
    fit_faces,
    fit_gravity_magnitude,
)


class SensorAffineTest(unittest.TestCase):
    def setUp(self):
        readings = 1000 * FACE_DIRECTIONS @ AXIS_RESPONSE + BIAS_MG
        self.faces = {
            face: np.tile(row, (20, 1))
            for face, row in zip(FACES, readings, strict=True)
        }

    def test_exact_affine_fit_recovers_reserved_oblique_orientations(self):
        fits = fit_faces(self.faces)
        expected = 1000 * OBLIQUE_DIRECTIONS
        raw = expected @ AXIS_RESPONSE + BIAS_MG
        np.testing.assert_allclose(
            correct(raw, fits["full affine"]), expected, atol=1e-10
        )
        validation = [
            {"direction_g": axis, "samples_mg": np.tile(row, (20, 1))}
            for axis, row in zip(OBLIQUE_DIRECTIONS, raw, strict=True)
        ]
        scores = check_faces(fits, validation)
        self.assertEqual(best_direction_match(scores), "full affine")
        self.assertLess(scores["full affine"]["worst_direction_error_deg"], 2e-6)
        self.assertGreater(scores["offset only"]["worst_direction_error_deg"], 0.5)

    def test_wrong_face_order_is_rejected(self):
        self.faces["y+"], self.faces["y-"] = self.faces["y-"], self.faces["y+"]
        with self.assertRaisesRegex(ValueError, "positive frame"):
            fit_faces(self.faces)

    def test_unlabeled_poses_recover_gravity_geometry_up_to_rotation(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(18, 3))
        train /= np.linalg.norm(train, axis=1, keepdims=True)
        raw = 1000 * train @ AXIS_RESPONSE + BIAS_MG
        fit, _ = fit_gravity_magnitude(np.repeat(raw[:, None], 20, axis=1))
        expected = 1000 * OBLIQUE_DIRECTIONS
        corrected = correct(expected @ AXIS_RESPONSE + BIAS_MG, fit)
        np.testing.assert_allclose(fit[0], BIAS_MG, atol=1e-8)
        np.testing.assert_allclose(corrected @ corrected.T, expected @ expected.T)
        self.assertGreater(np.max(abs(corrected - expected)), 1.0)

    def test_unlabeled_poses_from_one_plane_are_rejected(self):
        theta = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        poses = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
        raw = 1000 * poses @ AXIS_RESPONSE + BIAS_MG
        with self.assertRaisesRegex(ValueError, "spread across three axes"):
            fit_gravity_magnitude(np.repeat(raw[:, None], 20, axis=1))
