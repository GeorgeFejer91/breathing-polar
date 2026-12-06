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
