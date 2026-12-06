import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
from capture_polar_calibration import capture_poses


class StationaryCaptureTest(unittest.TestCase):
    def test_retries_a_moving_pose_and_keeps_validation_separate(self):
        angles = np.linspace(-0.2, 0.2, 30)
        moving = 1000 * np.column_stack((np.sin(angles), np.zeros(30), np.cos(angles)))
        clean = [[40.0, -80.0, 996.0]] * 30
        held_out = [[-40.0, 80.0, -996.0]] * 30
        windows = [(moving, (1, 2))] + [(clean, (2, 3))] * 18 + [(held_out, (3, 4))] * 4
        with (
            patch(
                "capture_polar_calibration.capture_anchor", side_effect=windows
            ) as capture,
            patch("builtins.input", return_value="") as prompt,
            redirect_stdout(io.StringIO()) as output,
        ):
            result = capture_poses(object(), lambda: 0, 1.5, 15)
        self.assertIn("Retry this pose", output.getvalue())
        self.assertEqual(prompt.call_count, 23)
        self.assertTrue(
            all(call.kwargs["contiguous"] for call in capture.call_args_list)
        )
        self.assertEqual(result["poses"], [clean] * 18)
        self.assertEqual(result["validation"], [held_out] * 4)
        self.assertEqual(len(result["measurements"]["validation"]), 4)
