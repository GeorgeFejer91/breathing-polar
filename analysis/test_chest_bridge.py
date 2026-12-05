import unittest

import numpy as np
from benchmark_chest_bridge import SUPPORTS, bridge_distance, select_joint
from scipy.spatial.transform import Rotation


class ChestBridgeTests(unittest.TestCase):
    def test_joint_selection_uses_neither_task_from_the_held_wearer(self):
        names = ("rotor/left", "rotor/right")
        shape = {
            person: (
                person,
                [
                    (name, person, 2.0, 0.8, {"signed_r": r})
                    for name, r in zip(names, values, strict=True)
                ],
            )
            for person, values in ((1, (0.8, 0.72)), (2, (-0.9, 0.95)))
        }
        holds = {
            person: (
                person,
                [
                    (name, person, 2.0, 0.8, {"r": r, "plateau_mae": error})
                    for name, (r, error) in zip(names, values, strict=True)
                ],
            )
            for person, values in (
                (1, ((0.9, 0.1), (0.88, 0.15))),
                (2, ((-0.8, 1.3), (0.98, 0.01))),
            )
        }
        self.assertEqual(select_joint(shape, holds, lambda p: p != 2), "left")
        self.assertEqual(select_joint(shape, holds, lambda p: True), "right")

    def test_signed_probe_travel_ignores_rigid_translation_and_rotation(self):
        fixed_feet = np.array([[[-3, 5, 0], [3, 5, 0]], [[-3, -5, 0], [3, -5, 0]]])
        target = np.array([-3.0, -0.5, 0, 0.1, 0.1, 0.1, 5.0])
        feet = np.broadcast_to(fixed_feet, (len(target), 2, 2, 3))
        contact = np.column_stack((np.zeros((len(target), 2)), target))
        rot = Rotation.from_euler(
            "xy", np.column_stack((target * 12, target * -7)), degrees=True
        )
        rotation = rot.as_matrix()
        translation = np.column_stack((target, target**2, target * 20))
        moved_feet = (
            np.einsum("nij,nabj->nabi", rotation, feet) + translation[:, None, None]
        )
        moved_contact = rot.apply(contact) + translation
        for support in SUPPORTS:
            d, frame = bridge_distance(moved_feet, moved_contact, support)
            np.testing.assert_allclose(d, target, atol=1e-12)
            distance, neutral_frame = bridge_distance(feet, contact, support)
            np.testing.assert_array_equal(distance, target)
            np.testing.assert_allclose(
                frame, neutral_frame @ rotation.swapaxes(1, 2), atol=1e-12
            )


if __name__ == "__main__":
    unittest.main()
