"""Calibrate the relative angle of a rotor and its support with paired Polar readings."""

from dataclasses import dataclass

import numpy as np
from polar_voluntary_tracker import ThreeLevelCalibration, direction

MIN_IN_PLANE_MG = 200
MIN_POSE_SINGULAR_RATIO = 0.01
MAX_POSE_RESIDUAL = 2 * np.sin(np.deg2rad(1))


@dataclass(frozen=True)
class PairedRotorCalibration:
    rotor: ThreeLevelCalibration
    support_to_rotor: np.ndarray

    @classmethod
    def fit(cls, rotor, locked_support, locked_rotor):
        """Align paired gravity directions recorded with the drum locked at neutral."""
        support = np.asarray(locked_support, dtype=float)
        mounted = np.asarray(locked_rotor, dtype=float)
        if (
            support.ndim != 2
            or support.shape != mounted.shape
            or support.shape[1] != 3
            or len(support) < 3
        ):
            raise ValueError(
                "Record three or more paired XYZ poses with the drum locked"
            )
        support = np.array([direction(row) for row in support])
        mounted = np.array([direction(row) for row in mounted])
        left, singular, right = np.linalg.svd(support.T @ mounted)
        if singular[1] < MIN_POSE_SINGULAR_RATIO * singular[0] or singular[0] <= 0:
            raise ValueError(
                "Record distinct locked poses with different gravity directions"
            )
        left[:, -1] *= np.copysign(1.0, np.linalg.det(left @ right))
        alignment = left @ right
        if (
            np.max(np.linalg.norm(support @ alignment - mounted, axis=1))
            > MAX_POSE_RESIDUAL
        ):
            raise ValueError("The paired poses disagree with a locked drum")
        return cls(rotor, alignment)

    def levels(self, rotor_mg, support_mg):
        """Read signed drum position from co-timed rotor and support vectors in mg."""
        rotor = np.asarray(rotor_mg, dtype=float)
        support = np.asarray(support_mg, dtype=float)
        if rotor.shape != support.shape or rotor.ndim < 1 or rotor.shape[-1] != 3:
            raise ValueError(
                "Expected the same number of rotor and support XYZ readings"
            )
        aligned = support @ self.support_to_rotor
        center, tangent = self.rotor.center, self.rotor.tangent
        ax, ay = aligned @ center, aligned @ tangent
        bx, by = rotor @ center, rotor @ tangent
        observable = (
            np.isfinite(rotor).all(axis=-1)
            & np.isfinite(aligned).all(axis=-1)
            & (np.hypot(ax, ay) >= MIN_IN_PLANE_MG)
            & (np.hypot(bx, by) >= MIN_IN_PLANE_MG)
        )
        angle = np.arctan2(ax * by - ay * bx, ax * bx + ay * by)
        return np.where(observable, self.rotor.levels_at_angle(angle), np.nan)
