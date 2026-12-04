"""Geometric correction shared by live Polar tracking and archived replay."""

import numpy as np


def nuisance_direction(residual, gravity):
    """Estimate the direction associated with signed radial changes."""
    centered = residual - np.mean(residual, axis=0)
    radial = centered @ gravity
    axis = centered.T @ radial
    axis /= max(np.linalg.norm(axis), 1e-12)
    return -axis if axis @ gravity < 0 else axis


def remove_direction(xyz, axis, radius, strength):
    """Recover the gravity branch consistent with setup."""
    plane = xyz - (xyz @ axis)[..., None] * axis
    remaining = np.sqrt(np.maximum(0.0, radius**2 - (plane * plane).sum(axis=-1)))
    reconstructed = plane + remaining[..., None] * axis
    # Near tangent contact, tiny transverse errors make the recovered angle unstable.
    reliability = np.clip((remaining / radius - 0.25) / 0.25, 0, 1)
    return xyz + (strength * reliability)[..., None] * (reconstructed - xyz)
