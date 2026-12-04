"""Fit a fixed projection that limits the worst calibrated posture error."""

import numpy as np
from scipy.optimize import LinearConstraint, minimize


def minimax_weights(breath_change, lean_changes, max_noise_gain):
    """Keep unit response to the setup breath and limit Euclidean weight gain."""
    breath_change = np.asarray(breath_change, dtype=float)
    lean_changes = np.asarray(lean_changes, dtype=float)
    span = np.linalg.norm(breath_change)
    if (
        breath_change.ndim != 1
        or lean_changes.ndim != 2
        or lean_changes.shape[1] != len(breath_change)
        or not len(lean_changes)
        or not np.isfinite(span)
        or span <= 0
        or not np.isfinite(lean_changes).all()
    ):
        raise ValueError(
            "The projection needs finite posture data and a nonzero breath change"
        )
    if not np.isfinite(max_noise_gain) or max_noise_gain <= 1:
        raise ValueError("The weight gain bound must be above one")
    axis = breath_change / span
    motion = lean_changes / span
    # Scale the variables so the direct projection has unit norm.
    peak_error = np.max(np.abs(motion @ axis))
    error_limit = np.column_stack((np.r_[motion, -motion], -np.ones(2 * len(motion))))
    fitted = minimize(
        lambda value: value[-1],
        np.r_[axis, peak_error],
        jac=lambda _: np.r_[np.zeros(len(axis)), 1.0],
        method="SLSQP",
        constraints=[
            LinearConstraint(np.r_[axis, 0.0][None], 1, 1),
            LinearConstraint(error_limit, -np.inf, 0),
            {
                "type": "ineq",
                "fun": lambda value: max_noise_gain**2 - value[:-1] @ value[:-1],
                "jac": lambda value: np.r_[-2 * value[:-1], 0.0],
            },
        ],
        options={"ftol": 1e-10},
    )
    weight = fitted.x[:-1]
    if (
        not fitted.success
        or not np.isfinite(fitted.x).all()
        or abs(axis @ weight - 1) > 1e-8
        or np.linalg.norm(weight) > max_noise_gain + 1e-8
        or np.max(np.abs(motion @ weight)) > fitted.x[-1] + 1e-8
    ):
        raise ValueError(f"Unable to fit posture projection: {fitted.message}")
    return weight / (weight @ breath_change)
