"""Causal local-level estimate with a fixed center and noise-dependent trust."""

import numpy as np
from polar_signal_processing import HZ

LEVEL_NOISE = 0.08
VELOCITY_SECONDS = 0.35


def packet_jitter(packets):
    """Measure XYZ scatter around a straight line in each packet's latest 120 ms."""
    tail = packets[:, -12:]
    frame = np.arange(tail.shape[1], dtype=float)
    frame -= frame.mean()
    centered = tail - tail.mean(axis=1, keepdims=True)
    slope = np.sum(centered * frame[None, :, None], axis=1) / (frame @ frame)
    residual = centered - slope[:, None] * frame[None, :, None]
    return np.sqrt(np.mean(np.sum(residual**2, axis=2), axis=1))


def level_variance(jitter, setup_jitter):
    """Bound the observation weight without bounding the output height."""
    ratio = jitter / max(setup_jitter, 1.0)  # Jitter is measured in mg.
    return LEVEL_NOISE**2 * np.minimum(16.0, (1.0 + ratio**2) / 2.0)


def level_filter(measurements, variance, acceleration_sd):
    """Track height and local speed at 10 Hz. Missing input ends the current run."""
    values, variances = np.broadcast_arrays(measurements, variance)
    result = np.full(values.shape, np.nan)
    dt = 1 / HZ
    rho = np.exp(-dt / VELOCITY_SECONDS)
    move = VELOCITY_SECONDS * (1 - rho)
    process_width = acceleration_sd * np.array([dt**2 / 2, dt])
    q00, q01, q11 = process_width[0] ** 2, np.prod(process_width), process_width[1] ** 2
    started = False
    for i, (height, noise) in enumerate(zip(values, variances, strict=True)):
        if not (np.isfinite(height) and np.isfinite(noise)) or noise <= 0:
            started = False
            continue
        if not started:
            level, velocity = height, 0.0
            p00, p01, p11 = noise, 0.0, acceleration_sd**2
            started = True
        else:
            level += move * velocity
            velocity *= rho
            p00, p01, p11 = (
                p00 + 2 * move * p01 + move**2 * p11 + q00,
                rho * (p01 + move * p11) + q01,
                rho**2 * p11 + q11,
            )
            k0, k1 = p00 / (p00 + noise), p01 / (p00 + noise)
            residual = height - level
            level += k0 * residual
            velocity += k1 * residual
            p00, p01, p11 = noise * k0, noise * k1, p11 - k1 * p01
        result[i] = level
    return result
