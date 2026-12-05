"""Causal signal operations on the reconstructed Polar packet timeline."""

import numpy as np
from scipy.signal import butter, lfilter, sosfilt, sosfilt_zi


HZ = 10


def ridge_coefficients(design, residual, penalty):
    """Estimate a correction on setup only. Center for fitting, then omit the intercept."""
    x = design - np.mean(design, axis=0)
    y = residual - np.mean(residual)
    scale = np.maximum(1e-10, np.sqrt(np.mean(x**2, axis=0)))
    x /= scale
    ridge = penalty * len(x) * np.eye(x.shape[1])
    return np.linalg.solve(x.T @ x + ridge, x.T @ y) / scale


def trailing_mean(values, count):
    prefix = np.concatenate((np.zeros_like(values[:1]), values.cumsum(axis=0)))
    stop = np.arange(1, len(values) + 1)
    start = np.maximum(0, stop - count)
    width = (stop - start).reshape((-1,) + (1,) * (values.ndim - 1))
    return (prefix[stop] - prefix[start]) / width


def ema(values, seconds):
    alpha = -np.expm1(-1 / (seconds * HZ))
    return values[0] + lfilter([alpha], [1, alpha - 1], values - values[0], axis=0)


def band(values, low, high):
    cutoff = (low, high) if low else high
    sos = butter(2, cutoff, btype="bandpass" if low else "lowpass", fs=HZ, output="sos")
    if values.ndim == 1:
        state = sosfilt_zi(sos) * values[0]
    else:
        state = sosfilt_zi(sos)[:, :, None] * values[0]
    result, _ = sosfilt(sos, values, axis=0, zi=state)
    return result


def taps(values, delays):
    index = np.arange(len(values))
    return np.column_stack([values[np.maximum(index - delay, 0)] for delay in delays])


def rolling_projection(values, anchor, count):
    mean = trailing_mean(values, count)
    products = values[:, :, None] * values[:, None, :]
    covariance = trailing_mean(products, count) - mean[:, :, None] * mean[:, None, :]
    # Updating once per second preserves causality and avoids tracking packet jitter.
    _, directions = np.linalg.eigh(covariance[::HZ])
    principal = directions[:, :, -1]
    signed = np.where((principal @ anchor)[:, None] < 0, -principal, principal)
    blended = signed + anchor
    blended /= np.linalg.norm(blended, axis=1, keepdims=True)
    return np.sum(values * blended[np.arange(len(values)) // HZ], axis=1)


def recursive_tangent_projection(orientation, anchor, gravity_seconds, covariance_seconds):
    gravity = ema(orientation, gravity_seconds)
    gravity /= np.maximum(np.linalg.norm(gravity, axis=1, keepdims=True), 1e-12)
    radial = np.sum(orientation * gravity, axis=1, keepdims=True)
    tangent = orientation - radial * gravity
    covariance = ema(tangent[:, :, None] * tangent[:, None, :], covariance_seconds)
    dominant_value, directions = np.linalg.eigh(covariance[::HZ])
    # Shrink toward the calibration axis when the breathing plane is uncertain.
    principal = directions[:, :, -1]
    agreement = principal @ anchor
    strength = np.abs(agreement) * (dominant_value[:, -1] - dominant_value[:, -2])
    strength /= np.maximum(dominant_value[:, -1], 1e-12)
    blended = anchor + (np.sign(agreement) * strength)[:, None] * principal
    blended /= np.linalg.norm(blended, axis=1, keepdims=True)
    return np.sum(tangent * blended[np.arange(len(tangent)) // HZ], axis=1)


def demodulate(values, frequencies, seconds):
    angle = (2 * np.pi / HZ) * np.arange(len(values))[:, None] * np.asarray(frequencies)
    carriers = np.exp(1j * angle)
    baseband = ema((values - values[0])[:, None] * carriers.conj(), seconds)
    # Pick the most sustained current carrier from past-only envelope power.
    best = np.argmax(ema(np.abs(baseband) ** 2, 2 * seconds), axis=1)
    return 2 * (baseband * carriers).real[np.arange(len(values)), best]


def calibrate(values, reference, calibration, mode):
    signal = values[calibration]
    target = reference[calibration]
    covariance = (signal - signal.mean()) @ (target - target.mean())
    variance = np.sum((signal - signal.mean()) ** 2)
    if variance <= 1e-15:
        return np.full(len(values), target.mean())
    if mode == "ols":
        return target.mean() + (covariance / variance) * (values - signal.mean())
    lo, hi = np.quantile(signal, (0.05, 0.95))
    scale = max(hi - lo, np.sqrt(variance / len(signal)), 1e-12)
    polarity = -1 if covariance < 0 else 1
    return 0.5 + polarity * (values - (lo + hi) / 2) / (1.4 * scale)


def direction(wave, delay):
    difference = wave - taps(wave, (delay,))[:, 0]
    return np.where(difference > 0, 0, np.where(difference < 0, 1, -1))


def binary_metrics(actual, predicted):
    values = np.bincount(3 * actual + np.where(predicted < 0, 2, predicted), minlength=6).reshape(2, 3)
    correct = np.array([values[0, 0], values[1, 1]])
    support = values.sum(axis=1)
    denominator = support + values.sum(axis=0)[:2]
    f1 = np.divide(2 * correct, denominator, out=np.zeros(2), where=denominator > 0)
    recall = np.divide(correct, support, out=np.zeros(2), where=support > 0)
    return {"macro_f1": float(f1[support > 0].mean()),
            "balanced_accuracy": float(recall[support > 0].mean()),
            "coverage": float((predicted >= 0).mean())}
