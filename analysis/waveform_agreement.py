"""Agreement metrics for two already matched, finite waveforms."""

import numpy as np


def wave_metrics(actual, estimate):
    actual_mean, estimate_mean = actual.mean(), estimate.mean()
    actual_centered = actual - actual_mean
    estimate_centered = estimate - estimate_mean
    variance = np.mean(actual_centered**2) + np.mean(estimate_centered**2)
    covariance = np.mean(actual_centered * estimate_centered)
    scale = np.std(actual) * np.std(estimate)
    error = estimate - actual
    bias = float(np.mean(error))
    concordance = variance + (actual_mean - estimate_mean) ** 2
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": bias,
        "pearson_r": float(covariance / scale) if scale > 1e-14 else np.nan,
        "ccc": float(2 * covariance / concordance) if concordance > 1e-14 else np.nan,
    }
