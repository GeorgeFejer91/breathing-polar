"""Causal vibration correction shared by the H10 replay and live tracker."""

from collections import deque

import numpy as np
from polar_repeat_setup import HZ, MAX_AGE
from polar_signal_processing import ridge_coefficients

VIBRATION_HZ = 100
VIBRATION_PACKET_SAMPLES = 36
VIBRATION_CHANNEL = "polar_vibration_corrected"
LEAD_TICKS = 3
REPLAY_RECIPE = ("both", 5, 0.1)
AXIS_PAIRS = np.triu_indices(3, k=1)
NOISE_G = 0.001


def packet_spectrum(samples, hz):
    """Detrend and taper each completed native packet before its Fourier transform."""
    width = samples.shape[1]
    x = np.linspace(-1, 1, width)
    basis, _ = np.linalg.qr(np.column_stack((np.ones(width), x, x**2)))
    shifted = samples - samples[:, :1]
    residual = shifted - basis @ (basis.T @ shifted)
    taper = np.hanning(width)
    spectrum = np.fft.rfft(residual * taper[None, :, None], axis=1)
    frequencies = np.fft.rfftfreq(width, 1 / hz)
    power_scale = 2 / (width * (taper @ taper))
    return frequencies, spectrum, power_scale


def spectral_matrices(samples, hz):
    """In-band variances and cross products from each complete native packet."""
    frequencies, spectrum, power_scale = packet_spectrum(samples, hz)
    selected = spectrum[:, (frequencies >= 5) & (frequencies <= 30)]
    return power_scale * (selected.conj().transpose(0, 2, 1) @ selected).real


def describe(matrices):
    variances = np.maximum(matrices.diagonal(axis1=1, axis2=2), 0)
    power = np.log(variances + NOISE_G**2)
    left, right = AXIS_PAIRS
    coupling = matrices[:, left, right] * np.exp(
        -0.5 * (power[:, left] + power[:, right])
    )
    return np.column_stack((power, coupling))


def fit_tilt_lead(design, parent, penalty):
    """Fit 0.3 s of observed tilt advance within two completed setup breaths."""
    if (
        len(parent) != 20 * HZ
        or len(design) != len(parent)
        or not np.isfinite(design).all()
        or not np.isfinite(parent).all()
    ):
        raise ValueError(
            "Vibration setup needs two complete breaths with native packets"
        )
    predictors = design[:-LEAD_TICKS]
    residual = parent[LEAD_TICKS:] - parent[:-LEAD_TICKS]
    return np.mean(predictors, axis=0), ridge_coefficients(
        predictors, residual, penalty
    )


class VibrationCorrection:
    def __init__(self):
        self.matrices = deque(maxlen=REPLAY_RECIPE[1])
        self.latest = None
        self.received = None
        self.coefficient = None
        self.neutral = None

    def clear_packets(self):
        self.matrices.clear()
        self.latest = None
        self.received = None

    def observe(self, packet):
        if self.received is not None and packet.received_s - self.received > MAX_AGE:
            self.clear_packets()
        if packet.xyz_mg.shape != (VIBRATION_PACKET_SAMPLES, 3):
            self.clear_packets()
            return
        matrix = spectral_matrices(packet.xyz_mg[None] / 1000, VIBRATION_HZ)[0]
        self.matrices.append(matrix)
        self.received = packet.received_s
        self.latest = describe(np.mean(self.matrices, axis=0)[None])[0]

    def snapshot(self):
        return np.full(6, np.nan) if self.latest is None else self.latest

    def fit(self, features, parent):
        if self.coefficient is not None:
            raise ValueError("The vibration correction is already frozen")
        self.neutral, self.coefficient = fit_tilt_lead(
            np.asarray(features), parent, REPLAY_RECIPE[2]
        )

    def correction(self):
        if self.latest is None or self.coefficient is None:
            return np.nan
        return float((self.latest - self.neutral) @ self.coefficient)

    def parameters(self):
        return {
            "native_rate_hz": VIBRATION_HZ,
            "native_packet_samples": VIBRATION_PACKET_SAMPLES,
            "packet_history": REPLAY_RECIPE[1],
            "penalty": REPLAY_RECIPE[2],
            "setup_tilt_lead_s": LEAD_TICKS / HZ,
            "center": self.neutral.tolist(),
            "coefficients": self.coefficient.tolist(),
        }
