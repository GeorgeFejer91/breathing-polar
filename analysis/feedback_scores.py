"""Shared target and Vernier waveform agreement on the 10 Hz inference clock."""

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from polar_signal_processing import HZ


TARGET_BPM = 6
MIN_SECONDS = 30
PHASE_EDGE = 4 * HZ
PHASE_PAD = 8 * HZ
PHASE_BAND = (0.04, 0.45)
PHASE_FILTER = butter(2, PHASE_BAND, btype="bandpass", fs=HZ, output="sos")


def score_block(values, target_bpm, *, vernier=True):
    """Columns are target, Vernier reference, then signed candidates on a common 10 Hz grid."""
    centered = values - values.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    unit = np.divide(centered, norms, out=np.full_like(centered, np.nan), where=norms > 1e-10)
    padded = np.pad(centered, ((PHASE_PAD, PHASE_PAD), (0, 0)), mode="reflect")
    analytic = hilbert(sosfiltfilt(PHASE_FILTER, padded, axis=0), axis=0)
    edge = PHASE_PAD + PHASE_EDGE
    angles = np.angle(analytic[edge:-edge])
    clock = np.arange(len(angles)) / HZ
    clock -= clock.mean()
    rate = (clock @ np.unwrap(angles, axis=0)) / (clock @ clock) * (60 / (2 * np.pi))

    def locking(reference):
        result = np.abs(np.exp(1j * (angles[:, 1:] - angles[:, reference, None])).mean(axis=0))
        return np.where((norms[1:] > 1e-10) & (norms[reference] > 1e-10), result, np.nan)

    target = (unit[:, 0] @ unit[:, 1:], locking(0), np.abs(rate[1:] - target_bpm))
    if not vernier:
        return target
    return (*target, unit[:, 1] @ unit[:, 1:], locking(1), np.abs(rate[1:] - rate[1]))
