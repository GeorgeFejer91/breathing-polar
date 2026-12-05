"""Causal rate-independent model of motion partially absorbed by a linkage."""

import numpy as np


def play_readout(values, width, direct):
    """Keep a fraction of each movement and bound the remembered level."""
    if not (np.isfinite(width) and width >= 0 and 0 < direct <= 1):
        raise ValueError(
            "Require finite nonnegative width and a direct fraction in (0,1]"
        )
    out = np.full(len(values), np.nan)
    last = None
    for i, x in enumerate(values):
        if not np.isfinite(x):
            last = None
            continue
        last = x if last is None else min(x + width, max(x - width, last))
        out[i] = direct * x + (1 - direct) * last
    return out


def inverse_play_readout(measured, width, direct):
    """Invert direct × height + (1 − direct) × play(height) on each available run."""
    measured = np.asarray(measured, dtype=float)
    # In measurement units the remembered level is still a play operator,
    # with a radius scaled by the direct fraction of the forward response.
    reversed_step = play_readout(measured, direct * width, direct)
    return measured + (measured - reversed_step) / direct
