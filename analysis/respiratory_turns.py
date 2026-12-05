"""Match measured breath landmarks on a shared clock."""

import numpy as np


def ordered_pairs(reference, output, time, tolerance_s, *, output_time=None):
    """Maximize one-to-one matches then minimize their summed absolute time errors."""
    if output_time is None:
        output_time = time
    n, m = len(reference), len(output)
    count = np.zeros((n + 1, m + 1), dtype=int)
    error = np.zeros_like(count, dtype=float)
    step = np.zeros_like(count)
    for i, a in enumerate(reference, 1):
        for j, b in enumerate(output, 1):
            choices = [
                (count[i - 1, j], -error[i - 1, j], 1),
                (count[i, j - 1], -error[i, j - 1], 2),
            ]
            delta = round(abs(time[a] - output_time[b]), 9)
            if delta <= tolerance_s:
                choices.append(
                    (count[i - 1, j - 1] + 1, -error[i - 1, j - 1] - delta, 3)
                )
            count[i, j], neg_error, step[i, j] = max(choices)
            error[i, j] = -neg_error
    result = {}
    i, j = n, m
    while i and j:
        kind = step[i, j]
        if kind == 3:
            result[reference[i - 1]] = output[j - 1]
        i -= kind != 2
        j -= kind != 1
    return result
