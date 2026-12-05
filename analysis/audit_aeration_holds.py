# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1"]
# ///
"""Compare quiet measured airflow with thoracic aeration during deliberate holds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

COHORT = range(1, 21)
FLOW_LIMITS = (0.20, 0.25, 0.30)
COLUMNS = ("PSD Time [s]", "PSD Flow [L/s]", "EIT Time [s]", "EIT Global Aeration")


def flow_blocks(time, flow):
    """Reduce the first no-support block without using the aeration trace."""
    valid = (time > 0) & (time < 60) & np.isfinite(flow)
    if np.any(np.diff(time[valid]) < 0):
        raise ValueError("Airflow clock runs backwards")
    observed, first = np.unique(time[valid], return_index=True)
    edges = np.arange(2, 60.5, 0.5)
    cuts = np.searchsorted(observed, edges)
    speed = np.abs(flow[valid][first])
    return edges, np.array(
        [
            np.median(speed[left:right]) if right - left >= 40 else np.nan
            for left, right in zip(cuts[:-1], cuts[1:], strict=True)
        ]
    )


def aeration_window(time, aeration, start):
    cuts = np.searchsorted(time, [start, start + 1, start + 3, start + 4])
    left, first_second, last_second, right = cuts
    if right - left < 195 or first_second - left < 47 or right - last_second < 47:
        return None
    if np.max(np.diff(time[left:right])) > 0.05:
        return None
    values = aeration[left:right]
    return (
        float(np.ptp(np.quantile(values, (0.05, 0.95)))),
        float(
            np.median(aeration[last_second:right])
            - np.median(aeration[left:first_second])
        ),
    )


def score_recording(flow_time, flow, aeration_time, aeration, flow_limit):
    edges, speed = flow_blocks(flow_time, flow)
    quiet = speed <= flow_limit
    transitions = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    valid = (aeration_time > 0) & (aeration_time < 60) & np.isfinite(aeration)
    aeration_time, aeration = aeration_time[valid], aeration[valid]
    if np.any(np.diff(aeration_time) <= 0):
        raise ValueError("Aeration clock is not strictly increasing")

    block = np.searchsorted(edges, aeration_time, side="right") - 1
    moving = (aeration_time >= edges[0]) & (speed[block] > flow_limit)
    if np.count_nonzero(moving) < 500:
        return []
    span = float(np.ptp(np.quantile(aeration[moving], (0.05, 0.95))))
    if span <= 0:
        return []

    holds = []
    for left, right in transitions.reshape(-1, 2):
        start, end = edges[[left, right]]
        if left == 0 or right == len(quiet) or not 6 <= end - start <= 16:
            continue
        if not (speed[left - 1] > flow_limit and speed[right] > flow_limit):
            continue
        center = (start + end) / 2
        measurements = [
            aeration_window(aeration_time, aeration, center - 2 + offset)
            for offset in (-0.5, 0, 0.5)
        ]
        if any(measurement is None for measurement in measurements):
            continue
        value_range, drift = measurements[1]
        holds.append(
            {
                "quiet_start_s": float(start),
                "quiet_end_s": float(end),
                "aeration_range_spans": value_range / span,
                "signed_drift_spans": drift / span,
                "minimum_range_over_offsets_spans": min(m[0] for m in measurements)
                / span,
            }
        )
    return holds


def audit(directory):
    manifest = {
        Path(name).name: digest
        for digest, name in (
            line.split(maxsplit=1)
            for line in (directory / "SHA256SUMS.txt").read_text().splitlines()
        )
        if name.startswith("Processed_Dataset/") and name.endswith("_PEEP_BH.csv")
    }
    results = {str(limit): [] for limit in FLOW_LIMITS}
    for subject in COHORT:
        name = f"ProcessedData_Subject{subject:02d}_PEEP_BH.csv"
        with (directory / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != manifest.get(name):
                raise ValueError(f"{name} does not match the release SHA-256 manifest")
            source.seek(0)
            data = (
                pd.read_csv(source, usecols=list(COLUMNS))[list(COLUMNS)].to_numpy().T
            )
        for limit in FLOW_LIMITS:
            holds = score_recording(*data, flow_limit=limit)
            results[str(limit)].append({"subject": subject, "holds": holds})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
