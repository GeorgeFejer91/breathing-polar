# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "pyxdf==1.17.5"]
# ///
"""Count how many ACC samples a marked Polar setup can receive before its deadline."""

import argparse
import json
from pathlib import Path

import numpy as np
from polar_packet_readout import Packet, PacketCadence
from polar_voluntary_tracker import MIN_ANCHOR_SAMPLES
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT, read_recording

DURATIONS_S = (0.25, 0.4, 0.5, 0.6, 0.75, 1.0, 1.5)
MARK_PHASES_PER_INTERVAL = 8


def confirmed_packet_ends(ends, rate, size):
    # The archive has reconstructed receipt clocks but no original PMD endpoints.
    # Use nominal device increments while retaining the observed receipt variation.
    cadence = PacketCadence(rate)
    sample_data = np.zeros((size, 3))
    return np.array([
        cadence.check(Packet(round((index + 1) * size * 1e9 / rate), receipt, sample_data))
        == "confirmed"
        for index, receipt in enumerate(ends)
    ], dtype=bool)


def pilot_packet_clock(stamps, rate):
    bursts = (stamps - stamps[0]).reshape(-1, PACKET_SAMPLES)
    if not np.allclose(np.diff(bursts, axis=1), 1 / rate, atol=1e-6, rtol=0):
        raise ValueError("The archive lacks the expected 100 Hz Polar packet grouping")
    ends = bursts[:, -1]
    if np.any(np.diff(ends) <= 0):
        raise ValueError("Polar packet ends must increase")
    return bursts, ends, confirmed_packet_ends(ends, rate, PACKET_SAMPLES)


def sample_coverage(ends, confirmed, starts, duration, rate, size, *, discard_first):
    first = np.searchsorted(ends, starts, side="left") + int(discard_first)
    stop = np.searchsorted(ends, starts + duration, side="right")
    rows = np.zeros(len(starts), dtype=int)
    arrivals = np.zeros_like(rows)
    for offset in range(int(np.max(stop - first, initial=0))):
        indices = first + offset
        active = np.flatnonzero(indices < stop)
        visible = indices[active]
        eligible = confirmed[visible]
        count = np.clip(np.floor((ends[visible] - starts[active]) * rate + 1e-8).astype(int) + 1, 0, size)
        rows[active] += count * eligible
        arrivals[active] += (count > 0) & eligible
    return {
        "enough_samples": int(np.count_nonzero(rows >= MIN_ANCHOR_SAMPLES)),
        "minimum_samples": int(rows.min()),
        "median_samples": float(np.median(rows)),
        "at_least_two_contributing_packets": int(np.count_nonzero(arrivals >= 2)),
    }


def setup_packet_report(data):
    pilots = []
    for pilot, meta in enumerate(sorted((data / "xdf-csv").glob("*/metadata.json")), 1):
        stamps, _, rate = read_recording(meta.parent)["Accelerometer"]
        _, ends, confirmed = pilot_packet_clock(stamps, rate)
        phases = (np.arange(MARK_PHASES_PER_INTERVAL) + 0.5) / MARK_PHASES_PER_INTERVAL
        starts = (ends[1:-1, None] + np.diff(ends)[1:, None] * phases).ravel()
        starts = starts[starts + max(DURATIONS_S) <= ends[-1]]
        pilots.append({
            "pilot": pilot,
            "tested_start_phases": len(starts),
            "packets": len(ends),
            "confirmed_packets": int(confirmed.sum()),
            "packet_interval_95th_percentile_s": float(np.quantile(np.diff(ends), 0.95)),
            "durations": {
                str(duration): {
                    policy: sample_coverage(
                        ends, confirmed, starts, duration, rate, PACKET_SAMPLES, discard_first=discard
                    )
                    for policy, discard in (("discard_first", True), ("retain_cadence", False))
                }
                for duration in DURATIONS_S
            },
        })
    if len(pilots) != 2:
        raise ValueError("Expected both archived pilot exports")
    return {"minimum_anchor_samples": MIN_ANCHOR_SAMPLES, "pilots": pilots}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    print(json.dumps(setup_packet_report(cli.parse_args().data), indent=2, allow_nan=False))
