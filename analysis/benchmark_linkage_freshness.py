# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///

"""Test a bound on display age from a marked setup motion and the Polar clock."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from benchmark_linkage_ble import (
    captures,
    compare,
    outputs,
    score_holds,
    summarize_coverage,
)
from benchmark_linkage_packets import NS, SOURCE_HZ, depth_trials, independent_reference
from polar_packet_readout import MAX_AGE_S

MARKER_UNCERTAINTY_MS = (50, 150, 300)
ADDED_STARTUP_DELAY_S = 0.9
CLOCK_DRIFT = 0.0005
UPDATE_HZ = 50


def endpoint_age_bound(
    epoch_ns, earliest_s, confirmed_s, packet_ns, ticks, clock_drift=CLOCK_DRIFT
):
    """Upper bound given a host-time lower bound for one matched Polar endpoint."""
    delta = (np.asarray(packet_ns) - epoch_ns) / NS
    earliest = earliest_s + (1 - clock_drift) * delta
    age = ticks - earliest
    # Do not use the setup anchor until the identifying Polar packet is available.
    # An inconsistent clock or an endpoint before this anchor has no usable bound.
    return np.where((ticks >= confirmed_s) & (delta >= 0) & (age >= 0), age, np.inf)


def anchored_readouts(calibration, stamps, received, packets, clock, short):
    del calibration, packets
    latest = np.maximum(0, np.searchsorted(received, clock, side="right") - 1)
    # In this replay a setup marker identifies the first delivered endpoint.
    # Its physical host-time lower bound is supplied by the test scenario.
    host_endpoint = (stamps[0] - NS) / NS
    return {
        f"anchor {uncertainty} ms": np.where(
            endpoint_age_bound(
                stamps[0],
                host_endpoint - uncertainty / 1000,
                received[0],
                stamps[latest],
                clock,
            )
            <= MAX_AGE_S,
            short,
            np.nan,
        )
        for uncertainty in MARKER_UNCERTAINTY_MS
    }


def score_gating(traces):
    output_method = partial(
        outputs, updates=(UPDATE_HZ,), extra_readouts=anchored_readouts
    )
    samples = np.zeros(135 * SOURCE_HZ)
    result = {}
    for (delivery, mode), _, clock, output, old in output_method(
        samples, (-2, 0, 2), traces
    ):
        counts = result.setdefault(
            f"{delivery} {mode}",
            {
                "ticks": 0,
                "fresh_available": 0,
                "fresh_displayed": 0,
                "old_displayed": 0,
            },
        )
        available = np.isfinite(output)
        active = clock >= 2
        counts["ticks"] += int(active.sum())
        counts["fresh_available"] += int((active & ~old).sum())
        counts["fresh_displayed"] += int((active & available & ~old).sum())
        counts["old_displayed"] += int((active & available & old).sum())
    return result


def run(chamber, depth, transfer):
    traces, stats = captures(chamber)
    traces.pop("ideal")
    core = traces.copy()
    traces["quiet plus startup backlog"] = [
        sequence + ADDED_STARTUP_DELAY_S for sequence in traces["quiet"]
    ]
    output_method = partial(
        outputs, updates=(UPDATE_HZ,), extra_readouts=anchored_readouts
    )
    scoring = {
        "compare_method": partial(compare, traces=core, output_method=output_method),
        "summarize_method": summarize_coverage,
    }
    return {
        "start_request_checks": {
            run: row["start_request_to_first_receipt_s"] for run, row in stats.items()
        },
        "freshness": score_gating(traces),
        "box": score_holds(traces, output_method=output_method),
        "depth": depth_trials(depth, **scoring),
        "independent_reference": independent_reference(transfer, **scoring),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("chamber", type=Path)
    cli.add_argument("depth", type=Path)
    cli.add_argument("transfer", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            run(args.chamber, args.depth, args.transfer), indent=2, allow_nan=False
        )
    )
