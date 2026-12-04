# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Best possible steadiness within the live packet band over each measured quiet window."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import prepare_baselines
from benchmark_quiet_levels import LOW, PRIMARY, TICKS, level_windows
from benchmark_rest_breaks import rest_breaks
from export_control_replay import normal_center_readout, static_packet_readout
from export_replay_winners import write_json
from polar_stage_centers import (
    HOLD_RADIUS,
    PauseSetupTracker,
    components,
    limit_timing_to_packet,
)
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits


def quantile_width(values, axis=None):
    low, high = np.quantile(values, (0.05, 0.95), axis=axis, method="linear")
    return high - low


def minimum_width_trace(lo, hi):
    """Find the narrowest middle-90% spread with one admissible interval per tick."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if (
        lo.shape != (TICKS,)
        or hi.shape != lo.shape
        or not np.isfinite([lo, hi]).all()
        or np.any(lo > hi)
    ):
        raise ValueError("Expected 40 finite and ordered interval endpoints")
    # For any feasible trace, choose a center between its two inner percentile
    # ranks. Its lower ranks can only rise when clamped toward the center,
    # and its upper ranks can only fall. Between endpoints, the width is linear.
    centers = np.unique(np.r_[lo, hi])
    candidates = np.clip(centers[:, None], lo, hi)
    i = np.argmin(quantile_width(candidates, axis=1))
    return candidates[i], float(centers[i])


def band_limits(static, entry, radius=HOLD_RADIUS):
    """Return exact minima and a witness attaining the interpolated P95−P05 minimum.

    Sorting preserves coordinatewise order: each ranked feasible level lies in
    the band of the corresponding ranked static level. Choose c between the two
    inner percentile ranks of any feasible solution. Clamping c to each band's
    endpoints raises or preserves its two low ranks and lowers or preserves its
    two high ranks. Thus some optimal trace has this form. Its quantile width is
    piecewise linear in c, changing slope only at band endpoints.
    """
    static = np.asarray(static, dtype=float)
    if static.shape != (TICKS,) or not np.isfinite(static).all():
        raise ValueError("Expected 40 finite static levels")
    if not np.isfinite(radius) or radius < 0 or not np.isfinite(entry):
        raise ValueError("Expected a finite entry and nonnegative radius")
    lo, hi = static - radius, static + radius
    if not lo[0] - 1e-12 <= entry <= hi[0] + 1e-12:
        raise ValueError("The fixed entry must be admissible on the first tick")
    witness, center = minimum_width_trace(lo, hi)
    return (
        {
            "p95_minus_p05": float(quantile_width(witness)),
            "range": float(max(0.0, lo.max() - hi.min())),
            "max_from_entry": float(np.max(abs(np.clip(entry, lo, hi) - entry))),
        },
        witness,
        center,
    )


def excursions(x):
    return {
        "p95_minus_p05": float(quantile_width(x)),
        "range": float(np.ptp(x)),
        "max_from_entry": float(np.max(abs(x - x[0]))),
    }


def analyze_pilot(streams, pilot, released, columns, *, for_replay=False):
    tl, belt = prepare_baselines(streams)
    stage_inputs = (
        tl.packet,
        tl.xyz,
        tl.range_setup,
        tl.clock,
        tl.periods["pre_baseline"],
        tl.windows[0][-2],
    )
    model = PauseSetupTracker.fit(*stage_inputs)
    points, history = components(model, tl.packet, tl.xyz, tl.clock)
    direct = 0.5 + model.pause_gain * (points @ model.direction - model.pause_center)
    pause = direct + model.pause_gain * (history @ model.pause_taps)
    parent = normal_center_readout(pause, tl.windows, tl.clock)
    static = static_packet_readout(stage_inputs, pause, parent)
    bounded = limit_timing_to_packet(parent, static)
    waves = {
        "packet_static": static,
        "normal_parent": parent,
        "smoothed_direct": direct + (parent - pause),
        "hold_stable": bounded,
    }
    periods = [
        (n, a, b)
        for n, a, b, _ in rest_breaks(
            *streams["markers"][:2], tl.windows, streams["stim"][0]
        )
    ]
    periods.append(("final", *tl.periods["post_baseline"]))
    expected = {(w["after"], w["start_s"]): w for w in released if w["pilot"] == pilot}
    rows = []
    for block, start, end in periods:
        take = np.flatnonzero((tl.clock >= start) & (tl.clock < end))
        time = tl.clock[take] - start
        windows = level_windows(
            str(block),
            end - start,
            time,
            belt[take],
            bounded[take],
            streams["Respiration"][0] - start,
            tl.packet - start,
            TICKS,
        )
        for w in windows:
            if not (w.belt_level <= LOW and w.belt_motion <= PRIMARY):
                continue
            i = take[w.first : w.first + TICKS]
            asset = expected.pop((block, w.start_s))
            if not np.isfinite(w.mae):
                raise ValueError("A published window lacks native coverage")
            np.testing.assert_array_equal(
                np.round(tl.clock[i] - start - w.start_s, 4), asset["t"]
            )
            np.testing.assert_allclose(belt[i], asset["vernier"], rtol=0, atol=5.1e-5)
            for wave, column in (
                (parent, "control_stage_normal_center"),
                (bounded, "control_hold_stable"),
            ):
                np.testing.assert_allclose(
                    wave[i], asset["polar"][columns.index(column)], rtol=0, atol=5.1e-5
                )
            minima, _, center = band_limits(static[i], bounded[i[0]])
            identity = {"pilot": pilot, "after": block, "start_s": w.start_s}
            if for_replay:
                # Only plot vertices are rounded. All minima and the witness center
                # come from the full-precision samples on the verified replay clock.
                rows.append(
                    {
                        **identity,
                        "static": static[i].round(6).tolist(),
                        "min_spread": minima["p95_minus_p05"],
                        "min_range": minima["range"],
                        "min_from_entry": minima["max_from_entry"],
                        "witness_center": center,
                    }
                )
                continue
            scores = {name: excursions(wave[i]) for name, wave in waves.items()}
            scores["band_minimum"] = minima
            rows.append(
                {
                    **identity,
                    "direct_within_band_on_all_ticks": bool(
                        np.max(abs(waves["smoothed_direct"][i] - static[i]))
                        <= HOLD_RADIUS + 1e-12
                    ),
                    "quantile_witness_center": center,
                    "scores": scores,
                }
            )
    if expected:
        raise ValueError("Missing published quiet windows")
    return rows


def summary(rows):
    def quiet(value):
        return value <= PRIMARY + 1e-12

    result = {"windows": len(rows), "methods": {}}
    for name in rows[0]["scores"]:
        method = {}
        for metric in rows[0]["scores"][name]:
            values = [r["scores"][name][metric] for r in rows]
            method[metric] = {
                "within_010": sum(quiet(v) for v in values),
                "median": float(np.median(values)),
            }
        result["methods"][name] = method
    result["quiet_feasible_but_missed"] = [
        [r["pilot"], r["after"], r["start_s"]]
        for r in rows
        if quiet(r["scores"]["band_minimum"]["p95_minus_p05"])
        and not quiet(r["scores"]["hold_stable"]["p95_minus_p05"])
    ]
    return result


def report(data, replay, *, for_replay=False):
    asset = json.loads(replay.read_bytes())
    rows = []
    for p, path in enumerate(sorted(data.glob("*/metadata.json")), 1):
        rows.extend(
            analyze_pilot(
                read_recording(path.parent),
                p,
                asset["windows"],
                asset["columns"],
                for_replay=for_replay,
            )
        )

    def keys(windows):
        return [(w["pilot"], w["after"], w["start_s"]) for w in windows]

    if not rows or keys(rows) != keys(asset["windows"]):
        raise ValueError("Expected all quiet intervals in their original replay order")
    if for_replay:
        return {"radius": HOLD_RADIUS, "windows": rows}
    by_pilot = {str(p): summary([r for r in rows if r["pilot"] == p]) for p in (1, 2)}
    return {
        "radius": HOLD_RADIUS,
        "quiet_threshold": PRIMARY,
        "interpretation": (
            "Each band minimum can use the entire four-second window. The percentile and range minima "
            "have a free starting height. Only max_from_entry fixes the first hold-stable sample. "
            "For observed traces max_from_entry uses that trace's own first sample. All heights are setup spans."
        ),
        "both": summary(rows),
        "pilots": by_pilot,
        "windows": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument(
        "--replay", type=Path, default=ROOT / "docs/replay/pilot-quiet-windows.json"
    )
    cli.add_argument(
        "--write-replay",
        action="store_true",
        help="write the derived packet-band traces beside the quiet replay",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        result = report(args.data, args.replay, for_replay=args.write_replay)
    if args.write_replay:
        output = args.replay.with_name("pilot-quiet-packet-band.json")
        write_json(output, result)
        print(f"Wrote {len(result['windows'])} packet bands to {output}")
    else:
        print(json.dumps(result, allow_nan=False, indent=2))
