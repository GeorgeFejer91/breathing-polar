# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Attribute frozen Polar feedback movement in the replay's four-second quiet Vernier windows."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from benchmark_depth_sensor_range import (
    NATIVE_FEATURES,
    angular_range_degrees,
    covered_slice,
    native_motion,
)
from benchmark_paired_breaths import reserved_depth_by_pilot
from benchmark_paired_deviations import released_estimates
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_quiet_levels import LOW, PRIMARY, TICKS, level_windows
from benchmark_quiet_medians import active_pairs
from benchmark_rest_breaks import rest_breaks
from benchmark_setup_tempo import HEIGHT_METRICS
from benchmark_timing_repeatability import score_timelines
from export_control_replay import normal_center_readout
from export_replay_winners import write_json
from polar_repeat_setup import DELAYS, MAX_AGE, RepeatSetupTracker
from polar_stage_centers import PauseSetupTracker, components
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT, read_recording
from threadpoolctl import threadpool_limits

NORMAL = "control_stage_normal_center"
MATCHED = "control_projection_matched"
DIRECT = "direct tilt, fixed normal midpoint"
AXIS_PARTS = (
    "direct_tilt",
    "timing_parallel_to_static_axis",
    "timing_orthogonal_to_static_axis",
)
TIME_PARTS = ("direct_tilt", "timing_from_before_first_tick", "timing_from_this_window")


def decompose(points, history, direction, weights, gain):
    """Rotate each 2D tap parallel/perpendicular to the fitted static readout. No refit."""
    direction = np.asarray(direction)
    u = direction / np.linalg.norm(direction)
    ortho = np.column_stack((u, [-u[1], u[0]]))
    lagged = history.reshape(-1, len(DELAYS), 2) @ ortho
    taps = np.asarray(weights).reshape(len(DELAYS), 2) @ ortho
    return gain * np.column_stack(
        (points @ direction, (lagged * taps[None, :, :]).sum(axis=1))
    ), ortho


def width(values):
    return np.ptp(np.quantile(values, [0.05, 0.95], axis=0), axis=0)


def contributions(parts):
    """Signed component excursions at the full signal's interpolated P05 and P95."""
    total = parts.sum(axis=1)
    # Choose the same weighted 5th/95th percentiles as the total. If several
    # ticks share a level, average their component values before interpolation.
    _, counts = np.unique(total, return_counts=True)
    order = np.argsort(total, kind="stable")
    means = (
        np.add.reduceat(parts[order], np.r_[0, np.cumsum(counts)[:-1]], axis=0)
        / counts[:, None]
    )
    ranked = np.repeat(means, counts, axis=0)
    q = np.array([0.05, 0.95]) * (len(total) - 1)
    lo = q.astype(int)
    frac = (q - lo)[:, None]
    interp = ranked[lo] * (1 - frac) + ranked[np.ceil(q).astype(int)] * frac
    return interp[1] - interp[0]


def inherited_timing(point, history, scaled_taps):
    """Replace each still-active pre-window lagged position by the first position.

    The returned difference from the original timing term vanishes once the last
    pre-window lag leaves the filter. The unchanged current-position term belongs
    to within-window motion. This uses recorded data only.
    """
    historical_position_minus_first = (
        history.reshape(len(point), len(DELAYS), 2) + (point - point[0])[:, None, :]
    )
    predates_window = np.arange(len(point))[:, None] < np.array(DELAYS)[None, :]
    return (
        historical_position_minus_first
        * scaled_taps[None, :, :]
        * predates_window[:, :, None]
    ).sum(axis=(1, 2))


def paths(t):
    cue = t.windows[0][-2]
    args = t.packet, t.xyz, t.range_setup, t.clock
    matched = RepeatSetupTracker.fit(*args, cue, projection_matched=True)
    pause = PauseSetupTracker.fit(*args, t.periods["pre_baseline"], cue)
    p = matched.projection_matched_parameters()
    paths = {}
    for name, tracker, direction, gain, taps, center in [
        (
            MATCHED,
            matched,
            [1.0, p["sideways_weight"]],
            p["gain"],
            p["coefficients"],
            p["center"],
        ),
        (
            NORMAL,
            pause,
            pause.direction,
            pause.pause_gain,
            pause.pause_taps,
            pause.pause_center,
        ),
    ]:
        point, history = components(tracker, t.packet, t.xyz, t.clock)
        terms, basis = decompose(point, history, direction, taps, gain)
        inclination = np.degrees(
            np.arcsin(np.clip((point * tracker.scale + tracker.center) @ basis, -1, 1))
        )
        full = np.where(
            t.clock >= cue + 20, 0.5 + terms.sum(axis=1) - gain * center, np.nan
        )
        if name == NORMAL:
            full = normal_center_readout(full, t.windows, t.clock)
        paths[name] = (
            terms,
            inclination,
            full,
            point,
            history,
            np.asarray(taps).reshape(len(DELAYS), 2) * gain,
        )
    return paths


@dataclass
class Entry:
    after: object
    start: float
    motion: tuple
    step: float
    native: tuple
    quiet: bool


def direct_levels(full, terms):
    """The same frozen normal midpoint and gain, with the two timing terms removed."""
    return full - terms[:, 1:].sum(axis=1)


def direct_trace(full, terms, elapsed, released_time):
    """Remove only the lag term at the original 40 ticks. Retain the normal-midpoint offset."""
    if len(full) != TICKS or not np.isfinite(full).all():
        raise ValueError(
            "A published quiet window needs 40 finite normal-midpoint ticks"
        )
    if not np.array_equal(np.round(elapsed, 4), released_time):
        raise ValueError(
            "Direct tilt timestamps differ from the published quiet replay"
        )
    direct = direct_levels(full, terms)
    spread = float(width(direct))
    np.testing.assert_allclose(spread, width(terms[:, 0]), atol=1e-12, rtol=0)
    return {"direct": direct.round(4).tolist(), "spread": spread}


def analyze(streams, published, cols, *, with_direct=False):
    t, ref = prepare_baselines(streams)
    bank = paths(t)
    native = streams["Accelerometer"][1].reshape(-1, PACKET_SAMPLES, 3)
    np.testing.assert_allclose(
        native[:, -round(0.12 * streams["Accelerometer"][2]) :].mean(axis=1) / 1000,
        t.xyz,
        rtol=0,
        atol=1e-12,
    )
    windows = [
        (n, a, b)
        for n, a, b, _ in rest_breaks(
            *streams["markers"][:2], t.windows, streams["stim"][0]
        )
    ]
    windows.append(("final", *t.periods["post_baseline"]))
    rows = []
    candidates = []
    shown = {(w["after"], w["start_s"]): w for w in published}
    for block, start, end in windows:
        take = np.flatnonzero((t.clock >= start) & (t.clock < end))
        reference = ref[take]
        selected = level_windows(
            str(block),
            end - start,
            t.clock[take] - start,
            reference,
            bank[NORMAL][2][take],
            streams["Respiration"][0] - start,
            t.packet - start,
            TICKS,
        )
        for w in selected:
            if not np.isfinite(w.mae):
                continue
            i = take[w.first : w.first + TICKS]
            quiet = w.belt_level <= LOW and w.belt_motion <= PRIMARY
            step = float(np.median(ref[i[-5:]]) - np.median(ref[i[:5]]))
            if not quiet and abs(step) < 0.2:
                continue
            left = start + w.start_s
            sl = covered_slice(t.packet, left, left + 4, MAX_AGE)
            if sl is not None:
                # Restrict native motion to complete 36-row packets wholly inside the four seconds.
                first = np.searchsorted(
                    t.packet, left + (PACKET_SAMPLES - 1) / streams["Accelerometer"][2]
                )
                rows_mg = native[max(first, sl.start) : sl.stop]
                if len(rows_mg) < 2:
                    raise ValueError("Insufficient wholly enclosed packets")
                angular = angular_range_degrees(rows_mg.mean(axis=1))
                candidates.append(
                    Entry(
                        block,
                        w.start_s,
                        (angular,),
                        step,
                        native_motion(rows_mg),
                        quiet,
                    )
                )
            if not quiet:
                continue
            artifact = shown[block, w.start_s]
            np.testing.assert_allclose(ref[i], artifact["vernier"], atol=5.1e-5, rtol=0)
            out = {
                "after": block,
                "start_s": w.start_s,
                "reference_span": w.belt_motion,
                "methods": {},
            }
            for method, (parts, angles, full, point, history, taps) in bank.items():
                col = cols.index(method)
                np.testing.assert_allclose(
                    full[i], artifact["polar"][col], atol=5.1e-5, rtol=0
                )
                spread = width(full[i])
                np.testing.assert_allclose(
                    spread, artifact["spread"][col], atol=1e-10, rtol=0
                )
                terms = parts[i]
                if with_direct and method == NORMAL:
                    out["direct_trace"] = direct_trace(
                        full[i], terms, t.clock[i] - start - w.start_s, artifact["t"]
                    )
                credit = contributions(terms)
                np.testing.assert_allclose(credit.sum(), spread, atol=1e-12)
                inherited = inherited_timing(point[i], history[i], taps)
                timing_credit = contributions(
                    np.column_stack(
                        (terms[:, 0], inherited, terms[:, 1:].sum(axis=1) - inherited)
                    )
                )
                np.testing.assert_allclose(
                    timing_credit.sum(), spread, atol=1e-12, rtol=0
                )
                out["methods"][method] = {
                    "full": float(spread),
                    "direct": float(width(terms[:, 0])),
                    "timing": float(width(terms[:, 1:].sum(axis=1))),
                    "direct_plus_along": float(width(terms[:, :2].sum(axis=1))),
                    "credit": credit.tolist(),
                    "timing_origin": timing_credit.tolist(),
                    "inclination_span_deg": width(angles[i]).tolist(),
                }
            rows.append(out)
    if {(r["after"], r["start_s"]) for r in rows} != set(shown) or len(rows) != len(
        published
    ):
        raise ValueError(
            "Selected rest windows differ from the published four-second intervals"
        )
    quiet = [a for a in candidates if a.quiet]
    active = [a for a in candidates if not a.quiet]
    pairs = active_pairs(quiet, active)
    diagnostic = {}
    for i, key in enumerate(NATIVE_FEATURES):
        vals = np.array([[q.native[i], a.native[i]] for q, a in pairs])
        if not len(vals):
            diagnostic[key] = None
            continue
        diagnostic[key] = {
            "median_quiet_active": np.median(vals, axis=0).tolist(),
            "higher_in_quiet": int(sum(vals[:, 0] > vals[:, 1])),
            "median_quiet_minus_active": float(np.median(vals[:, 0] - vals[:, 1])),
        }
    return {
        "quiet": rows,
        "active_native": {
            "quiet": len(quiet),
            "available_active": len(active),
            "matched_pairs": len(pairs),
            "matched_rises": sum(int(a.step > 0) for q, a in pairs),
            "features": diagnostic,
            "pairs": [
                [q.after, q.start, a.after, a.start, q.motion[0], a.motion[0]]
                for q, a in pairs
            ],
        },
    }


def summarize(rows, method):
    if not rows:
        return {"windows": 0}
    v = [r["methods"][method] for r in rows]
    out = {"windows": len(rows)}
    for k in ("full", "direct", "timing", "direct_plus_along"):
        w = np.array([r[k] for r in v])
        out[k] = {"quiet": int(sum(w <= PRIMARY)), "median": float(np.median(w))}
    credit = np.array([r["credit"] for r in v])
    origin = np.array([r["timing_origin"] for r in v])
    total = np.sum([r["full"] for r in v])

    def fractions(parts, labels):
        return (
            dict(zip(labels, (parts.sum(axis=0) / total).tolist(), strict=True))
            if total
            else dict.fromkeys(labels)
        )

    out.update(
        timing_origin_fraction=fractions(origin, TIME_PARTS),
        axis_credit_fraction=fractions(credit, AXIS_PARTS),
        median_credit=dict(
            zip(AXIS_PARTS, np.median(credit, axis=0).tolist(), strict=True)
        ),
        negative_credit=dict(
            zip(AXIS_PARTS, (credit < 0).sum(axis=0).tolist(), strict=True)
        ),
        median_inclination_span_deg=dict(
            zip(
                ("parallel", "orthogonal"),
                np.median([r["inclination_span_deg"] for r in v], axis=0).tolist(),
                strict=True,
            )
        ),
    )
    return out


def score_direct(data, replay):
    """Score the exact green trace on the same eligible trials and uncued changes as its parent."""
    result, _, _ = score_direct_variants(data, replay, (NORMAL, DIRECT))
    return result


def score_direct_variants(data, replay, methods, adapt=None):
    """Reconstruct the exact direct/full pair before an optional Polar-only setup adjustment."""
    reserved = [trial for trial in load_trials(replay) if trial.repeat in (5, 6)]
    released, columns = released_estimates(replay, reserved)
    attempts = {}

    def from_timeline(t, pilot):
        parts, _, full, *_ = paths(t)[NORMAL]
        waves = {NORMAL: full, DIRECT: direct_levels(full, parts)}
        if adapt is not None:
            waves = adapt(t, pilot, waves)
        for n, ix in t.trial_indices(
            trial for trial in reserved if trial.pilot == pilot
        ).items():
            pair = {k: w[ix] for k, w in waves.items()}
            np.testing.assert_allclose(
                pair[NORMAL],
                released[pilot, n][:, columns.index(NORMAL)],
                rtol=0,
                atol=5.1e-7,
                equal_nan=True,
            )
            attempts[pilot, n] = pair
        return waves

    result = score_timelines(
        data, replay, from_timeline, methods, metrics=HEIGHT_METRICS, reserved_only=True
    )
    result["paired_depth"] = reserved_depth_by_pilot(reserved, attempts, methods)
    return result, reserved, attempts


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument(
        "--replay", type=Path, default=ROOT / "docs/replay/pilot-quiet-windows.json"
    )
    options = cli.add_mutually_exclusive_group()
    options.add_argument(
        "--score-direct",
        action="store_true",
        help="Compare the green direct trace and its full parent on reserved trials, breath pairs and uncued changes",
    )
    options.add_argument(
        "--write-direct",
        action="store_true",
        help="Write the reviewed 18 direct traces to pilot-quiet-direct.json alongside the quiet replay",
    )
    args = cli.parse_args()
    if args.score_direct:
        with threadpool_limits(1):
            print(
                json.dumps(
                    score_direct(args.data, args.replay.parent),
                    indent=2,
                    allow_nan=False,
                )
            )
        raise SystemExit(0)
    published = json.loads(args.replay.read_bytes())
    projs = {}
    folders = sorted(args.data.glob("*/metadata.json"))
    if len(folders) != 2:
        raise ValueError("Expected both original pilot exports")
    with threadpool_limits(1):
        for i, path in enumerate(folders, 1):
            projs[i] = analyze(
                read_recording(path.parent),
                [w for w in published["windows"] if w["pilot"] == i],
                published["columns"],
                with_direct=args.write_direct,
            )
    if args.write_direct:
        traces = [
            {
                "pilot": pilot,
                "after": row["after"],
                "start_s": row["start_s"],
                **row["direct_trace"],
            }
            for pilot, source in projs.items()
            for row in source["quiet"]
        ]

        def identity(row):
            return row["pilot"], row["after"], row["start_s"]

        if [identity(row) for row in traces] != [
            identity(row) for row in published["windows"]
        ] or len(traces) != 18:
            raise ValueError(
                "Direct traces must match every reviewed quiet interval in its released order"
            )
        output = args.replay.with_name("pilot-quiet-direct.json")
        write_json(output, {"method": NORMAL, "windows": traces})
        print(f"Wrote {len(traces)} derived quiet traces to {output}")
        raise SystemExit(0)
    all_windows = [w for p in projs.values() for w in p["quiet"]]
    result = {
        "units": "Output excursion is the 95th minus 5th percentile in original setup spans. Signed credits use those same full-output ranks. Native acceleration is in mg.",
        "axis_component_order": AXIS_PARTS,
        "timing_origin_order": TIME_PARTS,
        "pilots": projs,
        "summaries": {
            label: {name: summarize(rows, name) for name in (NORMAL, MATCHED)}
            for label, rows in [
                ("both", all_windows),
                *((i, p["quiet"]) for i, p in projs.items()),
            ]
        },
    }
    print(json.dumps(result, indent=2, allow_nan=False))
