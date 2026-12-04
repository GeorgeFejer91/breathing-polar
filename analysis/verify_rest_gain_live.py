# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay native pilot packets through the live rest-gain classes and verify the archived study scores."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from benchmark_marked_rest_offset import interval
from benchmark_marked_rest_offset import report as marked_report
from benchmark_paired_deviations import released_estimates
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_rest_breaks import rest_breaks
from export_control_replay import normal_center_readout
from polar_repeat_setup import HZ, MAX_AGE, unit
from polar_rest_adjustment import RestGainAdjustment
from polar_setup_tempo import normal_center_shift
from polar_stage_centers import (
    NormalCenterTracker,
    packet_static_level,
    pause_setup_readout,
)
from reconstruct_pilot_feedback import PACKET_SAMPLES, ROOT, read_recording
from threadpoolctl import threadpool_limits


def incremental_parent(timeline):
    """Consume only Polar packet means already delivered on the current inference tick."""
    t = timeline
    cue = t.windows[0][-2]
    normal = next(w for w in t.windows if w[1] == "normal")
    stop = cue + 20
    prior = t.packet < stop
    tracker = NormalCenterTracker.fit(
        t.packet[prior],
        t.xyz[prior],
        t.range_setup,
        t.clock[t.clock < stop],
        t.periods["pre_baseline"],
        cue,
    )
    pause = np.full(len(t.clock), np.nan)
    parent = np.full(len(t.clock), np.nan)
    available = np.searchsorted(t.packet, t.clock, side="right") - 1
    for k in np.flatnonzero(t.clock >= stop):
        now = t.clock[k]
        if not np.isfinite(tracker.normal_shift) and now >= normal[-1]:
            mask = (t.clock >= normal[-2]) & (t.clock < normal[-2] + 20)
            tracker.normal_shift = (
                0.0
                if normal[0] == t.windows[0][0]
                else normal_center_shift(
                    pause[mask],
                    0.25 * np.sin(0.2 * np.pi * (t.clock[mask] - normal[-2])),
                )
            )
        j = available[k]
        xyz = t.xyz[j] if j >= 0 and now - t.packet[j] <= MAX_AGE else None
        pause[k], parent[k] = tracker.step(xyz)
    return parent, tracker


def box_vectors(time, low, high, radius, factor):
    """Follow a fixed-magnitude great circle around the midpoint of two unit directions."""
    angle = np.arctan2(np.linalg.norm(np.cross(low, high)), low @ high)
    if not 0 < angle < np.pi or factor <= 0 or radius <= 0:
        raise ValueError(
            "Expected distinct nonopposing directions, positive range and radius"
        )
    fraction = np.interp(time, [0, 4, 8, 12, 16], [-1, 1, 1, -1, -1])
    phi = (fraction * angle * factor / 2)[..., None]
    return radius * (np.cos(phi) * unit(high + low) + np.sin(phi) * unit(high - low))


def box_hold(values, target, entry):
    hold = values[entry : entry + 4 * HZ + 1]
    if len(hold) != 4 * HZ + 1 or not np.isfinite(hold).all():
        raise ValueError("Need every emitted tick over the full four-second hold")
    outside = np.flatnonzero(abs(hold - target) > 0.10)
    first = 0 if not len(outside) else int(outside[-1] + 1)
    return {
        "entry": float(hold[0]),
        "settled": float(target),
        "signed_change_4s": float(hold[-1] - hold[0]),
        "absolute_change_4s": float(abs(hold[-1] - hold[0])),
        "max_from_entry": float(np.max(abs(hold - hold[0]))),
        "last_second_p95_minus_p05": float(
            np.ptp(np.quantile(hold[3 * HZ : 4 * HZ], [0.05, 0.95]))
        ),
        "within_tenth_until_end_s": first / HZ if first < len(hold) else None,
    }


def box_check(t, streams, parent_tracker, adjust, gain_start, trial):
    setup = t.xyz[(t.packet >= gain_start) & (t.packet < gain_start + 20)]
    static = packet_static_level(parent_tracker, setup)
    a, b = np.quantile(static, [0.10, 0.90])
    if not np.isfinite([a, b]).all() or a >= b:
        raise ValueError("Normal setup did not separate static packet heights")
    low, high = (
        unit(unit(setup[mask]).mean(axis=0)) for mask in (static <= a, static >= b)
    )
    radius = float(np.median(np.linalg.norm(setup, axis=1)))
    angle = float(
        np.rad2deg(np.arctan2(np.linalg.norm(np.cross(low, high)), low @ high))
    )
    start = next(w[-2] for w in t.windows if w[0] == trial.number)
    zero = int(np.searchsorted(t.clock, start))
    offsets = np.arange(-8 * HZ, 16 * HZ + 1)
    clock = t.clock[zero + offsets]
    elapsed = offsets / HZ
    available = np.searchsorted(t.packet, clock, side="right") - 1
    if np.min(available) < 0 or np.max(clock - t.packet[available]) > MAX_AGE:
        raise ValueError("Cadence template contains a gap across the synthetic box")
    stamps, _, rate = streams["Accelerometer"]
    tail = (
        stamps.reshape(-1, PACKET_SAMPLES)[available, -round(0.12 * rate) :]
        - t.clock[zero]
    )
    if start <= gain_start + 20 or radius <= 0:
        raise ValueError("The chosen cadence template must follow both calibrations")
    out = {
        "interpretation": "Simulated XYZ motion along the second normal setup's measured direction; no wearer performed a box or saw this output. All levels retain the first marked rest as both initial and recent anchor. Settled-for-command is the static level at each commanded XYZ before packet delivery, smoothing or timing correction.",
        "setup_angle_deg": angle,
        "setup_packet_count": len(setup),
        "setup_tail_counts": [int(np.sum(static <= a)), int(np.sum(static >= b))],
        "setup_packet_median_magnitude_g": radius,
        "cadence_trial": trial.number,
        "native_tail_samples": tail.shape[1],
        "gain": adjust.parameters()["gain"],
        "scales": {},
    }
    for factor in (0.5, 1.0, 2.0):
        tracker = deepcopy(parent_tracker)
        tracker.step(
            None
        )  # Discard actual breathing history before the fixed-low warm-up.
        xyz = box_vectors(tail, low, high, radius, factor).mean(axis=1)
        projected = box_vectors(elapsed, low, high, radius, factor)
        settled = packet_static_level(tracker, projected)
        wave = np.array(
            [
                adjust.levels(tracker.step(point)[1], now)[1]
                for point, now in zip(xyz, clock, strict=True)
            ]
        )
        steady = np.array(
            [adjust.levels(y, now)[1] for y, now in zip(settled, clock, strict=True)]
        )
        metrics = {"angle_deg": factor * angle}
        for label, seconds in (("high", 4), ("low", 12)):
            k = (8 + seconds) * HZ
            metrics[label] = box_hold(wave, steady[k], k)
        out["scales"][f"{factor:g}"] = metrics
        if factor == 1:
            show = elapsed >= -4
            if not np.isfinite(wave[show]).all() or not np.isfinite(steady[show]).all():
                raise ValueError("Missing plotted ticks after the fixed-low warm-up")
            out["plot_1x"] = {
                "time_s": elapsed[show].tolist(),
                "adjusted": wave[show].tolist(),
                "settled_for_command": steady[show].tolist(),
            }
    return out


def pilot_check(streams, benchmark, trials, released, column, *, include_box=False):
    t, belt = prepare_baselines(streams)
    clock = t.clock
    parent, tracker = incremental_parent(t)
    archived = normal_center_readout(
        pause_setup_readout(
            t.packet,
            t.xyz,
            t.range_setup,
            clock,
            t.periods["pre_baseline"],
            t.windows[0][-2],
        ),
        t.windows,
        clock,
    )
    np.testing.assert_allclose(parent, archived, atol=1e-10, rtol=0, equal_nan=True)
    markers, labels, _ = streams["markers"]
    labels = np.asarray(labels)
    starts, stops = [
        markers[labels == key] for key in ("baseline_start", "baseline_end")
    ]
    pretrial = {w[0]: (a, b) for w, a, b in zip(t.windows, starts, stops, strict=True)}
    original = pretrial[benchmark["anchor_before_trial"]]
    adjust = RestGainAdjustment()

    def capture(start, end):
        ix = interval(clock, start, end)
        adjust.begin_rest(start)
        adjust.finish_rest(clock[ix], parent[ix], end, stop=end)
        return int(ix.stop - ix.start)

    capture(*original)
    gain_window = next(w for w in t.windows if w[0] == benchmark["gain_setup_trial"])
    gain_start = gain_window[-2]
    if original[1] > gain_start:
        raise ValueError("Reference rest must finish before the gain setup")
    use = interval(clock, gain_start, gain_start + 20)
    adjust.fit_gain(clock[use], parent[use], gain_start)
    box = {}
    if include_box:
        (trial,) = (r for r in trials if r.condition == "normal" and r.repeat == 5)
        box["box_check"] = box_check(t, streams, tracker, adjust, gain_start, trial)
    # Score the same windows as the original benchmark. Every test uses its own
    # preceding explicit mark, even when two rests overlap different protocol phases.
    cases = []
    by_number = {row["trial"]: row for row in benchmark["paced"]}
    indices = t.trial_indices(trials)
    for trial in trials:
        ix = indices[trial.number][trial.score_span]
        truth = released[trial.pilot, trial.number][trial.score_span, column]
        np.testing.assert_allclose(parent[ix], truth, rtol=0, atol=5.1e-7)
        cases.append(
            (
                "paced",
                pretrial[trial.number],
                ix,
                trial.references[trial.score_span, 1],
                by_number[trial.number],
            )
        )
    rest_marks = {
        str(n): (a, b)
        for n, a, b, _ in rest_breaks(markers, labels, t.windows, streams["stim"][0])
    }
    rest_marks["final"] = t.periods["post_baseline"]
    for row in benchmark["uncued"]:
        a, b = rest_marks[row["after"]]
        ix = interval(clock, a + 10, b)
        cases.append(("uncued", (a, a + 10), ix, belt[ix], row))

    finished = gain_window[-1]
    results = {"paced": [], "uncued": []}
    for group, (start, end), ix, reference, row in sorted(cases, key=lambda x: x[1][0]):
        if start < finished or clock[ix][0] < end:
            raise ValueError(
                "A marked capture would use future or overlapping observations"
            )
        n = capture(start, end)
        levels = np.asarray(
            [
                adjust.levels(y, now)
                for y, now in zip(parent[ix], clock[ix], strict=True)
            ]
        )
        np.testing.assert_allclose(levels[:, 0], archived[ix], atol=1e-10, rtol=0)
        if not np.isfinite(levels).all() or len(levels) != row["ticks"]:
            raise ValueError(
                "Missing or non-finite live levels in an original scored window"
            )
        expected = benchmark["anchor"]["polar"] + benchmark["gain"] * (
            archived[ix] - row["anchor"]["polar"]
        )
        np.testing.assert_allclose(levels[:, 1], expected, atol=1e-10, rtol=0)
        error = float(np.sqrt(np.mean((levels[:, 1] - reference) ** 2)))
        np.testing.assert_allclose(
            error,
            row["methods"]["rest_offset_and_gain"]["level_rmse"],
            atol=1e-10,
            rtol=0,
        )
        results[group].append(
            {
                "ticks": len(levels),
                "capture_ticks": n,
                "max_abs_difference": float(max(abs(levels[:, 1] - expected))),
                "level_rmse": error,
            }
        )
        finished = clock[ix][-1]
    groups = {
        group: {
            "blocks": len(rows),
            "ticks": sum(r["ticks"] for r in rows),
            "capture_tick_counts": sorted({r["capture_ticks"] for r in rows}),
            "max_abs_difference": max(r["max_abs_difference"] for r in rows),
            "mean_block_rmse": float(np.mean([r["level_rmse"] for r in rows])),
        }
        for group, rows in results.items()
    }
    return {**groups, **box}


def verify(data, replay, *, include_box=False):
    marked = marked_report(data, replay)["pilots"]
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    released, columns = released_estimates(replay, trials)
    return {
        str(p): pilot_check(
            read_recording(meta.parent),
            marked[str(p)],
            [t for t in trials if t.pilot == p],
            released,
            columns.index("control_stage_normal_center"),
            include_box=include_box,
        )
        for p, meta in enumerate(sorted(data.glob("*/metadata.json")), 1)
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--box-check",
        action="store_true",
        help="Add simulated 4-4-4-4 boxes at three measured setup-range multiples",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                verify(args.data, args.replay, include_box=args.box_check),
                indent=2,
                allow_nan=False,
            )
        )
