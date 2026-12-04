# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Test trailing medians on quiet levels, comparable active breaths and paced tracking."""

import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import balanced, load_trials
from benchmark_polar_only import MAX_AGE, packet_grid, spans
from benchmark_quiet_levels import LOW, PRIMARY, TICKS, level_windows
from benchmark_rest_breaks import rest_breaks
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_repeat_setup import RepeatSetupTracker
from reconstruct_pilot_feedback import ROOT, read_recording
from scipy.optimize import linear_sum_assignment
from test_repeat_setup import gravity_fixture
from threadpoolctl import threadpool_limits

WIDTHS = (3, 5, 9)
NAMES = ("unchanged", *(f"packet{n}" for n in WIDTHS), *(f"tick{n}" for n in WIDTHS))


def causal_median(values, width, times=None):
    """Full trailing windows, with independent XYZ coordinates and fresh history after gaps."""
    values = np.asarray(values, dtype=float)
    rows = values.reshape(len(values), -1)
    result = np.full_like(rows, np.nan)
    for part in spans(np.isfinite(rows).all(axis=1)):
        indices = np.arange(part.start, part.stop)
        gaps = (
            np.flatnonzero(np.diff(times[part]) > MAX_AGE) + 1
            if times is not None
            else []
        )
        for run in np.split(indices, gaps):
            if len(run) >= width:
                windows = np.lib.stride_tricks.sliding_window_view(
                    rows[run], width, axis=0
                )
                result[run[width - 1 :]] = np.median(windows, axis=-1)
    return result.reshape(values.shape)


def filtered_readouts(packet, xyz, setup, clock, start):
    before = packet < start + 20
    frozen = RepeatSetupTracker.fit(
        packet[before],
        xyz[before],
        setup,
        clock[clock < start + 20],
        start,
        projection_matched=True,
    )
    bank = []
    for width in (1, *WIDTHS):
        values = xyz if width == 1 else causal_median(xyz, width, packet)
        grid, valid, _ = packet_grid(packet, values, clock)
        valid &= np.isfinite(grid).all(axis=1)
        tracker = copy.deepcopy(frozen)
        wave = np.full(len(clock), np.nan)
        for i in np.flatnonzero(clock >= start + 20):
            tracker.step_components(grid[i] if valid[i] else None)
            wave[i] = tracker.projection_matched_level()
        bank.append(wave)
    return np.column_stack((*bank, *(causal_median(bank[0], n) for n in WIDTHS)))


@dataclass(frozen=True)
class Observation:
    block: str
    start: float
    belt_level: float
    belt_motion: float
    motion: np.ndarray
    belt_step: float
    step: np.ndarray
    mae: np.ndarray


def observed_windows(block, start, stop, time, belt, waves, native_force, packets):
    """Only score complete 40-tick intervals within the eligible trial slice or rest."""
    relative = time - start
    windows = level_windows(
        block,
        stop - start,
        relative,
        belt,
        waves[:, 0],
        native_force - start,
        packets - start,
        TICKS,
    )
    result = []
    for w in windows:
        # Some paced score spans start late/end early. Never treat a partial bin as four seconds.
        if (
            w.start_s + 4 <= relative[0]
            or w.start_s > relative[-1]
            or (
                np.count_nonzero((relative >= w.start_s) & (relative < w.start_s + 4))
                != TICKS
            )
        ):
            continue
        take = slice(w.first, w.first + TICKS)
        x, y = waves[take], belt[take]
        if not np.isfinite(w.mae) or not np.isfinite(x).all():
            raise ValueError(
                f"Incomplete synchronized sensor coverage in {block} at {w.start_s}s"
            )
        step = np.median(x[-5:], axis=0) - np.median(x[:5], axis=0)
        belt_step = np.median(y[-5:]) - np.median(y[:5])
        result.append(
            Observation(
                block,
                w.start_s,
                w.belt_level,
                w.belt_motion,
                np.ptp(np.quantile(x, [0.05, 0.95], axis=0), axis=0),
                float(belt_step),
                step,
                np.mean(abs(x - y[:, None]), axis=0),
            )
        )
    return result


def active_pairs(quiet, candidates):
    """Match without replacement on the unfiltered Polar excursion within one wearer/direction."""
    if not quiet or not candidates:
        return []
    q = np.array([w.motion[0] for w in quiet])
    a = np.array([w.motion[0] for w in candidates])
    # Positive excursions alone admit an active-to-quiet size ratio.
    cost = np.full((len(q), len(a)), 5000.0)
    good = (a[None, :] > 0) & (q[:, None] > 0)
    ratios = np.divide(a[None, :], q[:, None], out=np.ones_like(cost), where=good)
    eligible = good & (ratios >= 0.8 - 1e-12) & (ratios <= 1.25 + 1e-12)
    cost[eligible] = abs(np.log(ratios[eligible]))
    # A dummy assignment is costlier than all in-caliper matches and cheaper than any forbidden match.
    rows, cols = linear_sum_assignment(
        np.column_stack((cost, np.full((len(q), len(q)), 1000.0)))
    )
    return [
        (quiet[i], candidates[j])
        for i, j in zip(rows, cols, strict=True)
        if j < len(a) and eligible[i, j]
    ]


def active_scores(items, direction):
    if not items:
        return {"windows": 0}
    steps = np.array([w.step for w in items])
    belt = np.array([w.belt_step for w in items])
    return {
        "windows": len(items),
        "correct_direction_fraction": np.mean(direction * steps > 0, axis=0).tolist(),
        "median_oriented_step": np.median(direction * steps, axis=0).tolist(),
        "median_gain": np.median(steps / belt[:, None], axis=0).tolist(),
        "median_absolute_step_error": np.median(
            abs(steps - belt[:, None]), axis=0
        ).tolist(),
    }


def rest_scores(rest, paced):
    quiet = [w for w in rest if w.belt_level <= LOW and w.belt_motion <= PRIMARY]
    if not quiet:
        raise ValueError("No low, quiet reference windows")
    motion = np.array([w.motion for w in quiet])
    result = {
        "rest_windows": len(rest),
        "paced_windows": len(paced),
        "quiet": {
            "windows": len(quiet),
            "polar_also_quiet": np.sum(motion <= PRIMARY, axis=0).tolist(),
            "median_motion": np.median(motion, axis=0).tolist(),
            "median_belt_motion": float(np.median([w.belt_motion for w in quiet])),
            "median_window_mae": np.median([w.mae for w in quiet], axis=0).tolist(),
        },
    }
    for sign, key in ((1, "rising"), (-1, "falling")):
        active = [w for w in rest + paced if sign * w.belt_step >= 0.20]
        pairs = active_pairs(quiet, active)
        result[key] = {
            "all_active": active_scores(active, sign),
            "matched": active_scores([a for _, a in pairs], sign),
            "pairs": [
                {
                    "quiet": [q.block, q.start],
                    "active": [a.block, a.start],
                    "raw_polar_motion_ratio": float(a.motion[0] / q.motion[0]),
                }
                for q, a in pairs
            ],
        }
    return result


def development_selection(report):
    """Frozen offline rule. All gates compare candidate values to the unchanged readout."""
    pilots = report["pilots"].values()
    r = np.array([values["r"] for values in report["paced"].values()])
    eligible = r >= r[0] - 0.02
    for direction in ("rising", "falling"):
        controls = [p[direction]["matched"] for p in pilots]
        if any(c["windows"] == 0 for c in controls):
            raise ValueError("No matched controls for the development decision")
        correct = np.mean([c["correct_direction_fraction"] for c in controls], axis=0)
        change = np.mean([c["median_oriented_step"] for c in controls], axis=0)
        eligible &= (correct >= correct[0] - 0.05) & (change >= 0.9 * change[0])
    quiet = np.array([p["quiet"]["median_motion"] for p in pilots])
    ratios = np.mean(quiet / quiet[:, [0]], axis=0)
    return {
        "eligible": [name for name, ok in zip(NAMES, eligible, strict=True) if ok],
        "quiet_width_ratio": ratios.tolist(),
        "selected": NAMES[int(np.argmin(np.where(eligible, ratios, np.inf)))],
    }


def simulated_response():
    packet, xyz, setup, clock, start, _ = gravity_fixture()
    box = filtered_readouts(packet, xyz, setup, clock, start)
    pose = xyz.copy()
    for change, angle in ((20, -0.08), (35, 0.08), (45, -0.08)):
        pose[packet >= change] = [np.sin(angle), 0, np.cos(angle)]
    steps = filtered_readouts(packet, pose, setup, clock, start)
    results = {}
    for name, w, step in zip(NAMES, box.T, steps.T, strict=True):
        high = w[(clock >= 24) & (clock < 28)]
        low = w[(clock >= 32) & (clock < 36)]
        lo = np.median(step[(clock >= 33) & (clock < 35)])
        hi = np.median(step[(clock >= 43) & (clock < 45)])
        mid = (lo + hi) / 2
        results[name] = {
            "steady_step": float(hi - lo),
            "rise_half_step_s": float(clock[(clock >= 35) & (step >= mid)][0] - 35),
            "fall_half_step_s": float(clock[(clock >= 45) & (step <= mid)][0] - 45),
            "box_late_separation": float(np.median(high[-5:]) - np.median(low[-5:])),
            "box_hold_ranges": [float(np.ptp(high)), float(np.ptp(low))],
        }
    return results


def benchmark(files, trials):
    reports = {}
    scores = {}
    by_split = {
        "development": [t for t in trials if t.repeat <= 4 and t.number <= 18],
        "evaluation": [t for t in trials if t.repeat >= 5],
    }
    for pilot, file in enumerate(files, 1):
        streams = read_recording(file.parent)
        timeline, belt = prepare_baselines(streams)
        clock = timeline.clock
        waves = filtered_readouts(
            timeline.packet,
            timeline.xyz,
            timeline.range_setup,
            clock,
            timeline.windows[0][-2],
        )
        breaks = rest_breaks(
            *streams["markers"][:2], timeline.windows, streams["stim"][0]
        )
        native = streams["Respiration"][0], timeline.packet
        bounds = {n: (a, b) for n, _, _, a, b in timeline.windows}
        for split, subset in by_split.items():
            dev = split == "development"
            periods = [(f"after_{n}", a, b) for n, a, b, _ in breaks if (n == 9) == dev]
            if not dev:
                periods.append(("final", *timeline.periods["post_baseline"]))
            rest = []
            paced = []
            for label, a, b in periods:
                take = (clock >= a) & (clock < b)
                rest.extend(
                    observed_windows(
                        label, a, b, clock[take], belt[take], waves[take], *native
                    )
                )
            take = [t for t in subset if t.pilot == pilot]
            indices = timeline.trial_indices(take)
            for trial in take:
                ix = indices[trial.number][trial.score_span]
                reference = trial.references[trial.score_span, 1]
                if not np.isfinite(waves[ix]).all():
                    raise ValueError("Incomplete reserved or development trial")
                scores[pilot, trial.number] = vernier_scores(reference, waves[ix])
                paced.extend(
                    observed_windows(
                        f"trial_{trial.number}",
                        *bounds[trial.number],
                        clock[ix],
                        reference,
                        waves[ix],
                        *native,
                    )
                )
            reports[split, pilot] = rest_scores(rest, paced)
    result = {}
    for split, subset in by_split.items():
        values = np.array([scores[t.pilot, t.number] for t in subset])
        summary = balanced(values, subset, list(range(len(subset))))
        result[split] = {
            "trials": len(subset),
            "pilots": {str(p): reports[split, p] for p in (1, 2)},
            "paced": {
                n: dict(zip(OUTCOMES, v.tolist(), strict=True))
                for n, v in zip(NAMES, summary, strict=True)
            },
        }
    result["development"]["decision"] = development_selection(result["development"])
    return {"method_order": NAMES, **result, "synthetic": simulated_response()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    files = sorted(args.data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected both pilot exports")
    with threadpool_limits(1):
        report = benchmark(files, load_trials(args.replay))
    print(json.dumps(report, indent=2, allow_nan=False))
