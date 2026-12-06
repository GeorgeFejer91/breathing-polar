# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare causal speed-adaptive smoothers before promoting any change to live feedback."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from benchmark_marked_rest_offset import anchor_level, interval
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import packet_grid, spans
from benchmark_quiet_levels import LOW, PRIMARY, TICKS, level_windows
from benchmark_rest_breaks import rest_breaks
from benchmark_uncued_breaths import score as score_breaths
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from numpy.lib.stride_tricks import sliding_window_view
from polar_repeat_setup import HZ, MAX_AGE
from polar_stage_centers import packet_static_level
from reconstruct_pilot_feedback import ROOT, read_recording
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits
from verify_rest_gain_live import box_hold, incremental_parent

BASE = "live rest + gain"
DIRECT = "latest packet tilt"
RISE, FALL = "depth_ratio_at_vernier_turns", "return_ratio_at_vernier_turns"
METRICS = (
    "r",
    "plv",
    RISE,
    FALL,
    "level_rmse",
    "upper_mae_at_vernier_peak",
    "lower_mae_at_vernier_trough",
)
CUTOFFS = (0.12, 0.25, 0.5, 1.0)
SPEED_GAINS = (0, 0.5, 2, 8)
SETTINGS = list(product(("feedback", "tilt", "coherent tilt"), CUTOFFS, SPEED_GAINS))
SETTINGS = [s for s in SETTINGS if s[0] != "coherent tilt" or s[2] > 0]
NAMES = (
    BASE,
    DIRECT,
    *(f"{source} {cutoff:g} Hz β{beta:g}" for source, cutoff, beta in SETTINGS),
)
OFFLINE_NAMES = tuple(f"zero-phase feedback {cutoff:g} Hz" for cutoff in CUTOFFS)


def trailing_median(values, points):
    output = np.full_like(values, np.nan)
    for section in spans(np.isfinite(values)):
        history = np.pad(values[section], (points - 1, 0), mode="edge")
        output[section] = np.median(sliding_window_view(history, points), axis=1)
    return output


def filter_bank(parent, direct):
    """Filter measured levels only. Every update is a convex step toward its current input."""
    pairs = np.column_stack((parent, direct))
    result = np.full((len(parent), len(NAMES)), np.nan)
    result[:, :2] = pairs
    sources = np.array([source != "feedback" for source, _, _ in SETTINGS], dtype=int)
    coherent = np.array([source == "coherent tilt" for source, _, _ in SETTINGS])
    cutoff, beta = np.array([(cut, b) for _, cut, b in SETTINGS]).T
    speed_alpha = 2 * np.pi / (HZ + 2 * np.pi)  # 1 Hz derivative smoothing.
    state = None
    for i, pair in enumerate(pairs):
        if not np.isfinite(pair).all():
            state = None
            continue
        x = pair[sources]
        if state is not None:
            previous, level, speed, movement = state
            increment = HZ * (x - previous)
            speed += speed_alpha * (increment - speed)
            movement += speed_alpha * (np.abs(increment) - movement)
            # A large derivative with repeated reversals raises the cutoff less.
            consistency = np.divide(
                abs(speed), movement, out=np.zeros_like(speed), where=movement > 0
            )
            frequency = cutoff + beta * abs(speed) * np.where(
                coherent, consistency, 1.0
            )
            omega = 2 * np.pi * frequency
            level += (omega / (HZ + omega)) * (x - level)
        else:
            level = x.copy()
            speed, movement = np.zeros_like(x), np.zeros_like(x)
        result[i, 2:] = level
        state = x, level, speed, movement
    return result


def zero_phase_diagnostic(parent):
    """Hindsight diagnostic. These filters use future observations."""
    filtered = np.full((len(parent), len(CUTOFFS)), np.nan)
    for j, cutoff in enumerate(CUTOFFS):
        coeff = butter(2, cutoff, fs=HZ, output="sos")
        for section in spans(np.isfinite(parent)):
            if section.stop - section.start > 9:
                filtered[section, j] = sosfiltfilt(coeff, parent[section])
    return filtered


def smoothed_levels(streams, timeline, parent, tracker, settings):
    latest, fresh, _ = packet_grid(
        timeline.packet, timeline.xyz, timeline.clock, max_age=MAX_AGE
    )
    direct = np.where(
        fresh & np.isfinite(parent), packet_static_level(tracker, latest), np.nan
    )
    gain = settings["gain"]
    # Apply the positive gain before filtering so speed cutoffs use feedback units.
    # Rest offsets below are constant per block and commute with these filters.
    return np.column_stack(
        (
            filter_bank(gain * parent, gain * direct),
            zero_phase_diagnostic(gain * parent),
        )
    )


def marked_rest_anchors(streams, timeline, parent, gain_end):
    marks, labels, _ = streams["markers"]
    labels = np.asarray(labels)
    starts, stops = (marks[labels == k] for k in ("baseline_start", "baseline_end"))
    return {
        window[0]: anchor_level(parent, timeline.clock, start, stop, window[-2])
        for window, start, stop in zip(timeline.windows, starts, stops, strict=True)
        if gain_end <= start and window[-2] <= timeline.clock[-1]
    }


def recorded_rest_blocks(streams, timeline):
    marks, labels, _ = streams["markers"]
    return [
        (str(n), a, b)
        for n, a, b, _ in rest_breaks(
            marks, np.asarray(labels), timeline.windows, streams["stim"][0]
        )
    ] + [("final", *timeline.periods["post_baseline"])]


def replay_with_marked_rest(streams, timeline, parent, estimate, settings):
    """Apply completed Polar rest anchors to the observed portion of the clock."""
    clock = timeline.clock
    fixed, gain = settings["first_rest"], settings["gain"]
    gain_end = timeline.windows[settings["gain_setup_trial"] - 1][-1]
    anchors = marked_rest_anchors(streams, timeline, parent, gain_end)
    output = np.full_like(estimate, np.nan)
    for number, _, _, start, stop in timeline.windows:
        if number in anchors:
            take = slice(*np.searchsorted(clock, (start, stop)))
            output[take] = estimate[take] + (fixed - gain * anchors[number])
    for _, start, stop in recorded_rest_blocks(streams, timeline):
        end = start + 10
        if start >= gain_end and end < stop and end <= clock[-1]:
            take = slice(*np.searchsorted(clock, (end, stop)))
            level = anchor_level(parent, clock, start, end, end)
            output[take] = estimate[take] + (fixed - gain * level)
    return output


def pilot_data(
    streams,
    trials,
    settings,
    *,
    build_levels=smoothed_levels,
    observe_trial=None,
    fixed_columns=(),
):
    timeline, belt = prepare_baselines(streams)
    clock = timeline.clock
    parent, tracker = incremental_parent(timeline)
    fixed, gain = settings["first_rest"], settings["gain"]
    bank = build_levels(streams, timeline, parent, tracker, settings)
    rest_shift = np.ones(bank.shape[1])
    rest_shift[list(fixed_columns)] = 0
    gain_end = timeline.windows[settings["gain_setup_trial"] - 1][-1]
    recent = marked_rest_anchors(streams, timeline, parent, gain_end)
    indices = timeline.trial_indices(trials)
    paced, rests = [], []
    for trial in trials:
        if trial.number not in recent:
            continue
        take = indices[trial.number][trial.score_span]
        wave = bank[take] + (fixed - gain * recent[trial.number]) * rest_shift
        vernier = trial.references[trial.score_span, 1]
        if not np.isfinite(wave).all():
            raise ValueError(
                f"Missing comparison samples in pilot {trial.pilot}, trial {trial.number}"
            )
        if observe_trial is not None:
            observe_trial(trial, take, vernier, wave)
        paced.append((trial.repeat, vernier_scores(vernier, wave)))

    for name, start, stop in recorded_rest_blocks(streams, timeline):
        end = start + 10
        anchor = anchor_level(parent, clock, start, end, end)
        take = interval(clock, start, stop)
        time = clock[take] - start
        ref = belt[take]
        wave = bank[take] + (fixed - gain * anchor) * rest_shift
        wave[time < 10] = np.nan  # Display is blank while the operator marks rest.
        windows = level_windows(
            name,
            stop - start,
            time,
            ref,
            wave[:, 0],
            streams["Respiration"][0] - start,
            timeline.packet - start,
            TICKS,
        )
        paired = [w for w in windows if np.isfinite(w.mae)]
        if not paired:
            raise ValueError(f"No paired observations after the rest mark in {name}")
        ix = np.array([w.first for w in paired])[:, None] + np.arange(TICKS)
        if not np.isfinite(wave[ix]).all():
            raise ValueError(
                f"Expected all candidates to share the original rest coverage in {name}"
            )
        change = np.median(wave[ix[:, -5:]], axis=1) - np.median(
            wave[ix[:, :5]], axis=1
        )
        ref_change = np.median(ref[ix[:, -5:]], axis=1) - np.median(
            ref[ix[:, :5]], axis=1
        )
        quiet = np.array(
            [w.belt_level <= LOW and w.belt_motion <= PRIMARY for w in paired]
        )
        motion = np.ptp(np.quantile(wave[ix[quiet]], (0.05, 0.95), axis=1), axis=0)
        errors = np.mean(abs(wave[ix[quiet]] - ref[ix[quiet], None]), axis=1)
        rests.append(
            {
                "name": name,
                "motion": motion,
                "errors": errors,
                "quiet_samples": wave[ix[quiet]],
                "quiet_reference": ref[ix[quiet]],
                "change": change,
                "ref_change": ref_change,
                "time": time[time >= 10],
                "belt": ref[time >= 10],
                "wave": wave[time >= 10],
            }
        )
    return paced, rests


def summarize(pilots, development, *, names=(*NAMES, *OFFLINE_NAMES)):
    per_pilot = [
        np.mean(
            [score for repeat, score in paced if (repeat < 5) == development], axis=0
        )
        for paced, _ in pilots
    ]
    rests = [
        row
        for _, blocks in pilots
        for row in blocks
        if (row["name"] == "9") == development
    ]
    paced = np.mean(per_pilot, axis=0)
    motion = np.concatenate([r["motion"] for r in rests])
    error = np.concatenate([r["errors"] for r in rests])
    refs = np.concatenate([r["ref_change"] for r in rests])
    changes = np.concatenate([r["change"] for r in rests])
    out = {}
    for j, (name, row) in enumerate(zip(names, paced, strict=True)):
        bands = {}
        for band, least, most in (("small", 0.05, 0.20), ("large", 0.20, np.inf)):
            ok = (abs(refs) >= least) & (abs(refs) < most)
            bands[band] = {
                "count": int(ok.sum()),
                "correct": int((refs[ok] * changes[ok, j] > 0).sum()),
                "median_signed_gain": float(np.median(changes[ok, j] / refs[ok])),
            }
        out[name] = {
            "paced": {m: float(row[OUTCOMES.index(m)]) for m in METRICS},
            "quiet_windows": len(motion),
            "quiet": int((motion[:, j] <= PRIMARY).sum()),
            "median_quiet_width": float(np.median(motion[:, j])),
            "median_quiet_mae": float(np.median(error[:, j])),
            "uncued": bands,
        }
    return out, rests


def choose(development, *, names=NAMES):
    baseline = development[BASE]
    b = baseline["paced"]
    eligible = []
    for name in names:
        result = development[name]
        s = result["paced"]
        allowed = (
            s["r"] >= b["r"] - 0.025
            and s["plv"] >= b["plv"] - 0.02
            and s["level_rmse"] <= b["level_rmse"] + 0.03
            and all(abs(1 - s[m]) <= abs(1 - b[m]) + 0.10 for m in (RISE, FALL))
            and all(
                result["uncued"][k]["correct"] >= baseline["uncued"][k]["correct"] - 1
                for k in ("small", "large")
            )
        )
        if allowed:
            eligible.append(name)
    selected = min(
        eligible,
        key=lambda n: (
            -development[n]["quiet"],
            development[n]["median_quiet_width"],
            -development[n]["paced"]["r"],
        ),
    )
    return selected, eligible


def simulations(columns):
    # Different entry speeds, three hold heights, and shifts well beyond setup.
    ticks = np.arange(351)
    time = ticks / HZ
    boundaries = [0, 4, 8, 12, 16, 20, 21, 25, 27, 31, 35]
    targets = [-1.4, -1.4, 2.2, 2.2, -1.4, -1.4, -1.28, -1.28, 0.6, 0.6, 0.6]
    position = np.interp(time, boundaries, targets)
    jitter = 0.08 * np.sin(2 * np.pi * 1.7 * time)
    waves = filter_bank(position, position)
    noisy = filter_bank(position + jitter, position + jitter)
    result = {}
    for name, col in columns.items():
        by_hold = {}
        for label, start, target in (
            ("high", 8, 2.2),
            ("low", 16, -1.4),
            ("small_rise", 21, -1.28),
            ("middle", 27, 0.6),
        ):
            at = round(start * HZ)
            by_hold[label] = {
                **box_hold(waves[:, col], target, at),
                "jitter_width_final_second": float(
                    np.ptp(noisy[at + 30 : at + 41, col])
                ),
            }
        result[name] = by_hold
    return result


def read_pilots(
    data,
    replay,
    build_levels,
    *,
    chronological=False,
    observe_trial=None,
    fixed_columns=(),
):
    setup = json.loads((replay / "pilot-rest-gain.json").read_bytes())
    paths = sorted(data.glob("*/metadata.json"))
    if len(paths) != 2:
        raise ValueError("Expected both pilot recordings")
    trials = [t for t in load_trials(replay) if t.repeat >= 2]
    if chronological:
        first_reserved = {
            p: min(t.number for t in trials if t.pilot == p and t.repeat >= 5)
            for p in (1, 2)
        }
        trials = [
            t for t in trials if t.repeat >= 5 or t.number < first_reserved[t.pilot]
        ]
    return [
        pilot_data(
            read_recording(path.parent),
            [t for t in trials if t.pilot == p],
            setup["pilots"][str(p)],
            build_levels=build_levels,
            observe_trial=observe_trial,
            fixed_columns=fixed_columns,
        )
        for p, path in enumerate(paths, 1)
    ]


def uncued_pace(rests, col):
    counts = [
        score_breaths(r["time"], r["belt"], r["wave"][:, col], raw_polar=True)
        for r in rests
    ]
    return {
        "opportunities": sum(c["pace_changes"]["eligible"] for c in counts),
        "recovered_complete_cycle_changes": sum(
            c["pace_changes"]["full_cycles"]["recovered"] for c in counts
        ),
        "complete_polar_cycles": sum(c["polar_cycles"] for c in counts),
        "matched_belt_cycles": sum(c["at_matched_turns"]["rise"]["n"] for c in counts),
    }


def report(data, replay, *, chronological=False):
    pilots = read_pilots(data, replay, smoothed_levels, chronological=chronological)
    development, _ = summarize(pilots, development=True)
    selected, eligible = choose(development)
    reserved, rests = summarize(pilots, development=False)
    # Include both fastest and quietest results as sensitivity, regardless of suitability.
    best_r = max(NAMES, key=lambda n: reserved[n]["paced"]["r"])
    quietest = min(
        NAMES,
        key=lambda n: (-reserved[n]["quiet"], reserved[n]["median_quiet_width"]),
    )
    shown = dict.fromkeys((BASE, selected, best_r, quietest))
    columns = {n: NAMES.index(n) for n in shown}
    for name, col in columns.items():
        reserved[name]["uncued_pace"] = uncued_pace(rests, col)
    return {
        "development_paced_trials": sum(
            repeat < 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "reserved_paced_trials": sum(
            repeat >= 5 for paced, _ in pilots for repeat, _ in paced
        ),
        "selected": selected,
        "eligible": eligible,
        "best_reserved_r": best_r,
        "quietest_reserved": quietest,
        "development": development,
        "reserved": reserved,
        "simulation": simulations(columns),
        "noncausal_diagnostic": list(OFFLINE_NAMES),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--chronological",
        action="store_true",
        help="Exclude development trials recorded after any reserved trial",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(args.data, args.replay, chronological=args.chronological),
                indent=2,
                allow_nan=False,
            )
        )
