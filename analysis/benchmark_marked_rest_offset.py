# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay a one-time Polar height shift at a marked rest, using the original pilot exports."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_feedback_gain_curve import fit_normal_breaths
from benchmark_paired_deviations import released_estimates
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_quiet_levels import LOW, PRIMARY, TICKS, group_quiet, level_windows
from benchmark_rest_breaks import rest_breaks
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from export_control_replay import normal_center_readout
from export_replay_winners import write_json
from polar_repeat_setup import HZ
from polar_stage_centers import pause_setup_readout
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

METHODS = ("original", "rest_offset", "rest_offset_and_gain")
POWER = ("block_offset", "between_10s_means", "within_10s")
METRICS = (
    "level_rmse",
    "r",
    "plv",
    "depth_ratio_at_vernier_turns",
    "return_ratio_at_vernier_turns",
    "upper_mae_at_vernier_peak",
    "lower_mae_at_vernier_trough",
)


def interval(clock, start, stop):
    """Indices for a complete half-open interval of the original 10 Hz clock."""
    i, j = np.searchsorted(clock, [start, stop])
    ticks = clock[i:j]
    if (
        len(ticks) < 2
        or (
            ticks[0] - start >= 1 / HZ - 1e-7
            and (i == 0 or clock[i] - clock[i - 1] > 1 / HZ + 1e-7)
        )
        or stop - ticks[-1] > 1 / HZ + 1e-7
        or not np.allclose(np.diff(ticks), 1 / HZ, rtol=0, atol=1e-7)
    ):
        raise ValueError("Missing or irregular ticks at a marked rest")
    return slice(i, j)


def anchor_samples(polar, clock, start, stop, tracking_start):
    """Read only the marked Polar samples that precede tracking."""
    if not (9.9 <= stop - start <= 10.1 and stop <= tracking_start):
        raise ValueError("Expected a complete ten-second anchor before scoring")
    ix = interval(clock, start, stop)
    if not np.isfinite(polar[ix]).all():
        raise ValueError("Missing Polar data during the marked anchor")
    return polar[ix]


def anchor_level(polar, clock, start, stop, tracking_start):
    return float(np.median(anchor_samples(polar, clock, start, stop, tracking_start)))


def error_power(error, slots):
    """Partition original squared error on a block, weighting each tick equally."""
    if len(error) != len(slots) or not np.isfinite(error).all() or not len(error):
        raise ValueError("Incomplete block for the error decomposition")
    ids, index = np.unique(slots, return_inverse=True)
    slot_means = np.array([error[slots == k].mean() for k in ids])[index]
    mean = error.mean()
    return dict(
        zip(
            POWER,
            (
                mean**2,
                np.mean((slot_means - mean) ** 2),
                np.mean((error - slot_means) ** 2),
            ),
            strict=True,
        )
    )


def compare(vernier, polar, offset, *, rest_level=None, gain=None):
    if not (
        np.isfinite(vernier).all() and np.isfinite(polar).all() and np.isfinite(offset)
    ):
        raise ValueError(
            "Expected finite matching observations throughout the scored interval"
        )
    waves = [polar, polar + offset]
    if gain is not None or rest_level is not None:
        if (
            gain is None
            or rest_level is None
            or not np.isfinite([gain, rest_level]).all()
            or gain <= 0
        ):
            raise ValueError(
                "Both a positive setup gain and a finite preceding rest are required"
            )
        # Both corrections map the recent resting height to the same fixed anchor.
        waves.append((rest_level + offset) + gain * (polar - rest_level))
    scores = vernier_scores(vernier, np.column_stack(waves))
    return {
        "ticks": len(polar),
        "shift": offset,
        "methods": {
            name: {key: values[OUTCOMES.index(key)] for key in METRICS}
            for name, values in zip(METHODS[: len(waves)], scores, strict=True)
        },
    }


def pilot_rows(streams, trials, released, column, *, replay_trials=None):
    timeline, belt = prepare_baselines(streams)
    clock, windows = timeline.clock, timeline.windows
    pause = pause_setup_readout(
        timeline.packet,
        timeline.xyz,
        timeline.range_setup,
        clock,
        timeline.periods["pre_baseline"],
        windows[0][-2],
    )
    polar = normal_center_readout(pause, windows, clock)
    normal = [w for w in windows if w[1] == "normal"]
    normal_end = normal[0][-1]
    gain = fit_normal_breaths(clock, polar, normal[1], affine=True)["tail_slope"]
    stamps, labels, _ = streams["markers"]
    labels = np.asarray(labels)
    starts, stops = (stamps[labels == k] for k in ("baseline_start", "baseline_end"))
    cue_times = streams["stim"][0]
    anchors = {}
    previous_end = -np.inf
    for window, start, stop in zip(windows, starts, stops, strict=True):
        number, _, _, begin, end = window
        if not (previous_end <= start < stop < begin < end) or np.any(
            (cue_times >= start) & (cue_times < stop)
        ):
            raise ValueError("Expected one uncued pretrial rest in chronological order")
        previous_end = end
        if start >= normal_end:
            median = anchor_level(polar, clock, start, stop, begin)
            ref = belt[interval(clock, start, stop)]
            anchors[number] = {
                "polar": median,
                "vernier_score_only": float(np.median(ref)),
                "ticks": len(ref),
                "gap_to_trial_s": float(begin - stop),
            }
    first = next(iter(anchors))
    fixed = anchors[first]["polar"]
    indices = timeline.trial_indices(trials)
    paced, uncued = [], []
    for t in trials:
        if first >= t.number or normal[1][0] >= t.number:
            raise ValueError(
                "The fixed original anchor must precede every reserved trial"
            )
        y = polar[indices[t.number][t.score_span]]
        if not np.allclose(
            y, released[t.pilot, t.number][t.score_span, column], atol=5.1e-7, rtol=0
        ):
            raise ValueError("Frozen Polar trace disagrees with public replay")
        reference = t.references[t.score_span, 1]
        anchor = anchors[t.number]
        paced.append(
            {
                "trial": t.number,
                "condition": t.condition,
                "repeat": t.repeat,
                "anchor": anchor,
                "full_ticks": len(y),
                "full_original_power": error_power(
                    y - reference, t.elapsed_ms[t.score_span] // 10000
                ),
                **compare(
                    reference,
                    y,
                    fixed - anchor["polar"],
                    rest_level=anchor["polar"],
                    gain=gain,
                ),
            }
        )
    rests = [
        (str(n), a, b) for n, a, b, _ in rest_breaks(stamps, labels, windows, cue_times)
    ]
    quiet = []
    for name, start, stop in [*rests, ("final", *timeline.periods["post_baseline"])]:
        split = start + 10
        if start <= max(windows[first - 1][-2], normal[1][-1]):
            raise ValueError("Uncued test precedes the fixed anchor or gain setup")
        recent = anchor_level(polar, clock, start, split, split)
        full, test = interval(clock, start, stop), interval(clock, split, stop)
        if replay_trials is not None:
            # Keep the published four-second grid and retain Vernier-defined
            # opportunities even if they overlap the ten-second Polar rest mark.
            adjusted = np.where(
                clock[full] >= split, fixed + gain * (polar[full] - recent), np.nan
            )
            quiet.extend(
                level_windows(
                    name,
                    stop - start,
                    clock[full] - start,
                    belt[full],
                    adjusted,
                    streams["Respiration"][0] - start,
                    timeline.packet - start,
                    TICKS,
                )
            )
        # A marker a few milliseconds past the nominal stop may include one extra tick.
        slots = np.minimum((clock[full] - start) // 10, round((stop - start) / 10) - 1)
        uncued.append(
            {
                "after": name,
                "full_ticks": len(polar[full]),
                "anchor": {
                    "polar": recent,
                    "vernier_score_only": float(
                        np.median(belt[interval(clock, start, split)])
                    ),
                },
                "full_original_power": error_power(polar[full] - belt[full], slots),
                **compare(
                    belt[test],
                    polar[test],
                    fixed - recent,
                    rest_level=recent,
                    gain=gain,
                ),
            }
        )
    result = {
        "anchor_before_trial": first,
        "anchor": anchors[first],
        "gain": gain,
        "gain_setup_trial": normal[1][0],
        "paced": paced,
        "uncued": uncued,
    }
    if replay_trials is not None:
        scored = {row["trial"]: row["methods"]["rest_offset_and_gain"] for row in paced}
        result["replay_trials"] = [
            {
                "pilot": t.pilot,
                "number": t.number,
                "condition": t.condition,
                "repeat": t.repeat,
                "recent_rest": anchors[t.number]["polar"]
                if t.number > normal[1][0]
                else None,
                "scores": scored.get(t.number),
            }
            for t in replay_trials
        ]
        result["quiet_windows"] = quiet
    return result


def summarize(rows):
    power = {k: np.mean([r["full_original_power"][k] for r in rows]) for k in POWER}
    total = sum(power.values())
    return {
        "blocks": len(rows),
        "ticks": sum(r["ticks"] for r in rows),
        "full_ticks_for_power": sum(r["full_ticks"] for r in rows),
        "blocks_improving_rmse": sum(
            int(
                r["methods"]["rest_offset"]["level_rmse"]
                < r["methods"]["original"]["level_rmse"]
            )
            for r in rows
        ),
        "gain_and_offset_blocks_improving_rmse": sum(
            int(
                r["methods"]["rest_offset_and_gain"]["level_rmse"]
                < r["methods"]["original"]["level_rmse"]
            )
            for r in rows
        ),
        "methods": {
            m: {k: np.mean([r["methods"][m][k] for r in rows]) for k in METRICS}
            for m in METHODS
        },
        "original_full_block_mse": total,
        "original_full_block_power_fractions": {
            k: v / total if total else None for k, v in power.items()
        },
    }


def report(data, replay, *, write_replay=False):
    files = sorted(data.glob("*/metadata.json"))
    recordings = load_trials(replay, include_setup=write_replay)
    trials = [t for t in recordings if t.repeat in (5, 6)]
    if len(files) != 2 or any(sum(t.pilot == p for t in trials) != 12 for p in (1, 2)):
        raise ValueError("Expected 12 reserved trials from each original pilot")
    released, columns = released_estimates(replay, trials)
    pilots = {
        str(p): pilot_rows(
            read_recording(f.parent),
            [t for t in trials if t.pilot == p],
            released,
            columns.index("control_stage_normal_center"),
            replay_trials=[t for t in recordings if t.pilot == p]
            if write_replay
            else None,
        )
        for p, f in enumerate(files, 1)
    }
    if write_replay:
        windows = {int(p): v.pop("quiet_windows") for p, v in pilots.items()}
        quiet = group_quiet(
            [w for sample in windows.values() for w in sample], PRIMARY
        )["low"]
        rows = [row for p in pilots.values() for row in p.pop("replay_trials")]
        # The same reference opportunities must be counted by both replay views.
        original = json.loads((replay / "pilot-quiet-windows.json").read_bytes())[
            "windows"
        ]
        expected = [(w["pilot"], str(w["after"]), w["start_s"]) for w in original]
        observed = [
            (p, w.block, w.start_s)
            for p, sample in windows.items()
            for w in sample
            if w.belt_level <= LOW and w.belt_motion <= PRIMARY
        ]
        if observed != expected:
            raise ValueError(
                "Quiet intervals no longer match the reference windows in replay"
            )
        write_json(
            replay / "pilot-rest-gain.json",
            {
                "format": "respyra-rest-gain-v1",
                "method": "polar_rest_gain",
                "parent": "control_stage_normal_center",
                "pilots": {
                    p: {
                        "first_rest": v["anchor"]["polar"],
                        "gain": v["gain"],
                        "gain_setup_trial": v["gain_setup_trial"],
                    }
                    for p, v in pilots.items()
                },
                "trials": rows,
                "scores": summarize([r for p in pilots.values() for r in p["paced"]])[
                    "methods"
                ]["rest_offset_and_gain"],
                "quiet_rest": {
                    "reference_windows": quiet["belt_quiet"],
                    "covered": quiet["polar_covered"],
                    "steady": quiet["polar_also_quiet"],
                    "median_level_mae": quiet["median_window_mae"],
                },
            },
        )
    return {
        "method": "Use the median emitted normal-midpoint Polar level in the first marked pretrial rest after setup as the fixed anchor. Add fixed minus recent Polar median once per interval. No Vernier sample enters the shift. Scheduled rests are proxies; wearer-initiated resets and a common respiratory level were not recorded.",
        "combined_method": "Keep the same fixed rest anchor. Multiply subsequent movement away from each recent rest by the positive gain estimated from the first two breaths of the second normal/color trial. Apply the frozen gain only after that setup.",
        "scoring": "Paced repeats 5 and 6 use their immediately preceding marked rest. Each uncued break and final rest uses its first 10 s and scores only later ticks. Equal block weights within each group. Heights use original independent setup spans. Peak/trough MAE and signed rise/fall gains use Vernier turns. Power partitions the original entire block, including uncued anchor time, into a block mean, between-10-s mean variation, and within-10-s error; these are temporal components without a physiological cause assigned.",
        "pilots": pilots,
        "groups": {
            group: {
                label: summarize(
                    [
                        r
                        for p, v in pilots.items()
                        if label in ("both", p)
                        for r in v[group]
                    ]
                )
                for label in ("1", "2", "both")
            }
            for group in ("paced", "uncued")
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--write-replay",
        action="store_true",
        help="Export the Polar gains, rest anchors and Vernier scores for the interactive replay",
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(
            json.dumps(
                report(args.data, args.replay, write_replay=args.write_replay),
                indent=2,
                allow_nan=False,
            )
        )
