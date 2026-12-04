# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Confirm Polar turns after reversals, timing detection and emission separately."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from benchmark_paired_breaths import breath_slots, difference_scores, landmarks
from benchmark_paired_deviations import DEPTH_FLOOR, repeat_pairs
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_repeat_setup import repeat_setup_readouts
from benchmark_rest_breaks import METHODS, rest_breaks
from benchmark_uncued_breaths import event_scores, segments
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

PRIMARY = "completed-packet history"
# Absolute fractions of each readout's original Polar setup scale.
THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40)
KINDS = ("peak", "trough")


class ReversalDetector:
    """Keep extrema of observed movement. A confirmed event never changes afterward."""

    def __init__(self, reversal):
        if not np.isfinite(reversal) or reversal <= 0:
            raise ValueError(
                "A positive finite reversal in Polar setup units is required"
            )
        self.reversal = reversal
        self.reset()

    def reset(self):
        self.direction = 0
        self.high = self.low = None

    def step(self, i, value):
        if not np.isfinite(value):
            self.reset()
            return None
        if self.high is None or value > self.high[1]:
            self.high = (i, value)
        if self.low is None or value < self.low[1]:
            self.low = (i, value)
        if self.direction >= 0 and self.high[1] - value >= self.reversal:
            event = ("peak", self.high[0], i) if self.direction else None
            self.direction = -1
            self.low = (i, value)
            return event
        if self.direction <= 0 and value - self.low[1] >= self.reversal:
            event = ("trough", self.low[0], i) if self.direction else None
            self.direction = 1
            self.high = (i, value)
            return event
        return None


def stream(time, signal, threshold):
    detector = ReversalDetector(threshold)
    events = {k: [] for k in KINDS}
    for i, y in enumerate(signal):
        if i and time[i] - time[i - 1] > 0.15:
            detector.reset()
        ev = detector.step(i, y)
        if ev:
            kind, turn, confirm = ev
            events[kind].append((turn, confirm))
    return {k: np.array(v, dtype=int).reshape(-1, 2) for k, v in events.items()}


@dataclass
class Window:
    pilot: int
    number: int
    start: int
    time: np.ndarray
    belt: np.ndarray


def window_marks(window, bank, events):
    first, end = window.start, window.start + len(window.time)
    wave = bank[first:end]
    if events is None:
        offline = landmarks(window.time, wave)
        return wave, tuple(np.column_stack((p, p)) for p in offline)
    # Turn must have been observed AND confirmed by the end of the scored window.
    result = []
    for kind in KINDS:
        pairs = events[kind]
        result.append(pairs[(pairs[:, 0] >= first) & (pairs[:, 1] < end)] - first)
    return wave, result


def depth_slots(time, wave, hi, lo):
    result = np.full(4, np.nan)
    for i, slot in enumerate(breath_slots(time, wave, hi, lo)):
        if slot.status == "unique":
            result[i] = wave[slot.peak] - wave[slot.trough]
    return result


def score_window(window, bank, events, *, paced):
    t, belt = window.time, window.belt
    wave, marks = window_marks(window, bank, events)
    belt_marks = landmarks(t, belt)
    common = segments(t, np.isfinite(belt) & np.isfinite(wave))
    counts = np.zeros((2, 4), dtype=int)
    delay = []
    for i, (reference, observed) in enumerate(zip(belt_marks, marks, strict=True)):
        at_turn = event_scores(reference, observed[:, 0], t, common, 1.0)[1]
        at_emission = (
            event_scores(reference, observed[:, 1], t, common, 1.0)[1]
            if events is not None
            else at_turn
        )
        counts[i] = (
            len(reference),
            len(observed),
            at_turn["matched"],
            at_emission["matched"],
        )
        if events is not None:
            delay.extend((t[observed[:, 1]] - t[observed[:, 0]]).tolist())
    row = {
        "count": counts,
        "delay": delay,
        "offline": events is None,
        "ticks": len(t),
        "covered_ticks": int((np.isfinite(belt) & np.isfinite(wave)).sum()),
    }
    if paced:
        row["depth"] = np.column_stack(
            (
                depth_slots(t, belt, *belt_marks),
                depth_slots(t, wave, *(m[:, 0] for m in marks)),
            )
        )
    return row


def counts_summary(counts, offline):
    reference, detected, hits, on_time = map(int, counts)
    return {
        "vernier": reference,
        "detected": detected,
        "turn_time_matches": hits,
        "missed": reference - hits,
        "extra": detected - hits,
        "f1": 2 * hits / (reference + detected) if reference + detected else None,
        "confirmation_time_matches": None if offline else on_time,
    }


def aggregate(rows):
    offline = rows[0]["offline"]
    counts = np.sum([r["count"] for r in rows], axis=0)
    delay = [v for r in rows for v in r["delay"]]
    return {
        "windows": len(rows),
        "ticks": sum(r["ticks"] for r in rows),
        "covered_ticks": sum(r["covered_ticks"] for r in rows),
        "all_events": counts_summary(counts.sum(axis=0), offline),
        **{name: counts_summary(counts[i], offline) for i, name in enumerate(KINDS)},
        "confirmation_delay_s_p50_p90": np.round(
            np.quantile(delay, [0.5, 0.9]), 6
        ).tolist()
        if delay
        else None,
    }


def choose(development):
    """Choose on development only, using the same two-wearer rule for every reversal size."""
    eligible = []
    for threshold, pilots in development.items():
        delays = [p["confirmation_delay_s_p50_p90"] for p in pilots]
        if all(d is not None and d[0] <= 1 and d[1] <= 2.5 for d in delays):
            f1 = np.mean([p["all_events"]["f1"] for p in pilots])
            eligible.append((-f1, np.mean([d[0] for d in delays]), threshold))
    return min(eligible)[-1] if eligible else min(development)


def paired_depth(scored, trials):
    groups = {1: [], 2: []}
    for a, b in repeat_pairs(trials, (5, 6)):
        groups[a.pilot].extend(
            scored[a.pilot, a.number]["depth"] - scored[b.pilot, b.number]["depth"]
        )
    out = {}
    for label, rows in (
        ("pilot1", groups[1]),
        ("pilot2", groups[2]),
        ("both", groups[1] + groups[2]),
    ):
        changes = np.asarray(rows)
        ref, other = changes[np.isfinite(changes[:, 0])].T
        out[label] = {
            "nominal_slots": len(rows),
            **difference_scores(ref, other, DEPTH_FLOOR, DEPTH_FLOOR),
        }
    return out


def prepare(data, replay):
    trials = load_trials(replay)
    datasets, paced, resting = {}, {}, {}
    for pilot, file in enumerate(sorted(data.glob("*/metadata.json")), 1):
        streams = read_recording(file.parent)
        tl, belt = prepare_baselines(streams)
        _, raw, rate = streams["Accelerometer"]
        waves, _ = repeat_setup_readouts(tl, raw, motion_rate=rate)
        # Preserve the published replay precision, including occasional ties.
        datasets[pilot] = tl.clock, {name: waves[name].round(6) for name in METHODS}
        selected = [t for t in trials if t.pilot == pilot]
        indices = tl.trial_indices(selected)
        for t in selected:
            ix = indices[t.number][t.score_span]
            if not np.all(np.diff(ix) == 1):
                raise ValueError("Expected contiguous original scored trial ticks")
            paced[pilot, t.number] = Window(
                pilot,
                t.number,
                int(ix[0]),
                t.elapsed_ms[t.score_span] / 1000,
                t.references[t.score_span, 1],
            )
        for number, start, end, _ in rest_breaks(
            *streams["markers"][:2], tl.windows, streams["stim"][0]
        ):
            ix = (tl.clock >= start) & (tl.clock < end)
            resting[pilot, number] = Window(
                pilot,
                number,
                int(np.flatnonzero(ix)[0]),
                tl.clock[ix] - start,
                belt[ix],
            )
    if sorted(datasets) != [1, 2] or len(trials) != 70 or len(resting) != 6:
        raise ValueError(
            "Expected both original pilots, 70 post-setup trials and six rests"
        )
    return trials, datasets, paced, resting


def report(data, replay):
    trials, datasets, paced, resting = prepare(data, replay)
    development = [t for t in trials if t.repeat <= 4]
    reserved = [t for t in trials if t.repeat in (5, 6)]
    dev = {}
    for threshold in THRESHOLDS:
        results = []
        for pilot, (clock, waves) in datasets.items():
            events = stream(clock, waves[PRIMARY], threshold)
            rows = [
                score_window(
                    paced[pilot, t.number], waves[PRIMARY], events, paced=False
                )
                for t in development
                if t.pilot == pilot
            ]
            results.append(aggregate(rows))
        dev[threshold] = results
    threshold = choose(dev)
    result = {}
    for name in METHODS:
        methods = {}
        for mode in ("offline", "streaming"):
            trials_scored, rests_scored = {}, {}
            for pilot, (clock, waves) in datasets.items():
                events = (
                    stream(clock, waves[name], threshold)
                    if mode == "streaming"
                    else None
                )
                for t in reserved:
                    if t.pilot == pilot:
                        trials_scored[pilot, t.number] = score_window(
                            paced[pilot, t.number], waves[name], events, paced=True
                        )
                for key, window in resting.items():
                    if key[0] == pilot:
                        rests_scored[key] = score_window(
                            window, waves[name], events, paced=False
                        )
            methods[mode] = {
                "paired_depth": paired_depth(trials_scored, reserved),
                "reserved_turns": aggregate(list(trials_scored.values())),
                "reserved_turns_by_pilot": {
                    pilot: aggregate(
                        [row for (p, _), row in trials_scored.items() if p == pilot]
                    )
                    for pilot in datasets
                },
                "rest_turns": aggregate(list(rests_scored.values())),
                "rests": {
                    f"pilot{p}_after_{n}": aggregate([row])
                    for (p, n), row in rests_scored.items()
                },
            }
        result[name] = methods
    return {
        "threshold_setup_spans": threshold,
        "primary": PRIMARY,
        "readout": "All three unchanged Polar level series use their positive, frozen per-wearer setup gain. The detector receives only successive Polar levels. It clears on missing samples and has no refractory time.",
        "timing": "Turn-time matches use the original extremum; confirmation-time matches use the sample when a sufficient reversal actually arrived. Ties on a plateau choose the first equal extremum. Both timestamps must fall inside the scored window.",
        "paired_depth": "Use the same offline Vernier landmarks and 48 cue slots as benchmark_paired_breaths. Slot adjudication is retrospective; the detector receives no cue or period constraint. Trials and participants are reused across screens.",
        "selection": "Equal-pilot mean development turn F1 within 1 s. Each pilot median confirmation delay <=1 s and p90 <=2.5 s; tie by shorter mean of pilot median delays then smaller reversal, fallback smallest if none eligible.",
        "development": dev,
        "comparison": result,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
