# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Export the paced harmonic replay and score all plotted candidates on reserved trials."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_feedback_agreement import (
    CONDITIONS,
    GAINS,
    REFERENCE,
    TARGET_BPM,
    rank_rows,
    score_block,
)
from benchmark_polar_correlation import ROOT, balanced, harmonic_trials, load_trials
from export_replay_winners import write_json
from threadpoolctl import threadpool_limits

RESERVED = "Reserved repeats · all replay candidates"
CONTROL_FAMILY = "Fixed-scale Polar"
REST_GAIN = "polar_rest_gain"
REST_GAIN_PARENT = "control_stage_normal_center"
HARMONIC = {
    ("Paced harmonic", "With motion guard"): (True, False),
    ("Paced harmonic", "Unguarded"): (False, False),
    ("Paced harmonic", "Motion guard and off-rate fallback"): (True, True),
}
HARMONIC_COLUMNS = ("harmonic_guarded", "harmonic_unguarded", "harmonic_off_rate")


def harmonic_waveforms(recordings):
    return {
        method: {(t.pilot, t.number): wave for t, wave, _ in harmonic_trials(recordings, *options)}
        for method, options in HARMONIC.items()
    }


def harmonic_projection(recordings, waveforms):
    """Use only the existing matched slots, 10 Hz clock and derived levels."""
    tracks = {}
    for t in recordings:
        if t.number == 1:
            values = np.full((len(t.elapsed_ms), len(HARMONIC)), np.nan)
        else:
            values = np.column_stack([waves[t.pilot, t.number] for waves in waveforms.values()])
        levels = np.where(np.isfinite(values), values.round(6).astype(object), None)
        tracks[t.condition, t.repeat, t.pilot] = [
            [time, *row] for time, row in zip(t.elapsed_ms.astype(int).tolist(), levels.tolist(), strict=True)
        ]
    return {
        "format": "respyra-winner-traces-v1",
        "columns": list(HARMONIC_COLUMNS),
        "trials": [
            {"condition": condition, "repeat": repeat, "tracks": [tracks[condition, repeat, p] for p in (1, 2)]}
            for condition in CONDITIONS
            for repeat in range(1, 7)
        ],
    }


def control_waveforms(replay, recordings):
    payload = json.loads((replay / "pilot-winners-control.json").read_bytes())
    rest_gain = json.loads((replay / "pilot-rest-gain.json").read_bytes())
    columns = payload["columns"]
    if rest_gain["method"] != REST_GAIN or rest_gain["parent"] != REST_GAIN_PARENT:
        raise ValueError("Unexpected live rest and gain readout")
    parent_column = columns.index(REST_GAIN_PARENT)
    slots = {(t["condition"], t["repeat"]): t["tracks"] for t in payload["trials"]}
    rest = {(t["pilot"], t["number"]): t for t in rest_gain["trials"]}
    waveforms = {(CONTROL_FAMILY, column): {} for column in (*columns, REST_GAIN)}
    for t in recordings:
        trial = t.pilot, t.number
        frames = np.asarray(slots[t.condition, t.repeat][t.pilot - 1], dtype=float)
        if not np.array_equal(frames[:, 0], t.elapsed_ms):
            raise ValueError(f"Fixed-scale replay differs from the original clock for trial {trial}")
        signals = frames[:, 1:]
        for column, values in zip(columns, signals.T, strict=True):
            waveforms[CONTROL_FAMILY, column][trial] = values
        entry = rest[trial]
        if (entry["condition"], entry["repeat"]) != (t.condition, t.repeat):
            raise ValueError(f"Live rest metadata refers to a different trial for {trial}")
        settings = rest_gain["pilots"][str(t.pilot)]
        recent = entry["recent_rest"]
        parent = signals[:, parent_column]
        waveforms[CONTROL_FAMILY, REST_GAIN][trial] = (
            np.full_like(parent, np.nan) if recent is None
            else settings["first_rest"] + settings["gain"] * (parent - recent)
        )
    return waveforms


def add_reserved_scores(benchmark, catalog, recordings, waveforms):
    reserved = [t for t in recordings if t.number > 1 and t.repeat in (5, 6)]
    if len(reserved) != 24:
        raise ValueError("Expected 24 reserved trial windows")
    replay = {tuple(entry["method"]): entry["id"] for entry in catalog}
    methods = (REFERENCE, *replay, *waveforms)
    if len(set(methods)) != len(methods):
        raise ValueError("Leaderboard methods must be distinct")
    rows = {"raw": [], "display": []}
    for t in reserved:
        span = t.score_span
        raw = np.column_stack(
            (
                t.references[span],
                *(t.replay[column][span] for column in replay.values()),
                *(waves[t.pilot, t.number][span] for waves in waveforms.values()),
            )
        )
        if not np.isfinite(raw).all():
            raise ValueError("A leaderboard method lacks coverage on the published study window")
        display = raw.copy()
        gain = GAINS[t.condition.removesuffix("_no_feedback")]
        display[:, 1:] = np.clip(0.5 + gain * (display[:, 1:] - 0.5), 0, 1)
        for mode, segment in (("raw", raw), ("display", display)):
            scores = np.asarray(score_block(segment, TARGET_BPM)).T
            rows[mode].append(scores)

    registry = list(dict.fromkeys([*(tuple(method) for method in benchmark["methods"]), *methods]))
    indices = {method: index for index, method in enumerate(registry)}
    group = {"trials": len(reserved), "scored": len(reserved), "balanced": True}
    for mode, scores in rows.items():
        scores = np.asarray(scores)
        counts = np.isfinite(scores).all(axis=2).sum(axis=0)
        complete = counts == len(reserved)
        if mode == "raw" and not complete.all():
            raise ValueError("Undefined score before gain on a shared study window")
        complete_methods = [method for method, valid in zip(methods, complete, strict=True) if valid]
        aggregate = balanced(scores[:, complete], reserved, range(len(reserved)))
        group[mode] = rank_rows(
            {method: (len(reserved), *row) for method, row in zip(complete_methods, aggregate, strict=True)},
            indices,
        )
        group[mode].extend(
            [indices[method], int(count), *([None] * 7)]
            for method, count in zip(methods, counts, strict=True) if count < len(reserved)
        )
    benchmark["methods"] = registry
    # Keep historical trial scores alongside the default common-window comparison.
    groups = {name: scores for name, scores in benchmark["groups"].items()
              if name not in (RESERVED, "Reserved repeats · paced harmonic")}
    benchmark["groups"] = {RESERVED: group, **groups}
    benchmark["trackingModes"].update({str(indices[method]): ("paced", "smoothed") for method in waveforms})
    return benchmark


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    destination = args.replay / "pilot-feedback-agreement.json"
    benchmark = json.loads(destination.read_bytes())
    catalog = json.loads((args.replay / "pilot-winners.json").read_bytes())["entries"]
    with threadpool_limits(1):
        recordings = load_trials(args.replay, include_setup=True)
        waveforms = harmonic_waveforms(recordings)
        control = control_waveforms(args.replay, recordings)
        result = add_reserved_scores(benchmark, catalog, recordings, {**waveforms, **control})
        projection = harmonic_projection(recordings, waveforms)
    write_json(args.replay / "pilot-winners-harmonic.json", projection)
    write_json(destination, result)
    print(f"{RESERVED}: {result['groups'][RESERVED]['scored']} shared trial windows")
