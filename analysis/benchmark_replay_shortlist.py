"""Compare the previous replay waveforms and the Polar-only candidates on later trials."""

from collections import defaultdict
from statistics import mean

import numpy as np

from benchmark_feedback_agreement import (
    GAINS, HZ, MIN_SECONDS, REFERENCE, TARGET_BPM, adr_candidates, balanced_scores, feedback_candidates,
    rank_rows, score_block,
)
from benchmark_polar_direction import LATER, NO_SETUP, PACED, source_bank
from benchmark_polar_only import FIXED_SPAN, load_pilot, packet_grid, spans, unit, waveform_bank
from polar_signal_processing import trailing_mean
from reconstruct_pilot_feedback import PACKET_SAMPLES


REPLAY_RANKING = "Later trials · replay ranking"
PACED_KEY = "Paced tilt projection"
NO_SETUP_KEY = "Polar fixed mounting"
DIRECT_KEY = "Polar direct sample"
UNCUED_KEY = "Polar uncued setup"
UNCUED = ("Recursive tangent PCA, 4/8 s", "X-", "setup range")
SETUPS = {PACED_KEY: "paced", NO_SETUP_KEY: "none", DIRECT_KEY: "none", UNCUED_KEY: "uncued"}


def tracker_mode(method):
    family, _ = method
    return SETUPS.get(family, "paired"), "direct" if family == DIRECT_KEY else "smoothed"


def direct_waveforms(xyz, fresh):
    """Keep the latest sample's motion, subtracting only its trailing baseline."""
    for label, signal in (("Latest negative-X acceleration", -xyz[:, 0]), ("Latest negative-X tilt", -unit(xyz)[:, 0])):
        output = np.full(len(xyz), np.nan)
        for segment in spans(fresh):
            wave = signal[segment]
            output[segment] = .5 + (wave - trailing_mean(wave, 6 * HZ)) / FIXED_SPAN
        yield (DIRECT_KEY, label), output


def comparison_signals(streams, meta, previous, adr):
    pilot = load_pilot(streams, meta)
    recording, grid, fresh, setups, _, packet, _, origin, trials, _ = pilot
    first, paired = feedback_candidates(recording, meta["calibration"])
    if adr is not None:
        paired.update(adr_candidates(adr, recording.time[first:]))
    signals = {
        key: np.r_[np.full(first, np.nan), np.where(fresh[first:] & recording.available[first:], paired[key], np.nan)]
        for key in previous
    }

    sources = source_bank(pilot)
    for seconds in (10, 20, 30):
        signals[PACED_KEY, f"{seconds} s"] = sources[PACED][f"{seconds} s | Tilt projection with 0.6 s history | ridge 0.01"]
    for label in ("Tilt minus trailing 6 s", "Rolling tilt PCA, 16 s", "Recursive tangent PCA, 4/8 s"):
        signals[NO_SETUP_KEY, label] = sources[NO_SETUP][label]
    signals[UNCUED_KEY, "30 s recursive tangent PCA"] = waveform_bank(grid, fresh, setups[30], keys={UNCUED})[UNCUED]

    # Score the latest native sample in the most recent available packet, without the 120 ms average or EMA.
    raw = streams["Accelerometer"][1][PACKET_SAMPLES - 1::PACKET_SAMPLES] / 1000
    started = packet >= trials[0][-2]
    latest, ready, _ = packet_grid(packet[started], raw[started], recording.time + origin)
    signals.update(direct_waveforms(latest, ready))
    return recording, signals


def score_later_trials(recording, signals):
    methods = (REFERENCE, *signals)
    values = np.column_stack((recording.cue[:, 0], recording.reference, *signals.values()))
    available = recording.valid & np.isfinite(values).all(axis=1)
    groups = defaultdict(lambda: {mode: defaultdict(list) for mode in ("display", "raw")})
    for number in LATER:
        indices = np.flatnonzero(recording.trial == number)
        span = max(spans(available[indices]), key=lambda s: s.stop - s.start, default=slice(0, 0))
        if span.stop - span.start < MIN_SECONDS * HZ:
            raise ValueError(f"Trial {number} lacks {MIN_SECONDS} shared seconds")
        condition = recording.condition[indices[0]]
        raw = values[indices[span]]
        display = raw.copy()
        gain = GAINS[condition.removesuffix("_no_feedback")]
        display[:, 1:] = np.clip(.5 + gain * (display[:, 1:] - .5), 0, 1)
        for mode, segment in (("display", display), ("raw", raw)):
            scores = np.vstack(score_block(segment, TARGET_BPM)).T
            for key, row in zip(methods, scores, strict=True):
                if not np.isfinite(row).all():
                    raise ValueError(f"Undefined scores for {key} in trial {number}")
                groups[condition][mode][key].append(row)
    return {mode: balanced_scores(groups, mode) for mode in ("display", "raw")}


def update_benchmark(benchmark, pilots):
    methods = [tuple(method) for method in benchmark["methods"]]
    new = sorted(set(pilots[0]["display"]) - set(methods))
    methods.extend(new)
    indices = {key: i for i, key in enumerate(methods)}
    benchmark["methods"] = methods
    trials = sum(pilot["display"][REFERENCE][0] for pilot in pilots)
    group = {"trials": trials, "scored": trials, "balanced": True}
    for mode in ("display", "raw"):
        scores = {}
        for method in pilots[0][mode]:
            rows = [pilot[mode][method] for pilot in pilots]
            scores[method] = (sum(row[0] for row in rows), *(mean(values) for values in zip(*(row[1:] for row in rows))))
        group[mode] = rank_rows(scores, indices)
    benchmark["groups"] = {REPLAY_RANKING: group, **{key: value for key, value in benchmark["groups"].items()
                                                    if key != REPLAY_RANKING}}
    benchmark["trackingModes"] = {indices[key]: tracker_mode(key) for key in pilots[0]["display"] if key != REFERENCE}
