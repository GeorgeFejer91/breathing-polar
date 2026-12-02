# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Recover earlier missed Polar direction turns with causal switch rules."""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import combinations, product
import json
from pathlib import Path
import platform

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_polar_direction import (
    LATER, NO_SETUP, PACED, Ref, events, metrics_mean, noise_scale, reference_events,
    trend, trial_references,
)
from benchmark_polar_only import HZ, MAX_AGE, ROOT, digest, read_pilots, spans
from benchmark_polar_refinement import (
    PACED_SOURCE, blend, guarded, inputs, oscillator_speed, score_both, segmentwise,
)
from polar_signal_processing import ema
from validate_pilot_breathing import write_table


FIXED_SOURCE = "Tilt minus trailing 6 s"
PUBLISHED = {
    NO_SETUP: (FIXED_SOURCE, (.28, 1, 14, 0)),
    PACED: (PACED_SOURCE, (.35, 2, 8, 0)),
}
SOURCES = {NO_SETUP: (FIXED_SOURCE, "Polar tilt blend", "Rolling tilt PCA, 16 s"),
           PACED: (PACED_SOURCE, "Paced tilt blend", "10 s | Tilt projection | ridge 0.01")}
DURATION_SOURCES = {NO_SETUP: (FIXED_SOURCE, "Recursive tangent PCA, 4/8 s", "Tangent and fixed tilt blend"),
                    PACED: (PACED_SOURCE, "Paced tilt blend")}
MARGIN = .16


@dataclass(frozen=True)
class SwitchRule:
    kind: str
    forget: float
    threshold: float
    lock: int
    retreat: float
    packet_only: bool
    quiet: bool
    phase_weight: float = 0.


def arrivals(times, ticks):
    """Align the most recent completed packet to each 10-Hz output tick."""
    index = np.searchsorted(times, ticks, side="right") - 1
    most_recent = times[np.maximum(index, 0)]
    return np.where((index >= 0) & (ticks - most_recent <= MAX_AGE), most_recent, np.nan)


def updated(clock):
    return np.isfinite(clock) & (clock != np.r_[np.nan, clock[:-1]])


def packet_speed(wave, clock, width):
    """Compute a local linear slope using distinct packet timestamps."""
    output = np.full(len(wave), np.nan)
    for segment in spans(np.isfinite(wave) & np.isfinite(clock)):
        stamps = clock[segment]
        indices = np.flatnonzero(updated(stamps))
        for i in range(1, len(indices)):
            preceding = indices[max(0, i - width + 1):i + 1]
            time = stamps[preceding] - stamps[preceding].mean()
            values = wave[segment.start + preceding]
            start = segment.start + indices[i]
            stop = segment.start + indices[i + 1] if i + 1 < len(indices) else segment.stop
            output[start:stop] = (time @ values) / (time @ time)
    return output


def published_evidence(wave, regime):
    if regime == PACED:
        observed = segmentwise(wave, oscillator_speed, 2., 0.)
        direct = trend(wave, "difference", 6, 0)
        return .6 * observed + .4 * direct
    fast = trend(wave, "difference", 3, 0)
    slow = trend(wave, "difference", 8, 0)
    return .65 * fast + .35 * slow


def evidence_bank(wave, clock, regime, focused=False):
    base = published_evidence(wave, regime)
    yield "published slope evidence", base
    if not focused:
        yield "3-packet slope", packet_speed(wave, clock, 3)
        latest = trend(wave, "difference", 5, 0)
        yield "published plus 0.5 s slope", .65 * base + .35 * latest
    yield "published plus 2-packet slope", .7 * base + .3 * packet_speed(wave, clock, 2)
    if not focused:
        yield "published plus 4-packet slope", .55 * base + .45 * packet_speed(wave, clock, 4)
    oscillatory = segmentwise(wave, oscillator_speed, 1.3, .15)
    yield "6-tick slope plus shorter oscillator", .5 * trend(wave, "difference", 6, 0) + .5 * oscillatory
    if focused and regime == NO_SETUP:
        fast = trend(wave, "difference", 3, 0)
        for width in (13, 17):
            slow = trend(wave, "difference", width, 0)
            yield f"0.3 s and {width / HZ:g} s slope blend", .65 * fast + .35 * slow


def signed_scale(values):
    scale = np.full(len(values), np.inf)
    for segment in spans(np.isfinite(values)):
        value = values[segment]
        centered = value - ema(value, 6.)
        scale[segment] = np.maximum(ema(centered ** 2, 6.) ** .5, .012)
    return scale


def activity(v):
    dynamic = np.zeros(len(v), dtype=bool)
    for segment in spans(np.isfinite(v)):
        values = v[segment]
        short = np.sqrt(ema(values ** 2, .5))
        long = np.sqrt(ema(values ** 2, 4.))
        dynamic[segment] = short >= np.maximum(.006, .18 * long)
    return dynamic


def announce(wave, evidence, clock, rule, scale=None, amplitude=None):
    """Expose a turn only once the causal evidence has reached the switch criterion."""
    if scale is None:
        scale = noise_scale(evidence)
    if rule.kind == "adaptive duration":
        return duration_gate(evidence, clock, rule, scale)
    normalized = np.clip(evidence / scale, -2., 2.)
    usable = np.isfinite(wave) & np.isfinite(evidence) & np.isfinite(clock)
    if rule.quiet:
        # Measure quietness on the waveform slope rather than a free-running oscillator.
        usable &= activity(trend(wave, "difference", 5, 0))
    if amplitude is None and rule.retreat:
        amplitude = signed_scale(wave)
    output = np.full(len(wave), -1, dtype=np.int8)
    candidates = updated(clock) if rule.packet_only else usable
    for segment in spans(usable):
        state, last, carry, extreme = 0, segment.start - rule.lock, 0., 0.
        for i in range(segment.start, segment.stop):
            value, support = wave[i], normalized[i]
            if not state:
                if candidates[i]:
                    if rule.kind == "threshold":
                        carry = support
                    else:
                        contribution = np.copysign(max(0., abs(support) - MARGIN), support)
                        carry = rule.forget * carry + contribution
                    if abs(carry) >= rule.threshold:
                        state = 1 if carry > 0 else -1
                        last, carry, extreme = i, 0., value
            else:
                extreme = max(extreme, value) if state > 0 else min(extreme, value)
                if candidates[i]:
                    opposing = -state * support
                    if rule.kind == "threshold":
                        carry = opposing
                    else:
                        carry = max(0., rule.forget * carry + opposing - MARGIN)
                    detached = not rule.retreat or state * (extreme - value) >= rule.retreat * amplitude[i]
                    if carry >= rule.threshold and opposing > MARGIN and detached and i - last >= rule.lock:
                        state, last, carry, extreme = -state, i, 0., value
            output[i] = 0 if state > 0 else 1 if state < 0 else -1
    return output


def duration_gate(evidence, clock, rule, scale):
    """Adjust how much opposite slope is needed using confirmed past phase lengths."""
    speed = np.clip(evidence / scale, -2., 2.)
    output = np.full(len(speed), -1, dtype=np.int8)
    for segment in spans(np.isfinite(speed) & np.isfinite(clock)):
        state, last, expected, carry = 0, segment.start, None, 0.
        for i in range(segment.start, segment.stop):
            z = speed[i]
            if not state:
                if abs(z) >= rule.threshold:
                    state, last = (1 if z > 0 else -1), i
            else:
                age = i - last
                opposing = -state * z
                carry = max(0., rule.forget * carry + opposing - .12)
                factor = 1. if expected is None else min(1.8, max(.6, 1 + rule.phase_weight * (.72 - age / expected)))
                if opposing > .13 and age >= rule.lock and carry >= rule.threshold * factor:
                    interval = min(80., max(14., age))
                    expected = interval if expected is None else .75 * expected + .25 * interval
                    state, last, carry = -state, i, 0.
            output[i] = -1 if not state else 0 if state > 0 else 1
    return output


def rules(regime, focused=False):
    if focused:
        locks = (10, 13, 16) if regime == NO_SETUP else (8, 10, 12)
        for lock, threshold, weight in product(locks, (.35, .55, .80), (.45, .85)):
            yield SwitchRule("adaptive duration", .62, threshold, lock, 0., False, False, weight)
        return
    locks = (10, 12, 14, 16) if regime == NO_SETUP else (7, 9, 11, 13)
    for threshold, lock, retreat in product((.22, .34, .48), locks, (0., .14, .28)):
        yield SwitchRule("threshold", 0., threshold, lock, retreat, False, False)
    for lock, threshold in product(locks, (.30, .46)):
        yield SwitchRule("threshold", 0., threshold, lock, .10, True, True)
    for lock, (forget, threshold), retreat in product(locks, ((.55, .50), (.75, .85), (.86, 1.30)), (0., .14)):
        yield SwitchRule("leaky sum", forget, threshold, lock, retreat, False, False)
    for lock, threshold in product(locks, (.8, 1.35)):
        yield SwitchRule("leaky sum", .76, threshold, lock, .10, True, False)
    for lock, threshold in product(locks, (.65, 1.0)):
        yield SwitchRule("leaky sum", .74, threshold, lock, .08, False, True)


def qualifies(row, base):
    return (
        row["event_recall"] >= base["event_recall"] + .015
        and row["f1_1s"] >= base["f1_1s"] - .01
        and row["event_f1"] >= base["event_f1"] - .005
        and row["balanced_accuracy"] >= base["balanced_accuracy"] - .015
        and row["brief_per_min"] <= base["brief_per_min"] + .45
        and row["extra_per_min"] <= base["extra_per_min"] * 1.15
        and row.get("abs_delay_s", 3.) <= base["abs_delay_s"] + .08
        and row["coverage"] >= .97
    )


def rank(row):
    return (
        .35 * row["event_recall"] + .30 * row["f1_1s"] + .20 * row["event_f1"] + .15 * row["balanced_accuracy"],
        -row["extra_per_min"], -row.get("abs_delay_s", 3.),
    )


def describe(key):
    if key[0] == "majority":
        return {"vote": "two of three", "members": [describe(member) for member in key[1]]}
    if key[0] == "incumbent":
        return {"incumbent": True}
    source, evidence, rule = key
    return {"source": source, "evidence": evidence, "switch": asdict(rule)}


def run_recipe(wave, clock, regime, key, focused=False):
    evidence = dict(evidence_bank(wave, clock, regime, focused))[key[1]]
    return announce(wave, evidence, clock, key[2])


def majority(votes):
    values = np.asarray(votes)
    return np.where((values == 0).sum(axis=0) >= 2, 0,
                    np.where((values == 1).sum(axis=0) >= 2, 1, -1))


def run_sources(sources, clock, regime, key, focused=False):
    if key[0] == "majority":
        return majority([run_sources(sources, clock, regime, member, True) for member in key[1]])
    if key[0] == "incumbent":
        source, rule = PUBLISHED[regime]
        return guarded(published_evidence(sources[source], regime), rule)
    return run_recipe(sources[key[0]], clock, regime, key, focused)


def simulate_sources(regime, recipe, wave):
    if recipe[0] == "majority":
        name, _ = PUBLISHED[regime]
        return {key[0] if key[0] != "incumbent" else name: wave for key in recipe[1]}
    return {recipe[0]: wave}


def simulation(regime, recipe, seed, focused=False):
    rng = np.random.default_rng(seed)
    time = np.arange(155 * HZ) / HZ
    paced = np.select((time < 36, time < 62, time < 78, time < 108), (6, 11, 0, 8), default=14)
    phase = (2 * np.pi / (60 * HZ)) * np.cumsum(paced)
    amplitude = np.where((time >= 25) & (time < 36), .075, .19)
    clean = .5 + amplitude * np.sin(phase)
    packet_times = np.r_[0., np.cumsum(rng.uniform(.28, .42, 470))]
    packet_times = packet_times[((packet_times < 94) | (packet_times > 95.6)) & (packet_times < time[-1])]
    packet_wave = np.interp(packet_times, time, clean) + rng.normal(0., .006, len(packet_times))
    packet_wave += .09 * np.exp(-.5 * ((packet_times - 49) / .16) ** 2)
    packet_wave -= .08 * np.exp(-.5 * ((packet_times - 120) / .14) ** 2)
    clock = arrivals(packet_times, time)
    i = np.maximum(0, np.searchsorted(packet_times, time, side="right") - 1)
    wave = np.where(np.isfinite(clock), packet_wave[i], np.nan)
    label = np.where((paced > 0) & (np.cos(phase) > .16), 0,
                     np.where((paced > 0) & (np.cos(phase) < -.16), 1, -1))
    good = time >= 5
    trials = [(1, "simulation", slice(None), Ref(label, good, reference_events(label, good)))]
    result = {}
    for method, direction in (
        ("published", guarded(published_evidence(wave, regime), PUBLISHED[regime][1])),
        ("proposed", run_sources(simulate_sources(regime, recipe, wave), clock, regime, recipe, focused)),
    ):
        result[method] = {
            **score_both(direction, trials), "unknown_on_stale_clock": bool((direction[~np.isfinite(clock)] == -1).all()),
            "hold_turns": len(events(direction[(time >= 64) & (time < 78)], 1, 8, False)),
        }
    return result


def candidate_outputs(sources, clock, regime, focused, consensus):
    if consensus:
        primary, _ = PUBLISHED[regime]
        second, third = ("Recursive tangent PCA, 4/8 s", "Rolling tilt PCA, 16 s") if regime == NO_SETUP else (
            "Paced tilt blend", "10 s | Tilt projection | ridge 0.01"
        )
        options = [("incumbent",), (primary, "published slope evidence",
                                    SwitchRule("threshold", 0., .22, 13, .14, False, False))]
        for source in (primary, second, third):
            options.extend((
                (source, "published slope evidence", SwitchRule("threshold", 0., .28, 12, 0., False, False)),
                (source, "published slope evidence", SwitchRule("adaptive duration", .62, .55, 13, 0., False, False, .45)),
                (source, "published plus 2-packet slope",
                 SwitchRule("adaptive duration", .62, .8, 10, 0., False, False, .45)),
            ))
        predictions = {key: run_sources(sources, clock, regime, key, True) for key in options}
        for members in combinations(options, 3):
            yield ("majority", members), majority([predictions[key] for key in members])
        return
    for source in (DURATION_SOURCES if focused else SOURCES)[regime]:
        wave = sources[source]
        amplitude = signed_scale(wave)
        for label, evidence in evidence_bank(wave, clock, regime, focused):
            scale = noise_scale(evidence)
            for rule in rules(regime, focused):
                yield (source, label, rule), announce(wave, evidence, clock, rule, scale, amplitude)


def compare(data, output, focused=False, consensus=False):
    pilots = read_pilots(data)
    baselines, evaluations, recordings, rows = [], [], [], []
    for i, pilot in enumerate(pilots, 1):
        rec, _, _, _, _, packet, _, origin, markers, _ = pilot
        refs = trial_references(rec, LATER)
        if len(refs) != 35:
            raise ValueError(f"Expected 35 scored trials for pilot {i}")
        clock = arrivals(packet[packet >= markers[0][-2]], rec.time + origin)
        sources = inputs(pilot)
        if focused:
            fixed = sources[NO_SETUP]
            fixed["Tangent and fixed tilt blend"] = blend(fixed["Recursive tangent PCA, 4/8 s"], fixed[FIXED_SOURCE])
        recordings.append((sources, clock, refs))
        baseline, scored = {}, {}
        for regime, (name, guard) in PUBLISHED.items():
            baseline[regime] = score_both(guarded(published_evidence(sources[regime][name], regime), guard), refs)
            candidates = {}
            for key, scored_direction in candidate_outputs(sources[regime], clock, regime, focused, consensus):
                result = score_both(scored_direction, refs)
                candidates[key] = result
                rows.append({"pilot": i, "regime": regime, **describe(key), **result})
            scored[regime] = candidates
            print(f"Pilot {i} {regime}: {len(candidates)} candidates on 35 trials", flush=True)
        baselines.append(baseline)
        evaluations.append(scored)

    results = {}
    for regime in PUBLISHED:
        old = [baseline[regime] for baseline in baselines]
        base = metrics_mean(*old)
        measured = [evaluated[regime] for evaluated in evaluations]
        keys = measured[0].keys() & measured[1].keys()
        pooled = {key: metrics_mean(measured[0][key], measured[1][key]) for key in keys}
        eligible = [key for key, row in pooled.items() if qualifies(row, base)]
        robust = [key for key in eligible if all(qualifies(measured[i][key], old[i]) for i in (0, 1))]
        select = lambda candidates: max(candidates, key=lambda key: (*rank(pooled[key]), repr(key)), default=None)
        best = select(eligible)
        both = select(robust)
        ceiling = select(pooled)
        folds = []
        for i in (0, 1):
            donor = 1 - i
            donor_eligible = [key for key, row in measured[donor].items() if qualifies(row, old[donor])]
            selected = max(donor_eligible, key=lambda key: (*rank(measured[donor][key]), repr(key)), default=None)
            folds.append({"recipe": describe(selected) if selected else "Published incumbent",
                          "metrics": measured[i][selected] if selected else old[i]})
        report = {"incumbent": {"pooled": base, "pilots": old}, "screened": len(keys),
                  "qualified": len(eligible), "qualified_both_pilots": len(robust),
                  "best_unconstrained": {"recipe": describe(ceiling), "pooled": pooled[ceiling]},
                  "transfer": {"pilots": folds, "pooled": metrics_mean(*(fold["metrics"] for fold in folds))}}
        for label, key in (("recommended", both or best), ("pooled_best", best)):
            if key is None:
                report[label] = None
                continue
            inverted = [score_both(run_sources({name: 1. - wave for name, wave in signals[regime].items()},
                                              clock, regime, key, focused), refs)
                        for signals, clock, refs in recordings]
            report[label] = {"recipe": describe(key), "pilots": [m[key] for m in measured],
                             "pooled": pooled[key], "reversed": metrics_mean(*inverted),
                             "simulation": [simulation(regime, key, seed, focused) for seed in (12, 31, 52)]}
        results[regime] = report
    write_table(output / "candidates.csv", rows)
    return results


def run(data, output, focused=False, consensus=False):
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__)
    names = ("benchmark_polar_refinement.py", "benchmark_polar_direction.py", "benchmark_polar_only.py",
             "validate_pilot_breathing.py", "polar_signal_processing.py", "reconstruct_pilot_feedback.py")
    mode = "majority vote" if consensus else "adaptive duration" if focused else "general"
    manifest = {"status": "started", "utc": datetime.now(timezone.utc).isoformat(),
                "python": platform.python_version(), "search": mode,
                "code": {part.name: digest(part) for part in (source, *(source.with_name(n) for n in names))}}
    try:
        paths = sorted(path for path in (data / "xdf-csv").glob("*/*") if path.suffix in (".csv", ".json"))
        paths.append(data / "reconstructed-feedback/reconstruction.json")
        manifest["inputs"] = {str(path.relative_to(data)): digest(path) for path in paths}
        result = compare(data, output, focused, consensus)
        (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n",
                                              encoding="utf-8")
        manifest.update(status="passed", output={name: digest(output / name) for name in
                                                 ("summary.json", "candidates.csv")})
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        manifest["end_utc"] = datetime.now(timezone.utc).isoformat()
        (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--output", type=Path)
    search = cli.add_mutually_exclusive_group()
    search.add_argument("--adaptive-duration", action="store_true")
    search.add_argument("--consensus", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(1):
        name = "polar-direction-consensus" if args.consensus else (
            "polar-direction-duration" if args.adaptive_duration else "polar-direction-recovery"
        )
        run(args.data, args.output or args.data / name, args.adaptive_duration, args.consensus)
