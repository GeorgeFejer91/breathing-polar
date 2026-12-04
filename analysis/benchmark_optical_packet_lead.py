# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay packet timing on optical trunk motion during irregular breaths and holds."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from benchmark_chest_array import (
    WINDOW,
    block_means,
    fixed_scale,
    growth_scores,
    polar_rate_grid,
    tilt_readouts,
)
from benchmark_optical_placement import (
    HOLD_WEARERS,
    HZ,
    MIN_BELT_SPAN_MM,
    MIN_TILT_SPAN,
    SOURCE_HZ,
    quiet_holds,
    shape_frame,
    window,
)
from benchmark_volitional_feedback import OUTCOMES
from reconstruct_pilot_feedback import PACKET_SAMPLES
from scipy.io import loadmat
from score_wearer_control import hold, waveform

IRREGULAR_WEARERS = (3, 4, 6, 7, 8)
DONORS = (1, 2)  # Neither supplied irregular recordings.
SITES = {"middle_center": 1, "lower_center": 2}
METHODS = {
    "no_lead": "vertical",
    "unbounded": "vertical, lead (3, 0.2)",
    "bounded": "vertical, lead (3, 0.2, 0.25)",
}


def patch_levels(markers, site):
    """Gravity projection from four markers. No reference channels enter the readout."""
    grid = markers.reshape(-1, 4, 4, 3)
    row = SITES[site]
    patch = shape_frame(grid[:, row : row + 2, 1:3])
    # World +Z is upward for the recorded supine wearer. No translation is simulated.
    acceleration_mg = 1000 * patch[:, None, :, 2]
    step = SOURCE_HZ // HZ
    clock = np.arange(step - 1, len(grid), step) / SOURCE_HZ
    time, levels, packets = polar_rate_grid(
        acceleration_mg, SOURCE_HZ, clock, packet_samples=PACKET_SAMPLES, quantized=True
    )
    setup = window(time, *WINDOW)
    readouts = tilt_readouts(levels, setup, clock=time, packets=packets)
    span = float(readouts["vertical"][1][0])
    if span < np.rad2deg(MIN_TILT_SPAN):
        raise ValueError("insufficient setup pitch span")
    return time, {name: readouts[key][0][:, 0] for name, key in METHODS.items()}, span


def recording(archive, *, irregular):
    prefix = "Irregular_T" if irregular else "Hold_T"
    wearers = IRREGULAR_WEARERS if irregular else HOLD_WEARERS
    with ZipFile(archive) as source:
        for member in sorted(source.namelist()):
            if Path(member).suffix.lower() != ".mat":
                continue
            trial = int(Path(member).stem.removeprefix(prefix))
            with source.open(member) as file:
                data = loadmat(file, variable_names=("vicon_s", "mp36_s"))
            markers, biopac = data["vicon_s"], data["mp36_s"]
            rec = {"trial": trial, "wearer": wearers[trial - 1], "patches": {}}
            if markers.shape != (60, biopac.shape[1]):
                yield {**rec, "reason": "unexpected marker count or sample alignment"}
                continue
            xyz = markers.T.reshape(-1, 20, 3)
            ref = biopac[1] if irregular else xyz[:, 18:, 2].mean(axis=1)
            block_ref = block_means(ref, SOURCE_HZ // HZ)
            bouts = [] if irregular else quiet_holds(biopac[0], biopac[3])
            for site in SITES:
                try:
                    time, readouts, span = patch_levels(xyz[:, :16], site)
                    reference, ref_span = fixed_scale(
                        block_ref[-len(time) :], window(time, *WINDOW)
                    )
                    if not irregular and ref_span < MIN_BELT_SPAN_MM:
                        raise ValueError(
                            "too little optical belt displacement in setup"
                        )
                except ValueError as exc:
                    rec["patches"][site] = {"reason": str(exc)}
                    continue
                rec["patches"][site] = {
                    "time": time,
                    "levels": readouts,
                    "reference": reference,
                    "span_deg": span,
                    "bouts": bouts,
                    "reference_span": float(ref_span),
                }
            yield rec


def donor_polarities(holds):
    """Use one vote per donor and site, independent of all evaluation wearers."""
    result = {}
    for site in SITES:
        votes = []
        for wearer in DONORS:
            values = []
            for rec in holds:
                data = rec["patches"].get(site)
                if rec["wearer"] == wearer and data and "reason" not in data:
                    setup = window(data["time"], *WINDOW)
                    r = waveform(
                        data["reference"][setup], data["levels"]["no_lead"][setup]
                    )
                    if r["signed_r"] is not None:
                        values.append(r["signed_r"])
            if not values:
                raise ValueError(
                    f"No usable polarity observation for donor {wearer}, {site}"
                )
            votes.append(float(np.median(values)))
        result[site] = {"sign": -1 if np.median(votes) < 0 else 1, "donor_r": votes}
    return result


def hold_scores(time, ref, pred, start, stop):
    before = window(time, start - 3.5, start - 1.5)
    plateau = window(time, start + 1.5, start + 5.5)
    after = window(time, stop + 1.5, stop + 3.5)
    context = window(time, start - 3.5, stop + 3.5)
    first_second = window(time, start, start + 1)
    level = hold(time[plateau], ref[plateau], pred[plateau])
    changes = []
    for left, right in ((before, plateau), (plateau, after)):
        delta = np.median(ref[right]) - np.median(ref[left])
        gain = (
            (np.median(pred[right]) - np.median(pred[left])) / delta
            if abs(delta) >= 0.1
            else None
        )
        changes.append((float(delta), None if gain is None else float(gain)))
    return {
        "r": waveform(ref[context], pred[context])["signed_r"],
        "first_second_mae": float(
            np.mean(np.abs(pred[first_second] - ref[first_second]))
        ),
        "plateau_mae": level["level_mae"],
        "plateau_drift_error": abs(
            level["signed_drift"] - level["reference_signed_drift"]
        ),
        "entry_change": changes[0][0],
        "entry_gain": changes[0][1],
        "release_gain": changes[1][1],
    }


def first_hold_setup(data):
    """Two-point calibration from instructed windows, independently for each stream."""
    if not data["bouts"]:
        raise ValueError("no qualifying setup hold")
    start, stop = data["bouts"][0]
    time = data["time"]
    before = window(time, start - 6, start - 1.5)
    held = window(time, start + 1.5, start + 5.5)
    reference = data["reference"]
    base = data["levels"]["no_lead"]
    ref_base, level_base = (np.median(wave[before]) for wave in (reference, base))
    ref_change, level_change = (
        np.median(wave[held]) - zero
        for wave, zero in ((reference, ref_base), (base, level_base))
    )
    if abs(ref_change) * data["reference_span"] < MIN_BELT_SPAN_MM:
        raise ValueError("insufficient belt marker travel during the setup hold")
    if abs(level_change) * data["span_deg"] < np.rad2deg(MIN_TILT_SPAN):
        raise ValueError("insufficient change in pitch during the setup hold")
    current = (base - level_base) / level_change
    change = (data["levels"]["unbounded"] - base) / level_change
    return {
        **data,
        "reference": (reference - ref_base) / ref_change,
        "levels": {
            "no_lead": current,
            "unbounded": current + change,
            "bounded": current + np.clip(change, -0.25, 0.25),
        },
        "bouts": [b for b in data["bouts"][1:] if b[0] - 3.5 >= stop],
    }


def scores(records, polarities, *, irregular, anchored=False):
    rows = []
    exclusions = []
    for rec in records:
        wearer = rec["wearer"]
        if wearer in DONORS:
            continue
        patches = rec["patches"].copy()
        if anchored:
            for site, data in rec["patches"].items():
                if "reason" not in data:
                    try:
                        patches[site] = first_hold_setup(data)
                    except ValueError as exc:
                        patches[site] = {"reason": str(exc)}
        issues = {
            site: data["reason"] for site, data in patches.items() if "reason" in data
        }
        if "reason" in rec or issues:
            exclusions.append(
                {"trial": rec["trial"], "reason": rec.get("reason", issues)}
            )
            continue
        count_before = len(rows)
        for site, data in patches.items():
            time, ref = data["time"], data["reference"]
            evaluation = time >= WINDOW[1]
            for method, wave in data["levels"].items():
                pred = wave if anchored else polarities[site]["sign"] * wave
                key = {
                    "trial": rec["trial"],
                    "wearer": wearer,
                    "site": site,
                    "method": method,
                }
                if irregular:
                    names = (
                        *(name.replace("vernier", "reference") for name in OUTCOMES),
                        "smaller_rise_gain",
                        "smaller_fall_gain",
                    )
                    values = growth_scores(ref[evaluation], pred[evaluation, None])[0]
                    rows.append(
                        {
                            **key,
                            "scores": dict(zip(names, values.tolist(), strict=True)),
                        }
                    )
                else:
                    for start, stop in data["bouts"]:
                        if start - 3.5 < WINDOW[1]:
                            continue
                        rows.append(
                            {
                                **key,
                                "start_s": start,
                                "stop_s": stop,
                                "scores": hold_scores(time, ref, pred, start, stop),
                            }
                        )
        if not irregular and len(rows) == count_before:
            exclusions.append(
                {"trial": rec["trial"], "reason": "no later qualifying hold"}
            )
    return rows, exclusions


def summary(rows):
    grouped = {}
    for site in SITES:
        for method in METHODS:
            sample = [r for r in rows if r["site"] == site and r["method"] == method]
            if not sample:
                continue
            wearers = sorted({r["wearer"] for r in sample})
            stats = {}
            for metric in sample[0]["scores"]:
                per_wearer = []
                for wearer in wearers:
                    values = [
                        r["scores"][metric]
                        for r in sample
                        if r["wearer"] == wearer and r["scores"][metric] is not None
                    ]
                    if values:
                        per_wearer.append(np.median(values))
                stats[metric] = float(np.median(per_wearer)) if per_wearer else None
            result = {
                "observations": len(sample),
                "wearers": len(wearers),
                "median": stats,
            }
            if "entry_change" in stats:
                changes = np.array([s["scores"]["entry_change"] for s in sample])
                result.update(
                    entered_higher=int(sum(changes >= 0.1)),
                    entered_lower=int(sum(changes <= -0.1)),
                )
            grouped[f"{site}/{method}"] = result
    return grouped


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("holds", type=Path)
    cli.add_argument("irregular", type=Path)
    args = cli.parse_args()
    holds = list(recording(args.holds, irregular=False))
    polarities = donor_polarities(holds)
    result = {"donor_polarities": polarities}
    for name, records in (
        ("holds", holds),
        ("holds_with_first_hold_setup", holds),
        ("irregular", recording(args.irregular, irregular=True)),
    ):
        rows, exclusions = scores(
            records,
            polarities,
            irregular=name == "irregular",
            anchored=name == "holds_with_first_hold_setup",
        )
        result[name] = {
            "summary": summary(rows),
            "exclusions": exclusions,
            "events": rows,
        }
    admitted = {
        (r["trial"], r["start_s"])
        for r in result["holds_with_first_hold_setup"]["events"]
    }
    result["holds_matched_to_first_hold_setup"] = summary(
        [r for r in result["holds"]["events"] if (r["trial"], r["start_s"]) in admitted]
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
