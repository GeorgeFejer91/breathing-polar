# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Select a single chest position from Polar-like setup data and score it later."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_chest_array import (
    DEVELOPMENT,
    LOWER_MIDLINE,
    RESERVED,
    SOURCE_EXCLUSIONS,
    WINDOW,
    paired_depth_correlations,
    site,
)
from benchmark_chest_array_posture_placement import (
    ARRAY_AXES,
    NEARBY,
    TILT_DEG,
    prepare_sites,
)
from benchmark_lower_site_posture_budget import hold_check, waveform
from benchmark_volitional_feedback import OUTCOMES, vernier_scores
from polar_packet_readout import SMOOTHING_S
from polar_signal_processing import HZ, ema
from reconstruct_pilot_feedback import previous_indices
from threadpoolctl import threadpool_limits

BREATH_BAND = (0.10, 0.65)
NOISE_FLOOR_RAD = 0.001


def setup_quality(along, sideways):
    """Use the weaker of two equally long checks of breath-direction motion."""
    halves = np.stack((along, sideways)).reshape(2, 2, -1)
    window = np.hanning(halves.shape[-1])
    centered = halves - (halves @ window / window.sum())[..., None]
    power = abs(np.fft.rfft(centered * window)) ** 2
    power[..., 1:-1] *= 2
    power /= len(window) * (window @ window)
    frequencies = np.fft.rfftfreq(len(window), 1 / HZ)
    breath = (frequencies >= BREATH_BAND[0]) & (frequencies <= BREATH_BAND[1])
    signal = power[0][:, breath].sum(axis=-1)
    other = power[0][:, ~breath].sum(axis=-1) + power[1].sum(axis=-1)
    return float(np.sqrt(np.min(signal / (other + NOISE_FLOOR_RAD**2))))


def choose_site(scores):
    return max(scores, key=lambda pose: (scores[pose], pose == LOWER_MIDLINE))


def placement_ranking(model, time, stamps, packets):
    setup = (time >= WINDOW[0]) & (time < WINDOW[1])
    settled = ema(packets[previous_indices(stamps, time)], SMOOTHING_S)[setup]
    center = np.asarray(model.center)
    tangent = np.asarray(model.tangent)
    normal = np.cross(center, tangent)
    along = np.arctan2(settled @ tangent, settled @ center)
    sideways = np.arctan2(settled @ normal, settled @ center)
    return model.high_angle - model.low_angle, setup_quality(along, sideways)


def evaluate_site(record, polarity):
    model, time, reference, stamps, packets = record
    use = (time >= WINDOW[1]) & (time < time[-1] - 1)
    wave = 0.5 + polarity * (waveform(model, time, stamps, packets)[use] - 0.5)
    belt = reference[use]
    scores = dict(zip(OUTCOMES, vernier_scores(belt, wave[:, None])[0], strict=True))
    challenges = [
        hold_check(model, 0, sign * TILT_DEG, held, step, axis=axis)
        for axis in ARRAY_AXES.values()
        for sign in (-1, 1)
        for held, step in ((1.35, 0.12), (-0.35, -0.12))
    ]
    return {
        **scores,
        "depth_r_rise_fall": paired_depth_correlations(belt, wave),
        "joint_simulated_passes": sum(
            check["joint_hold_pass"] and check["adjustment_in_range"]
            for check in challenges
        ),
    }


def report(folder):
    all_subjects = (*DEVELOPMENT, *RESERVED, *SOURCE_EXCLUSIONS)
    recordings = {i: prepare_sites(folder, i) for i in all_subjects}
    fixed_sign = {}
    for location in range(16):
        correlations = []
        for p in DEVELOPMENT:
            if location not in recordings[p]:
                continue
            model, time, belt, stamps, packets = recordings[p][location]
            use = (time >= WINDOW[1]) & (time < time[-1] - 1)
            correlations.append(
                np.corrcoef(belt[use], waveform(model, time, stamps, packets)[use])[
                    0, 1
                ]
            )
        if correlations:
            fixed_sign[location] = np.copysign(1, np.median(correlations))
    summaries = {}
    for p in all_subjects:
        ranks = {
            k: placement_ranking(row[0], row[1], row[3], row[4])
            for k, row in recordings[p].items()
            if k in NEARBY and k in fixed_sign
        }
        measured = {
            k: evaluate_site(record, fixed_sign[k])
            for k, record in recordings[p].items()
            if k in fixed_sign
        }
        choices = {
            "fixed lower midline": LOWER_MIDLINE,
            "widest setup range": choose_site(
                {k: scored[0] for k, scored in ranks.items()}
            ),
            "clearest in both setup halves": choose_site(
                {k: scored[1] for k, scored in ranks.items()}
            ),
            "best nearby site in hindsight": choose_site(
                {k: measured[k]["r"] for k in ranks}
            ),
            "best of all sites in hindsight": choose_site(
                {k: scored["r"] for k, scored in measured.items()}
            ),
        }
        summaries[p] = {
            label: {"site": site(k), **measured[k]} for label, k in choices.items()
        }
    result = {}
    for label, people in (
        ("development", DEVELOPMENT),
        ("reserved", RESERVED),
        ("including_source_exclusions", (*RESERVED, *SOURCE_EXCLUSIONS)),
    ):
        result[label] = {}
        for choice in summaries[people[0]]:
            rows = [summaries[i][choice] for i in people]
            correlations = [row["r"] for row in rows]
            result[label][choice] = {
                **{
                    metric: np.median([row[metric] for row in rows])
                    for metric in OUTCOMES
                },
                "depth_r_rise_fall": np.nanmedian(
                    np.array([row["depth_r_rise_fall"] for row in rows], dtype=float),
                    axis=0,
                ).tolist(),
                "sites": [row["site"] for row in rows],
                "individual_r": correlations,
                "wearers_with_r_at_least_0p90": int(
                    np.count_nonzero(np.array(correlations) >= 0.90)
                ),
                "joint_simulated_passes": sum(
                    row["joint_simulated_passes"] for row in rows
                ),
                "joint_simulated_cases": len(rows) * 4 * len(ARRAY_AXES),
            }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "directory", type=Path, help="directory with the original Munck v2 MAT files"
    )
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.directory), indent=2, allow_nan=False))
