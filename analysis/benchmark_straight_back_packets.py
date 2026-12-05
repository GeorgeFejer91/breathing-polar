# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pandas==3.0.1", "pyxdf==1.17.5", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Replay the straight back strap through live Polar readouts during packet delays and loss."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_circumference_linkage import ROTOR_RADIUS_MM
from benchmark_linkage_packets import NS, READOUTS, replay_packets, simulated_packets
from benchmark_optical_linkage import transmitted_travel
from benchmark_standing_chest_depth import (
    DATASET,
    DT,
    clean,
    paired_trial,
    previous_sample,
    summarize,
)
from benchmark_standing_strap import summarize_transport
from benchmark_straight_back_reversals import (
    CHANGE_THRESHOLD_MM,
    HOLD_TICKS,
    PREPARE_TICKS,
    motion_blocks,
    trial_profiles,
)
from benchmark_straight_back_support import AXLES, DRIVE, cohorts, select_axis
from benchmark_torso_span_placement import control_score
from check_polar_linkage import level_to_mm
from threadpoolctl import threadpool_limits

ARRIVAL = ("regular", "jitter", "loss")
RATES = (100, 200)
PACKET_SAMPLES = 36
UPDATE_HZ = 10
TRANSITION = (PREPARE_TICKS + HOLD_TICKS) * DT
ANCHORS = DRIVE.position(np.array([-4.0, 0, 4.0]))
PLAY_MM = 0.10
SUPPORT_TRANSFER = 0.25
STANDING_ARRIVAL = ("regular", "jitter")
STANDING_PRIMARY_RATE = 200
LEAD_FRACTIONS = (0.25, 0.50, 0.75)
STANDING_READOUTS = (
    *READOUTS,
    *(f"live lead {weight:.0%}" for weight in LEAD_FRACTIONS),
)
STANDING_MODES = (
    "optical width",
    *(
        f"{rate} Hz {schedule} {name}"
        for rate in RATES
        for schedule in STANDING_ARRIVAL
        for name in STANDING_READOUTS
    ),
)
STANDING_FIELDS = (
    "waveform_r",
    "depth_r",
    "phase_locking",
    "fall_gain",
    "peak_mae",
    "trough_mae",
)


def delivery_clock(endpoints, schedule, transition):
    clock = endpoints / NS
    kept = np.ones(len(clock), dtype=bool)
    if schedule == "regular":
        return kept, clock
    # Repeat delays shorter than the minimum interval so arrivals remain ordered.
    delays = np.resize([0.02, 0.07, 0.16, 0.06, 0.03], len(clock))
    if schedule == "loss":
        kept = (clock < transition - 0.1) | (clock >= transition + 0.85)
    return kept, (clock + delays)[kept]


def modeled_travel(
    displacement, support, *, play=PLAY_MM, tilt_transfer=SUPPORT_TRANSFER
):
    valid = np.isfinite(displacement) & np.isfinite(support)
    travel = np.full(len(displacement), np.nan)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, stop in edges.reshape(-1, 2):
        sent = transmitted_travel(
            DRIVE.position(displacement[start:stop]), play, relaxation=0
        )
        travel[start:stop] = (
            sent + ROTOR_RADIUS_MM * tilt_transfer * support[start:stop]
        )
    return travel


def measure_travel(
    apparent_travel,
    anchors,
    rate,
    phase,
    schedule,
    transition=None,
    *,
    replay=replay_packets,
):
    # Reuse the most recent 50 Hz input to construct the 100 Hz model source.
    calibration, t, packets = simulated_packets(
        np.repeat(apparent_travel, 2), anchors, rate, PACKET_SAMPLES, phase
    )
    clock = np.arange(round(len(apparent_travel) * DT * UPDATE_HZ)) / UPDATE_HZ
    observed = np.isfinite(packets).all(axis=(1, 2))
    keep, receipts = delivery_clock(t, schedule, transition)
    available = keep & observed
    levels = replay(
        calibration,
        rate,
        t[available] + NS,
        receipts[observed[keep]],
        packets[available],
        clock,
    )
    return clock, DRIVE.distance(level_to_mm(levels, anchors))


def measure(
    displacement, support, rate, phase, schedule, transition, *, replay=replay_packets
):
    return measure_travel(
        modeled_travel(displacement, support),
        ANCHORS,
        rate,
        phase,
        schedule,
        transition,
        replay=replay,
    )


def standing_readouts(outputs):
    readouts = dict(zip(READOUTS, outputs.T, strict=True))
    direct, lead = readouts["live direct"], readouts["live lead"]
    readouts.update(
        {
            f"live lead {weight:.0%}": direct + weight * (lead - direct)
            for weight in LEAD_FRACTIONS
        }
    )
    return readouts


def standing_waves(
    time,
    displacement,
    support,
    anchors,
    phase,
    *,
    observe=measure_travel,
    label_outputs=standing_readouts,
    rates=RATES,
):
    travel = modeled_travel(displacement, support)
    waves = {"optical width": displacement}
    grid = np.round(time, 9)
    for rate in rates:
        for schedule in STANDING_ARRIVAL:
            ticks, outputs = observe(travel, anchors, rate, phase, schedule)
            waves.update(
                {
                    f"{rate} Hz {schedule} {name}": previous_sample(ticks, output, grid)
                    for name, output in label_outputs(outputs).items()
                }
            )
    return waves


def standing_setup(track, axis, setup_transfer):
    setup = modeled_travel(
        track["setup_input"],
        track["setup_angle"][:, axis],
        tilt_transfer=setup_transfer,
    )
    anchors = np.nanquantile(setup, [0.05, 0.50, 0.95])
    heights = DRIVE.distance(anchors)
    return anchors, (float(heights[1]), float(np.ptp(heights)))


def standing_scores(
    people,
    axis,
    *,
    build_waves=standing_waves,
    modes=STANDING_MODES,
    setup_transfer=SUPPORT_TRANSFER,
    motion_columns=None,
):
    records = {}
    for wearer, track in people.items():
        anchors, scale = standing_setup(track, axis, setup_transfer)
        scales = {
            **dict.fromkeys(modes, scale),
            "optical width": (0.0, track["span"]),
            "reference": track["reference_scale"],
        }
        trials = {}
        for index, (time, displacement, angles, sync, _, reference) in enumerate(
            track["trials"]
        ):
            phase = index % 3 * (PACKET_SAMPLES // 3)
            support = angles[:, axis if motion_columns is None else motion_columns]
            waves = build_waves(time, displacement, support, anchors, phase)
            if trial := paired_trial(
                (time, waves, sync),
                reference,
                match_waveforms=True,
                step_signals=waves,
                phase_calibration=scales,
            ):
                trials[index] = trial
        if trials:
            records[wearer] = {"trials": trials, "scales": scales, "setup_sign": {}}
    return summarize_standing(records, modes)


def summarize_standing(records, modes):
    if not records:
        raise ValueError("No paired standing motion and spirometry trials")
    result = summarize(records, required=modes, outputs=modes, oriented_sites=())
    scores = {}
    for name, row in result.items():
        score = {
            "waveform_r": row["median_trial_waveform_r"]["median"],
            "depth_r": row["depth_r"]["median"],
            **summarize_transport(records, name, outputs=modes),
            "expirations": row["covered_expirations"],
            "wearers_at_r_0p90": sum(
                value["median_trial_waveform_r"] >= 0.90
                for value in row["per_person"].values()
            ),
        }
        if all(
            score[field] is not None and np.isfinite(score[field])
            for field in STANDING_FIELDS
        ):
            score["control_score"] = control_score(score)
        scores[name] = score
    return {
        "wearers": len(records),
        "trials": sum(len(v["trials"]) for v in records.values()),
        "readouts": scores,
    }


def select_standing_readout(scores):
    def worst_score(readout):
        return min(
            scores.get(f"{STANDING_PRIMARY_RATE} Hz {schedule} {readout}", {}).get(
                "control_score", -np.inf
            )
            for schedule in STANDING_ARRIVAL
        )

    selected = max(STANDING_READOUTS, key=worst_score)
    if not np.isfinite(worst_score(selected)):
        raise ValueError(
            "No complete development scores for standing readout selection"
        )
    return selected


def standing_report(root):
    development, held_out = cohorts(root)
    axis = select_axis(development)
    training = standing_scores(development, axis)
    selected = select_standing_readout(training["readouts"])
    return clean(
        {
            "source": DATASET,
            "axle_degrees_from_front_to_back": AXLES[axis],
            "primary_rate_hz": STANDING_PRIMARY_RATE,
            "development_selected_readout": selected,
            "development": training,
            "held_out": standing_scores(held_out, axis),
        }
    )


def sustained_starts(crosses, count):
    if len(crosses) < count:
        return np.empty(0, dtype=int)
    return np.flatnonzero(
        np.lib.stride_tricks.sliding_window_view(crosses, count).all(axis=1)
    )


def score_transport(
    clock, moved, held, direction, *, update_hz=UPDATE_HZ, assess_full_hold=False
):
    before = (clock >= TRANSITION - 1) & (clock < TRANSITION)
    after = clock >= clock[-1] - (1 - 1 / update_hz) - 1e-8
    first_two = (clock >= TRANSITION) & (clock < TRANSITION + 2)
    # Keep the original three-update criterion at 10 Hz (200 ms of support).
    count = int(np.ceil(0.20 * update_hz)) + 1
    moved_delta = direction * (moved - np.median(moved[before]))
    held_delta = held - np.median(held[before])
    crosses = (clock >= TRANSITION) & (moved_delta >= CHANGE_THRESHOLD_MM)
    stable = sustained_starts(crosses, count)
    response = float(clock[stable[0] + count - 1] - TRANSITION) if stable.size else None
    false_early = False
    first_second = (clock >= TRANSITION) & (clock <= TRANSITION + 1)
    for sign in (-1, 1):
        false_crosses = sign * held_delta[first_second] >= CHANGE_THRESHOLD_MM
        false_early |= bool(len(sustained_starts(false_crosses, count)))
    result = {
        "response_s": response,
        "available_first_2s": float(np.isfinite(moved[first_two]).mean()),
        "seen": np.median(moved_delta[after]) >= CHANGE_THRESHOLD_MM,
        "early": response is not None and response <= 1,
        "false_early": false_early,
        "false_step": abs(np.median(held_delta[after])) >= CHANGE_THRESHOLD_MM,
    }
    if assess_full_hold:
        control = held_delta[clock >= TRANSITION]
        false_during_hold = any(
            len(sustained_starts(sign * control >= CHANGE_THRESHOLD_MM, count))
            for sign in (-1, 1)
        )
        covered = np.isfinite(moved_delta[clock >= TRANSITION - 1]).all()
        covered = covered and np.isfinite(held_delta[clock >= TRANSITION - 1]).all()
        result.update(
            full_hold_coverage=covered,
            false_during_hold=false_during_hold,
            paired_pass=(
                covered
                and result["seen"]
                and result["early"]
                and not (result["false_step"] or false_during_hold)
            ),
            settled_signed_mm=float(np.median(moved_delta[after])),
        )
    return result


def reversals(
    blocks,
    rate,
    schedule,
    *,
    observe=measure,
    names=READOUTS,
    update_hz=UPDATE_HZ,
    assess_full_hold=False,
):
    rows = {name: [] for name in names}
    for index, support in enumerate(blocks):
        phase = index % 3 * (PACKET_SAMPLES // 3)
        for _, direction, moved, held in trial_profiles():
            clock, moved_output = observe(
                moved, support, rate, phase, schedule, TRANSITION
            )
            _, held_output = observe(held, support, rate, phase, schedule, TRANSITION)
            for name, a, b in zip(names, moved_output.T, held_output.T, strict=True):
                rows[name].append(
                    score_transport(
                        clock,
                        a,
                        b,
                        direction,
                        update_hz=update_hz,
                        assess_full_hold=assess_full_hold,
                    )
                )
    summary = {}
    for name, scores in rows.items():
        responses = [r["response_s"] for r in scores if r["response_s"] is not None]
        summary[name] = {
            "reversals": len(scores),
            "settled_steps": sum(r["seen"] for r in scores),
            "responses_by_1s": sum(r["early"] for r in scores),
            "false_responses_by_1s": sum(r["false_early"] for r in scores),
            "false_settled_steps": sum(r["false_step"] for r in scores),
            "median_response_s": float(np.median(responses)) if responses else None,
            "mean_availability_first_2s": float(
                np.mean([r["available_first_2s"] for r in scores])
            ),
        }
        if assess_full_hold:
            covered = [r for r in scores if r["full_hold_coverage"]]
            summary[name].update(
                pairs_with_full_hold_coverage=len(covered),
                false_steps_during_hold=sum(r["false_during_hold"] for r in covered),
                pairs_passing=sum(r["paired_pass"] for r in scores),
                minimum_settled_signed_mm=min(
                    (r["settled_signed_mm"] for r in covered), default=None
                ),
            )
    return summary


def box(rate, schedule, *, observe=measure, names=READOUTS):
    clock = np.arange(0, 18, DT)
    # A two-second lead-in followed by a four-second rise, hold, fall and hold.
    path = np.interp(clock, [0, 2, 6, 10, 14, 18], [-12, -12, 12, 12, -12, -12])
    holds = []
    for begin, height in ((6, 12), (14, -12)):
        counts = {name: [] for name in names}
        for phase in (0, PACKET_SAMPLES // 3, 2 * PACKET_SAMPLES // 3):
            t, outputs = observe(
                path, np.zeros_like(path), rate, phase, schedule, begin
            )
            for name, output in zip(names, outputs.T, strict=True):
                entry = output[(t >= begin) & (t < begin + 2)]
                tail = output[(t >= begin + 2) & (t < begin + 4)]
                counts[name].append(
                    (
                        int(np.count_nonzero(~np.isfinite(entry))),
                        np.max(abs(tail - height)),
                        np.ptp(tail),
                    )
                )
        readouts = {}
        for name, scores in counts.items():
            missing, error, movement = np.asarray(scores).T
            readouts[name] = {
                "missing_first_2s_ticks": [int(min(missing)), int(max(missing))],
                "worst_last_2s_error_mm": float(max(error)),
                "worst_last_2s_range_mm": float(max(movement)),
            }
        holds.append({"command_mm": height, "readouts": readouts})
    return holds


def report(root):
    development, held_out = cohorts(root)
    axis = select_axis(development)
    blocks = [
        block for track in held_out.values() for block in motion_blocks(track, axis)
    ]
    if not blocks:
        raise ValueError("No complete eight-second standing motion blocks")
    return clean(
        {
            "source": DATASET,
            "motion_blocks": len(blocks),
            "held_out_people": len(held_out),
            "axle_degrees_from_front_to_back": AXLES[axis],
            "packets": {
                str(rate): {
                    schedule: {
                        "reversals": reversals(blocks, rate, schedule),
                        "box": box(rate, schedule),
                    }
                    for schedule in ARRIVAL
                }
                for rate in RATES
            },
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--standing-waveforms", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        evaluate = standing_report if args.standing_waveforms else report
        print(json.dumps(evaluate(args.data), indent=2, allow_nan=False))
