# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Follow a frozen 3-D path through the wearer's two paced Polar setup breaths."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_motion_agreement import METRICS, paced_scores
from benchmark_paired_breaths import reserved_depth_by_pilot
from benchmark_paired_deviations import released_estimates
from benchmark_polar_correlation import load_trials
from benchmark_polar_only import packet_grid, spans
from benchmark_timing_repeatability import score_timelines
from polar_gravity_correction import remove_direction
from polar_repeat_setup import HZ, lag_deltas, smooth_rows, two_cycle_scale, unit
from polar_setup_tempo import HOLD, normal_center_shift, tempo_fits
from polar_stage_centers import PauseSetupTracker
from reconstruct_pilot_feedback import ROOT
from threadpoolctl import threadpool_limits

PARENT, CHORD, ARC = METHODS = (
    "normal midpoint",
    "two-endpoint chord",
    "five-point arc",
)


def setup_knots(orientation, cue):
    """Average directions inside five equally wide instruction-height bins, weighting cycles equally."""
    orientation = np.asarray(orientation)
    cue = np.asarray(cue)
    if (
        orientation.shape != (20 * HZ, 3)
        or cue.shape != (20 * HZ,)
        or not np.isfinite(orientation).all()
        or not np.isfinite(cue).all()
    ):
        raise ValueError(
            "Both ten-second setup cycles require finite directions and instruction"
        )
    bins = np.digitize(cue, np.linspace(-0.25, 0.25, 6)[1:-1]).reshape(2, 10 * HZ)
    breaths = orientation.reshape(2, 10 * HZ, 3)
    result = []
    for group in range(5):
        if not (bins == group).any(axis=1).all():
            raise ValueError(
                "Every instruction bin must be represented in both setup breaths"
            )
        result.append(
            unit(
                np.mean(
                    [
                        b[g == group].mean(axis=0)
                        for b, g in zip(breaths, bins, strict=True)
                    ],
                    axis=0,
                )
            )
        )
    return np.stack(result)


def path_coordinate(points, knots):
    """Signed chordal arclength of the closest projection, with two unrestricted outer rays."""
    offsets = points[:, None] - knots[:-1]
    segment = np.diff(knots, axis=0)
    lengths = np.linalg.norm(segment, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 1e-10):
        raise ValueError("Cannot project on collapsed setup segments")
    tangents = segment / lengths[:, None]
    along = np.sum(offsets * tangents, axis=2)
    along[:, 1:] = np.maximum(0, along[:, 1:])
    along[:, :-1] = np.minimum(lengths[:-1], along[:, :-1])
    residual = offsets - along[:, :, None] * tangents
    closest = np.argmin(np.sum(residual**2, axis=2), axis=1)
    position = (
        along[np.arange(len(points)), closest]
        + np.r_[0, np.cumsum(lengths[:-1])][closest]
    )
    return position


def readouts(
    packet, xyz, setup, clock, rest_period, cue_start, normal_start, normal_end
):
    if normal_start < cue_start or normal_end < normal_start + 20:
        raise ValueError("The completed normal calibration must include two breaths")
    stage = PauseSetupTracker.fit(packet, xyz, setup, clock, rest_period, cue_start)
    grid, fresh, _ = packet_grid(packet, xyz, clock)
    orientation = np.full_like(grid, np.nan)
    for part in spans(fresh):
        body = remove_direction(grid[part], stage.axis, stage.radius, 1)
        orientation[part] = unit(smooth_rows(body))
    points = (orientation @ stage.tangent - stage.center) / stage.scale
    parent = np.full(len(clock), np.nan)
    for part in spans(fresh):
        parent[part] = 0.5 + stage.pause_gain * (
            points[part] @ stage.direction
            + lag_deltas(points[part]) @ stage.pause_taps
            - stage.pause_center
        )
    cued = (clock >= cue_start) & (clock < cue_start + 20)
    expected = 0.25 * np.sin(0.2 * np.pi * (clock[cued] - cue_start))
    knots = setup_knots(orientation[cued], expected)
    chord = np.linalg.norm(knots[-1] - knots[0])
    lengths = np.linalg.norm(np.diff(knots, axis=0), axis=1)
    diagnostics = {
        "chord_length": float(chord),
        "path_length": float(sum(lengths)),
        "segment_lengths": lengths.tolist(),
        "normal_shifts": {},
    }
    segments = unit(np.diff(knots, axis=0))
    diagnostics["turn_angles_deg"] = np.degrees(
        np.arccos(np.clip(np.sum(segments[:-1] * segments[1:], axis=1), -1, 1))
    ).tolist()
    outputs = {PARENT: parent}
    for name, path in ((CHORD, knots[[0, -1]]), (ARC, knots)):
        location = path_coordinate(orientation, path)
        if name == ARC:
            # At a corner, normal-plane motion can leave the nearest point exactly fixed.
            at_corner = np.abs(location[:, None] - np.cumsum(lengths)[:-1]) < 1e-12
        location = location / stage.scale
        coords = np.column_stack((location, points[:, 1]))
        taps = tempo_fits(coords[cued], expected, np.array([1.0, 0.0]))[HOLD]
        raw = np.full(len(clock), np.nan)
        for part in spans(fresh):
            raw[part] = location[part] + lag_deltas(coords[part]) @ taps
        gain, midpoint = two_cycle_scale(raw[cued], expected)
        if gain is None:
            raise ValueError("The paced setup did not give a resolved tilt excursion")
        outputs[name] = 0.5 + gain * (raw - midpoint)
    normal = (clock >= normal_start) & (clock < normal_start + 20)
    normal_cue = 0.25 * np.sin(0.2 * np.pi * (clock[normal] - normal_start))
    for name, levels in outputs.items():
        shift = normal_center_shift(levels[normal], normal_cue)
        outputs[name] = np.where(clock >= normal_end, levels + shift, np.nan)
        diagnostics["normal_shifts"][name] = shift
    return outputs, diagnostics, at_corner


def report(data, replay):
    trials = [t for t in load_trials(replay) if t.repeat >= 3]
    released, cols = released_estimates(replay, trials)
    attempts, setup = {}, {}
    metrics = (*METRICS, "upper_mae_at_vernier_peak", "lower_mae_at_vernier_trough")

    def from_timeline(tl, pilot):
        normal = next(w for w in tl.windows if w[1] == "normal")
        waves, setup[pilot], at_corner = readouts(
            tl.packet,
            tl.xyz,
            tl.range_setup,
            tl.clock,
            tl.periods["pre_baseline"],
            tl.windows[0][-2],
            normal[-2],
            normal[-1],
        )
        local = [t for t in trials if t.pilot == pilot and t.number > normal[0]]
        ticks_by_trial = tl.trial_indices(local)
        counts = np.zeros(3, dtype=int)
        total = 0
        longest = {"ticks": 0, "trial": None, "first_tick_ms": None}
        for t in local:
            key = pilot, t.number
            ticks = ticks_by_trial[t.number]
            attempts[key] = {m: w[ticks] for m, w in waves.items()}
            if not np.allclose(
                attempts[key][PARENT],
                released[key][:, cols.index("control_stage_normal_center")],
                atol=5.1e-7,
                rtol=0,
                equal_nan=True,
            ):
                raise ValueError("Normal midpoint differs from the published readout")
            if t.repeat < 5:
                continue
            mask = at_corner[ticks[t.score_span]]
            total += len(mask)
            counts += mask.sum(axis=0)
            for corner in mask.T:
                for part in spans(corner):
                    length = int(part.stop - part.start)
                    if length > longest["ticks"]:
                        longest = {
                            "ticks": length,
                            "trial": t.number,
                            "first_tick_ms": int(
                                t.elapsed_ms[t.score_span][part.start]
                            ),
                        }
        setup[pilot]["reserved_corner_visits"] = {
            "ticks": total,
            "corner_ticks": counts.tolist(),
            "longest": longest,
        }
        return waves

    result = score_timelines(
        data, replay, from_timeline, METHODS, metrics=metrics, reserved_only=True
    )
    # Two rep-3 trials precede Pilot 1's first normal setup. Rep-4 covers those cells.
    development = [
        t for t in trials if t.repeat in (3, 4) and (t.pilot, t.number) in attempts
    ]
    result["development_paced"] = paced_scores(
        development, attempts, METHODS, metrics=metrics
    )
    result["setup"] = setup
    result["reserved_depth"] = reserved_depth_by_pilot(trials, attempts, METHODS)[
        "both"
    ]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
