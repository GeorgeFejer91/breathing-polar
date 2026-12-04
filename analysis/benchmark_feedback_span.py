# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Best retrospective linear agreement with Vernier within two fixed banks of Polar waveforms.

Each fit may use the entire measured reference from the very trial it scores. The result
bounds signed Pearson correlation for unconstrained, constant weights on this bank in that
trial. Weights can change sign and vary by trial. This neither constructs a causal readout
nor bounds other raw-accelerometer methods, absolute height agreement or voluntary control.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_cue_control import pace_basis
from benchmark_paired_deviations import (
    correlation,
    matched_indices,
    released_estimates,
    repeat_pairs,
)
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import load_trials
from benchmark_volitional_feedback import pilot_inputs
from export_control_replay import COLUMNS, control_values
from reconstruct_pilot_feedback import ROOT, read_recording
from threadpoolctl import threadpool_limits

# Preserve the named 16-column comparison if more readouts are appended later.
BANK = COLUMNS[: COLUMNS.index("control_stage_normal_center") + 1]
EXTENDED = (*BANK, "control_hold_stable")
ROUNDING = "six_decimal_error_bound"
RTOLS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-12)
HALF_UNIT = 0.5e-6
REPEAT_TRIO = (
    "control_repeat_setup",
    "control_repeat_setup_gain",
    "control_projection_matched",
)
AFFINE_SUBSTITUTES = {
    "control_gravity_high": ("control_gravity",),
    "control_tilt_high": ("control_tilt",),
    "control_stage_pause": ("control_stage_normal_center",),
    "control_stage_range": REPEAT_TRIO,
    "control_stage_cue": REPEAT_TRIO,
}


def affine_check(waves):
    """Verify one channel-only affine relation per wearer across all its reserved samples.

    The higher gains and alternate midpoints are affine modifications. For the repeat trio,
    let F be forward tilt plus its original timing correction and Y the lateral tilt.
    Before gains and offsets, the two original readouts are F + a*Y and F + b*Y. Fitting the
    same ridge design to the cue minus (forward + w*Y) is linear in w: its final output is
    F + w*(Y - H), where H is the setup-fitted timing response to Y. Hence the matched
    projection and both stage origins are in span(F,Y,H). The numeric test checks that the
    retained trio actually resolves the needed combination separately for each wearer.
    """
    errors = {}
    for name, sources in AFFINE_SUBSTITUTES.items():
        target = waves[:, BANK.index(name)]
        design = np.column_stack(
            (np.ones(len(waves)), waves[:, [BANK.index(s) for s in sources]])
        )
        predicted = design @ np.linalg.lstsq(design, target, rcond=1e-12)[0]
        errors[name] = float(np.max(np.abs(target - predicted)))
    return errors


def spectrum(x, y, *, seconds=None, rounding=HALF_UNIT):
    """Project centered y onto centered X; optionally remove each column's ten-second rhythm.

    If U contains every nonzero left singular direction, each attainable centered prediction
    lies in span(U). Cauchy–Schwarz gives r <= ||U.T @ y||/||y||; projection U @ U.T @ y
    attains equality when nonzero. Discarding directions gives the optimum on that subspace.
    All columns retain their original common setup scale. At six decimals each entry's error
    is at most 0.5e-6. Its matrix spectral norm is bounded by the Frobenius bound
    rounding * sqrt(n*p). Centering and removing the paced basis are orthogonal contractions.
    Use twice the per-entry bound for repeat-5 minus repeat-6 data. Native-precision sensitivity
    checks below also test for real directions falling under this conservative noise bound.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] == 0
        or y.shape != (len(x),)
        or len(x) < 2
        or not (np.isfinite(x).all() and np.isfinite(y).all())
    ):
        raise ValueError("Both inputs require the same finite scored ticks")
    if seconds is None:
        x, y = x - x.mean(axis=0), y - y.mean()
    else:
        seconds = np.asarray(seconds, dtype=float)
        if (
            seconds.shape != y.shape
            or not np.isfinite(seconds).all()
            or np.any(np.diff(seconds) <= 0)
        ):
            raise ValueError(
                "The paced basis requires the matching chronological clock"
            )
        q, _ = np.linalg.qr(pace_basis(seconds))
        x, y = x - q @ (q.T @ x), y - q @ (q.T @ y)
    norm = np.linalg.norm(y)
    if norm <= 1e-12:
        raise ValueError("The measured reference has no resolved variation")
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    component = u.T @ y
    thresholds = {
        ROUNDING: rounding * np.sqrt(x.size),
        **{str(t): t * s[0] for t in RTOLS},
    }
    scores = {}
    for label, threshold in thresholds.items():
        rank = int(np.sum(s > threshold))
        scores[label] = {
            "rank": rank,
            "r": float(min(1.0, np.linalg.norm(component[:rank]) / norm))
            if rank
            else None,
        }
    rank = scores[ROUNDING]["rank"]
    weights = vt[:rank].T @ (component[:rank] / s[:rank])
    return scores, s, weights


def summarize(rows, key, threshold=ROUNDING):
    """Average within-pilot/condition medians, matching the original benchmark weighting."""
    cells = {}
    rs, ranks = [], []
    for row in rows:
        value = row[key][threshold]
        if value["r"] is None:
            raise ValueError("No resolved waveform direction for a scored record")
        cells.setdefault((row["pilot"], row["condition"]), []).append(value["r"])
        rs.append(value["r"])
        ranks.append(value["rank"])
    return {
        "r": float(np.mean([np.median(cell) for cell in cells.values()])),
        "at_090": int(np.sum(np.asarray(rs) >= 0.9)),
        "records": len(rows),
        "r_range": [min(rs), max(rs)],
        "rank_range": [min(ranks), max(ranks)],
    }


def report(data, replay):
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    released, names = released_estimates(replay, trials)
    if len(BANK) != 16 or len(trials) != 24:
        raise ValueError("Expected the original 16 readouts and 24 reserved trials")
    cols = [names.index(name) for name in EXTENDED]
    original, extended, public, fits, extended_fits = {}, {}, {}, {}, {}
    records, spectra = [], []
    max_clock_ms = max_rounding = 0.0
    kept = [i for i, name in enumerate(BANK) if name not in AFFINE_SUBSTITUTES]
    reduced_r_error = 0.0
    for inputs, scored in pilot_inputs(data, trials, with_raw=True):
        waves = control_values(*inputs)[:, [COLUMNS.index(name) for name in EXTENDED]]
        windows, clock, folder = inputs[3:6]
        timeline, native_belt = prepare_baselines(read_recording(folder))
        np.testing.assert_array_equal(clock, timeline.clock[: len(clock)])
        indices = timeline.trial_indices(t for t, _ in scored)
        for t, scored_ticks in scored:
            key = t.pilot, t.number
            ix, span = indices[t.number], t.score_span
            np.testing.assert_array_equal(ix[span], scored_ticks)
            aligned_ms = (clock[ix] - windows[t.number - 1][-2]) * 1000
            max_clock_ms = max(
                max_clock_ms, float(np.max(np.abs(aligned_ms - t.elapsed_ms)))
            )
            extended[key] = waves[ix]
            np.testing.assert_array_equal(
                extended[key].round(6), released[key][:, cols]
            )
            original[key], public[key] = (
                extended[key][:, : len(BANK)],
                released[key][:, cols[: len(BANK)]],
            )
            max_rounding = max(
                max_rounding, float(np.max(np.abs(original[key] - public[key])))
            )
            y = t.references[span, 1]
            row = {
                "pilot": t.pilot,
                "condition": t.condition,
                "number": t.number,
                "repeat": t.repeat,
                "ticks": len(y),
                "normal_midpoint_r": correlation(
                    original[key][span, BANK.index("control_stage_normal_center")], y
                ),
            }
            row["extended"], _, extended_fits[key] = spectrum(extended[key][span], y)
            row["extended_pace_residual"], _, _ = spectrum(
                extended[key][span], y, seconds=t.elapsed_ms[span] / 1000
            )
            for label, bank in (("native", original), ("released", public)):
                x = bank[key][span]
                row[label], s, weights = spectrum(x, y)
                row[label + "_pace_residual"], _, _ = spectrum(
                    x, y, seconds=t.elapsed_ms[span] / 1000
                )
                if label == "native":
                    fits[key] = weights
                    spectra.append(s)
                    row["native_vernier"], _, _ = spectrum(x, native_belt[scored_ticks])
                    reduced, _, _ = spectrum(x[:, kept], y)
                    reduced_r_error = max(
                        reduced_r_error,
                        abs(reduced[ROUNDING]["r"] - row[label][ROUNDING]["r"]),
                    )
            records.append(row)
    pairs = []
    for a, b in repeat_pairs(trials, (5, 6)):
        if a.number >= b.number:
            raise ValueError("Forward transfer requires repeat 5 before repeat 6")
        left, right = (a.pilot, a.number), (b.pilot, b.number)
        ia, ib = matched_indices(a, b)
        diff_ms = a.elapsed_ms[ia] - b.elapsed_ms[ib]
        if np.ptp(diff_ms) or np.any(np.abs(diff_ms) > 50):
            raise ValueError(
                "Repeat differences require the nearest matched native ticks"
            )
        y = a.references[ia, 1] - b.references[ib, 1]
        transfer_r = correlation(
            original[right][b.score_span] @ fits[left], b.references[b.score_span, 1]
        )
        row = {
            "pilot": a.pilot,
            "condition": a.condition,
            "numbers": [a.number, b.number],
            "ticks": len(ia),
            "elapsed_offset_ms": int(diff_ms[0]),
            "repeat5_weights_on_repeat6_r": transfer_r,
            "extended_repeat5_weights_on_repeat6_r": correlation(
                extended[right][b.score_span] @ extended_fits[left],
                b.references[b.score_span, 1],
            ),
        }
        for label, bank in (
            ("native", original),
            ("released", public),
            ("extended", extended),
        ):
            row[label], _, _ = spectrum(
                bank[left][ia] - bank[right][ib], y, rounding=2 * HALF_UNIT
            )
        pairs.append(row)
    affine_errors = {
        p: affine_check(
            np.vstack(
                [
                    original[t.pilot, t.number][t.score_span]
                    for t in trials
                    if t.pilot == p
                ]
            )
        )
        for p in (1, 2)
    }
    grouped = {}
    for label, pilots in (("both", (1, 2)), ("pilot1", (1,)), ("pilot2", (2,))):
        group = [r for r in records if r["pilot"] in pilots]
        changes = [r for r in pairs if r["pilot"] in pilots]
        grouped[label] = {
            key: summarize(group, key)
            for key in (
                "native",
                "released",
                "native_vernier",
                "native_pace_residual",
                "released_pace_residual",
                "extended",
                "extended_pace_residual",
            )
        }
        grouped[label].update(
            {
                "same_cue_difference": summarize(changes, "native"),
                "released_same_cue_difference": summarize(changes, "released"),
                "extended_same_cue_difference": summarize(changes, "extended"),
            }
        )
        for test in (
            "repeat5_weights_on_repeat6",
            "extended_repeat5_weights_on_repeat6",
        ):
            transfer = np.asarray([p[test + "_r"] for p in changes])
            grouped[label][test] = {
                "r": float(transfer.mean()),
                "records": len(transfer),
                "at_090": int(sum(transfer >= 0.9)),
            }
    return {
        "columns": list(BANK),
        "extended_columns": list(EXTENDED),
        "affine_redundancy": {
            "substitutes": AFFINE_SUBSTITUTES,
            "max_abs_error_by_pilot": affine_errors,
            "max_trial_r_change_using_remaining_11": reduced_r_error,
            "max_abs_error": max(
                max(errors.values()) for errors in affine_errors.values()
            ),
        },
        "per_entry_rounding_bound": HALF_UNIT,
        "max_public_time_rounding_ms": max_clock_ms,
        "max_public_level_rounding": max_rounding,
        "scored_ticks": sum(r["ticks"] for r in records),
        "paired_ticks": sum(r["ticks"] for r in pairs),
        "groups": grouped,
        "singular_values_across_trials": {
            "min": np.min(spectra, axis=0).tolist(),
            "max": np.max(spectra, axis=0).tolist(),
        },
        "relative_cutoff_sensitivity": {
            str(c): {
                label: summarize(records, label, str(c))
                for label in ("native", "released")
            }
            for c in RTOLS
        },
        "trials": [
            {
                **{
                    k: r[k]
                    for k in (
                        "pilot",
                        "condition",
                        "number",
                        "repeat",
                        "ticks",
                        "normal_midpoint_r",
                    )
                },
                **{
                    k: r[k][ROUNDING]
                    for k in (
                        "native",
                        "released",
                        "native_pace_residual",
                        "native_vernier",
                        "extended",
                        "extended_pace_residual",
                    )
                },
            }
            for r in records
        ],
        "pairs": [
            {
                **r,
                **{key: r[key][ROUNDING] for key in ("native", "released", "extended")},
            }
            for r in pairs
        ],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
