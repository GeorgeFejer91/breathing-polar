"""Fit a mechanical play model to the two middle-position bench reversals."""

import numpy as np
from polar_play import inverse_play_readout, play_readout

MIN_DIRECT = 0.25
RADII_MM = np.linspace(0.005, 0.5, 100)


def fit_midpoint_reversals(time, input_mm, carriage, protocol, baseline):
    reversals = protocol["reversals"][:2]
    if (
        {row["direction"] for row in reversals} != {-1, 1}
        or any(
            not r["condition"].startswith("middle back strap reversal ")
            for r in reversals
        )
        or any(
            r["outcome"] not in ("measured", "polar_unavailable")
            for r in baseline["reversals"][:2]
        )
    ):
        return {"status": "unusable_middle_reversals"}

    plateaus = baseline["plateaus"]
    first, first_center, last = (
        plateaus[reversals[0]["approach"]],
        plateaus[reversals[0]["from"]],
        plateaus[reversals[1]["to"]],
    )
    start, stop = first["marked_start_s"], last["end_s"]
    fit = {"fit_start_s": first_center["marked_start_s"], "fit_end_s": stop}
    take = (time >= start) & (time < stop)
    observed_times = time[take]
    expected = protocol["setup_mm"][1] + input_mm[take] / protocol["reduction"]
    actual = carriage[take]
    score = observed_times >= fit["fit_start_s"]
    if (
        not np.isfinite(expected).all()
        or not np.isfinite(actual).all()
        or np.max(np.diff(np.r_[start, observed_times, stop])) > baseline["max_gap_s"]
        or np.count_nonzero(score) < 3
    ):
        return {**fit, "status": "unusable_gauge_coverage"}

    observed_loss = actual[score] - expected[score]
    baseline_rmse = best_rmse = float(np.sqrt(np.mean(observed_loss**2)))
    radius, direct = 0.0, 1.0
    for candidate in RADII_MM:
        # A half-direct readout gives the pure play residual at half scale.
        residual = 2 * (play_readout(expected, candidate, 0.5) - expected)[score]
        energy = residual @ residual
        if energy <= 0:
            continue
        fraction = float(
            np.clip((residual @ observed_loss) / energy, 0, 1 - MIN_DIRECT)
        )
        rmse = float(np.sqrt(np.mean((observed_loss - fraction * residual) ** 2)))
        if rmse < best_rmse:
            radius, direct, best_rmse = float(candidate), 1 - fraction, rmse
    fit.update(direct_rmse_mm=baseline_rmse, fitted_rmse_mm=best_rmse)
    if baseline_rmse - best_rmse <= baseline["repeat_tolerance_mm"]:
        return {**fit, "status": "within_repeatability"}
    if direct <= MIN_DIRECT or radius >= RADII_MM[-1]:
        return {
            **fit,
            "status": "at_fit_limit",
            "radius_mm": radius,
            "direct_fraction": direct,
        }
    return {**fit, "status": "resolved", "radius_mm": radius, "direct_fraction": direct}


def apply_strap_play(time, polar, radius, direct, max_gap):
    """Use only emitted Polar levels and clear memory after a missing interval."""
    breaks = np.flatnonzero(np.diff(time) > max_gap) + 1
    return np.concatenate(
        [
            inverse_play_readout(section, radius, direct)
            for section in np.split(polar, breaks)
        ]
    )


def held_out_summary(scored, protocol, fit_end):
    return {
        "reversals": [
            row
            for row, spec in zip(
                scored["reversals"], protocol["reversals"], strict=True
            )
            if scored["plateaus"][spec["approach"]]["marked_start_s"] >= fit_end
        ],
        "box_holds": [row for row in scored["box_holds"] if row["start_s"] >= fit_end],
        "waveforms": [row for row in scored["waveforms"] if row["start_s"] >= fit_end],
    }
