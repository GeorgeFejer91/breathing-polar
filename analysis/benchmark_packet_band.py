# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Best retrospective correlation in a fixed band about each fresh H10 packet's static height.

Let y be the measured belt, B the Cartesian product of the per-tick intervals,
and K={a*x+b: x in B, a>=0, b real}. K is a closed polyhedral cone (use the
finite vertices of B and the line of constants). For each x, minimizing squared
error over a>=0 and b leaves the fraction 1-max(corr(x,y),0)^2 of belt variance.
Consequently, projecting y on K gives the best *positive* signed r in the band.
For fixed a,b, the projection onto the transformed box is coordinatewise clipping.
Only these two scalars need numerical optimization. Reconstruction supplies a
feasible x, and the residual must be orthogonal to the projected vector and
nonpositive on all of K. These checks cover all reserved trials. The in-band
waveform can use every test belt sample and has no causal or smoothness constraint.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_paired_deviations import released_estimates
from benchmark_polar_correlation import balanced, load_trials
from benchmark_volitional_feedback import belt_extrema, pilot_inputs
from export_control_replay import normal_center_readout, static_packet_readout
from polar_stage_centers import HOLD_RADIUS, pause_setup_readout, pre_baseline_period
from reconstruct_pilot_feedback import ROOT
from scipy.optimize import brentq, least_squares
from threadpoolctl import threadpool_limits

METHOD = "control_hold_stable"


def band_fit(static, belt, radius):
    """Return attained r, witness and KKT errors, or certify absence of positive r."""
    s, y = np.asarray(static, float), np.asarray(belt, float)
    radius = np.asarray(radius, dtype=float)
    if (
        s.ndim != 1
        or y.shape != s.shape
        or len(y) < 2
        or not np.isfinite(y).all()
        or not np.isfinite(s).all()
        or radius.shape not in ((), s.shape)
        or not np.isfinite(radius).all()
        or np.any(radius < 0)
    ):
        raise ValueError("Expected finite paired samples and a nonnegative radius")
    # Subtract a sample first so a constant input stays exactly constant even
    # if the arithmetic mean of repeated binary floats rounds differently.
    y = y - y[0]
    y -= y.mean()
    if not np.any(y):
        raise ValueError("A constant reference has undefined Pearson correlation")
    y /= np.linalg.norm(y) / np.sqrt(len(y))
    centered = s - s[0]
    centered -= centered.mean()
    scale = np.linalg.norm(centered) / np.sqrt(len(s))
    if np.all(radius == 0):
        r = float(centered @ y / (len(s) * scale)) if scale else None
        return r, s.copy(), {}
    # When all intervals share an open interior, a scaled copy of any belt fits.
    left, right = np.max(s - radius), np.min(s + radius)
    inner = (right - left) / 2
    if inner > 0:
        witness = (left + inner) + (0.5 * inner / np.max(abs(y))) * y
        return 1.0, witness, {}
    if scale == 0:
        scale = np.max(radius)
    x, rad = centered / scale, radius / scale
    if np.mean(x * y + rad * abs(y)) <= 0:
        # No waveform with positive covariance exists. A zero cone projection
        # alone does not distinguish an attainable r=0 from a negative optimum.
        return None, None, {}

    def residual(parameters):
        a, b = parameters
        return y - np.clip(y, b + a * (x - rad), b + a * (x + rad))

    def jacobian(parameters):
        a, b = parameters
        below, above = y < b + a * (x - rad), y > b + a * (x + rad)
        edge = below * (x - rad) + above * (x + rad)
        return -np.column_stack((edge, below | above))

    fit = least_squares(
        residual,
        (1.0, 0.0),
        jac=jacobian,
        bounds=([0, -np.inf], np.inf),
        ftol=1e-14,
        xtol=1e-14,
        gtol=1e-13,
    )
    a, b = fit.x
    if not fit.success or a <= 0:
        raise ValueError("The positive projection failed to converge")
    # Recover the witness directly by clipping the inverse affine mapping.
    witness = s + np.clip(scale * ((y - b) / a - x), -radius, radius)
    e = fit.fun
    projected = y - e
    r = np.corrcoef(witness, y)[0, 1]
    certificate = {
        "intercept_error": float(abs(e.mean())),
        "orthogonality_error": float(abs(np.mean(e * projected))),
        "box_support_error": float(abs(np.mean(e * x + rad * abs(e)))),
        "reconstruction_error": float(abs(r - np.sqrt(max(0.0, 1.0 - np.mean(e**2))))),
    }
    if not np.isfinite(r) or max(certificate.values()) > 1e-7:
        raise ValueError(f"Unverified packet-band projection: {certificate}")
    return float(r), witness, certificate


def minimum_radius(static, belt, target=0.90):
    """Smallest half-width meeting a positive target, or None for an unattained zero infimum."""
    if not 0 < target < 1:
        raise ValueError("Expected a positive target correlation below one")

    # A nonpositive optimum cannot meet a positive target.
    def difference(radius):
        r = band_fit(static, belt, radius)[0]
        return (r if r is not None else 0.0) - target

    if difference(0.0) >= 0:
        return 0.0
    width = np.ptp(static)
    if width == 0:
        return (
            None  # Any positive radius works, and the zero-width waveform is constant.
        )
    return float(brentq(difference, 0.0, width * 0.50001, xtol=1e-9))


def common_radius(samples, trials, indices, upper, target=0.90):
    """Radius where the participant/condition-balanced *mean* best correlation reaches target."""

    def difference(radius):
        scores = np.full(len(trials), np.nan)
        for i in indices:
            scores[i] = band_fit(*samples[i], radius)[0]
        if not np.isfinite(scores[indices]).all():
            raise ValueError(
                "An individual signed optimum is undefined for the shared-radius search"
            )
        return balanced(scores, trials, indices) - target

    return (
        0.0 if difference(0.0) >= 0 else float(brentq(difference, 0, upper, xtol=1e-9))
    )


def report(data, replay):
    trials = [t for t in load_trials(replay) if t.repeat in (5, 6)]
    released, names = released_estimates(replay, trials)
    rows, samples = [], []
    for (packet, xyz, setup, windows, clock, folder, _), scored in pilot_inputs(
        data, trials, with_raw=True
    ):
        args = (
            packet,
            xyz,
            setup[30],
            clock,
            pre_baseline_period(folder),
            windows[0][-2],
        )
        pause = pause_setup_readout(*args)
        parent = normal_center_readout(pause, windows, clock)
        static = static_packet_readout(args, pause, parent)
        for t, ix in scored:
            s, y = static[ix], t.references[t.score_span, 1]
            live = s + np.clip(parent[ix] - s, -HOLD_RADIUS, HOLD_RADIUS)
            np.testing.assert_array_equal(
                live.round(6),
                released[t.pilot, t.number][t.score_span, names.index(METHOD)],
            )
            r, witness, check = band_fit(s, y, HOLD_RADIUS)
            if r is None or not np.all(abs(witness - s) <= HOLD_RADIUS + 1e-12):
                raise ValueError(
                    "Reserved trial lacks an attained positive in-band maximum"
                )
            peak, trough = belt_extrema(y, np.ptp(np.quantile(y, (0.05, 0.95))))
            # Nearest allowed height minimizes absolute error independently at every time.
            error = np.maximum(abs(s - y) - HOLD_RADIUS, 0)
            samples.append((s, y))
            rows.append(
                dict(
                    pilot=t.pilot,
                    number=t.number,
                    repeat=t.repeat,
                    condition=t.condition,
                    ticks=len(y),
                    static_r=float(np.corrcoef(s, y)[0, 1]),
                    live_r=float(np.corrcoef(live, y)[0, 1]),
                    best_r=r,
                    radius_for_090=minimum_radius(s, y),
                    peak_count=len(peak),
                    trough_count=len(trough),
                    min_peak_mae=float(error[peak].mean()),
                    min_trough_mae=float(error[trough].mean()),
                    kkt=check,
                )
            )
    keys = ("static_r", "live_r", "best_r", "min_peak_mae", "min_trough_mae")
    # pilot_inputs iterates by wearer. Recover its order explicitly.
    original = {(t.pilot, t.number): t for t in trials}
    ordered = [original[r["pilot"], r["number"]] for r in rows]
    if len(ordered) != 24 or len(original) != len(ordered):
        raise ValueError("Expected 24 reserved comparisons from both wearers")
    values = np.asarray([[r[k] for k in keys] for r in rows])
    groups = {}
    for name, pilots in (("pilot_1", (1,)), ("pilot_2", (2,)), ("both", (1, 2))):
        ix = [i for i, t in enumerate(ordered) if t.pilot in pilots]
        radii = [rows[i]["radius_for_090"] for i in ix]
        groups[name] = {
            **dict(zip(keys, balanced(values, ordered, ix).tolist(), strict=True)),
            "trials": len(ix),
            "best_at_090": int(sum(values[ix, 2] >= 0.9)),
            "live_at_090": int(sum(values[ix, 1] >= 0.9)),
            "radius_for_090_min_median_max": [
                min(radii),
                float(np.median(radii)),
                max(radii),
            ],
            "common_radius_for_balanced_090": common_radius(
                samples, ordered, ix, max(radii) + 1e-8
            ),
            "peaks": sum(rows[i]["peak_count"] for i in ix),
            "troughs": sum(rows[i]["trough_count"] for i in ix),
        }
    return {"radius": HOLD_RADIUS, "groups": groups, "trials": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1):
        print(json.dumps(report(args.data, args.replay), indent=2, allow_nan=False))
