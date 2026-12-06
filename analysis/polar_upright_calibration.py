"""Frozen upright depth fits and optional Polar-only endpoint qualification."""

import numpy as np
from polar_voluntary_tracker import ThreeLevelCalibration, anchor_rows, direction

LEVELS = (0, 0.5, 1)
ORDERS = {
    "same_order": (*LEVELS, *LEVELS),
    "reversed_order": (*LEVELS, *reversed(LEVELS)),
}
DRIFT_TOLERANCE = 0.065
ENDPOINT_FITS = ("drift", "pooled", "first", "second")
EQUAL_CAPTURE_WEIGHTING = "equal_captures"
SAMPLE_WEIGHTING = "per_sample"


def unit_capture(capture):
    rows = anchor_rows(capture)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(norms <= 1e-8):
        raise ValueError("An upright mark needs a valid gravity direction")
    return rows / norms


def endpoint_error(calibration, rows):
    levels = [np.median(calibration.levels(capture)) for capture in rows]
    return float(np.max(np.abs(levels - np.array([0, 1]))))


def choose_endpoint_fit(checks, attempts, final_time, drift):
    times, captures = zip(*checks, strict=True)
    try:
        rows = [unit_capture(capture) for capture in captures]
    except ValueError:
        return "unqualified"
    errors = {}
    for name, calibration in attempts.items():
        observations = (
            [
                capture + (final_time - time) * drift
                for time, capture in zip(times, rows, strict=True)
            ]
            if name == "drift"
            else rows
        )
        error = endpoint_error(calibration, observations)
        if error <= DRIFT_TOLERANCE:
            errors[name] = error
    return min(errors, key=errors.get) if errors else "unqualified"


def fit_anchors(
    order,
    times,
    captures,
    final_time,
    final_middle,
    *,
    endpoint_checks=None,
    equal_mark_weight=True,
):
    pairs = [np.flatnonzero(np.asarray(order) == level) for level in LEVELS]
    unit_rows = [unit_capture(rows) for rows in captures]
    points = np.array([np.median(rows, axis=0) for rows in unit_rows])
    final_middle = anchor_rows(final_middle)
    times = np.asarray(times)

    def fitted(correction, take=slice(None)):
        low, high = (
            [unit_rows[i] + correction[i] for i in pair[take]]
            for pair in (pairs[0], pairs[2])
        )
        try:
            if equal_mark_weight:
                return ThreeLevelCalibration.fit(
                    low, [final_middle], high, grouped=True
                )
            return ThreeLevelCalibration.fit(
                np.vstack(low), final_middle, np.vstack(high)
            )
        except ValueError:
            return None

    no_correction = np.zeros_like(points)
    pooled = fitted(no_correction)
    first, last = np.asarray(pairs).T
    elapsed = times[last] - times[first]
    moved = points[last] - points[first]
    drift = elapsed @ moved / (elapsed @ elapsed)
    residual = np.linalg.norm(moved - elapsed[:, None] * drift, axis=1)
    breath_span = np.linalg.norm(
        points[pairs[2]].mean(axis=0) - points[pairs[0]].mean(axis=0)
    )
    tolerance = DRIFT_TOLERANCE * breath_span
    checked = pooled
    pairs_agree = bool(residual.max() <= tolerance)
    adjustment = (final_time - times)[:, None] * drift
    if pairs_agree:
        corrected = fitted(adjustment)
        if corrected is None:
            pairs_agree = False
        else:
            checked = corrected

    neutral = direction(np.median(final_middle, axis=0))
    middle_pair = points[pairs[1]]
    predicted = (middle_pair + adjustment[pairs[1]]).mean(axis=0)
    final_agrees = pairs_agree and bool(
        np.linalg.norm(predicted - neutral) <= tolerance
    )
    final_check = checked if final_agrees else pooled
    fallback = "pooled" if not final_agrees and pooled is not None else None
    distances = np.linalg.norm(middle_pair - neutral, axis=1)
    if not final_agrees:
        closest = int(distances.argmin())
        if distances[closest] <= tolerance and np.ptp(distances) > tolerance:
            candidate = fitted(no_correction, slice(closest, closest + 1))
            if candidate is not None:
                final_check = candidate
                fallback = ("first", "second")[closest]
    fits = {"pooled": pooled, "checked": checked, "final_check": final_check}
    outcomes = {"pairs": pairs_agree, "final": final_agrees, "fallback": fallback}
    if endpoint_checks is not None:
        attempts = {"drift": checked} if final_agrees else {}
        if pooled is not None and max(distances) <= tolerance:
            attempts["pooled"] = pooled
        for i, name in enumerate(("first", "second")):
            if distances[i] <= tolerance:
                candidate = fitted(no_correction, slice(i, i + 1))
                if candidate is not None:
                    attempts[name] = candidate
        choice = choose_endpoint_fit(endpoint_checks, attempts, final_time, drift)
        fits["endpoint_check"] = attempts.get(choice, final_check)
        outcomes["endpoints"] = choice
    return fits, outcomes


def setup_step_candidates(order, captures, final_middle):
    """Fit each supported persistent shift before checking the fresh endpoints."""
    units = [unit_capture(mark) for mark in captures]
    points = np.array([np.median(mark, axis=0) for mark in units])
    pairs = [np.flatnonzero(np.asarray(order) == level) for level in LEVELS]
    first, last = np.asarray(pairs).T
    moved = points[last] - points[first]
    tolerance = DRIFT_TOLERANCE * np.linalg.norm(
        points[pairs[2]].mean(axis=0) - points[pairs[0]].mean(axis=0)
    )
    middle = direction(np.median(anchor_rows(final_middle), axis=0))
    candidates = {}
    for boundary in range(1, len(order)):
        crossed = (first < boundary) & (last >= boundary)
        if np.count_nonzero(crossed) < 2:
            continue
        jump = moved[crossed].mean(axis=0)
        residual = np.linalg.norm(moved - crossed[:, None] * jump, axis=1)
        if np.linalg.norm(jump) <= tolerance or residual.max() > tolerance:
            continue
        adjustment = (np.arange(len(order)) < boundary)[:, None] * jump
        if (
            np.linalg.norm((points + adjustment)[pairs[1]].mean(axis=0) - middle)
            > tolerance
        ):
            continue
        low, high = (
            [units[i] + adjustment[i] for i in pair] for pair in (pairs[0], pairs[2])
        )
        try:
            candidate = ThreeLevelCalibration.fit(
                low, [final_middle], high, grouped=True
            )
        except ValueError:
            continue
        candidates[boundary] = candidate
    return candidates


def fit_setup_step(order, captures, final_middle, endpoint_checks):
    """Qualify a setup-only posture shift against both fresh endpoints."""
    try:
        checks = [unit_capture(mark) for mark in endpoint_checks]
    except ValueError:
        return None, None
    candidates = setup_step_candidates(order, captures, final_middle)
    errors = {
        boundary: endpoint_error(fit, checks) for boundary, fit in candidates.items()
    }
    if errors:
        boundary = min(errors, key=errors.get)
        if errors[boundary] <= DRIFT_TOLERANCE:
            return candidates[boundary], boundary
    return None, None


def disputed_endpoint(candidates):
    """Return the endpoint whose predicted gravity directions differ most."""
    if len(candidates) < 2:
        return None
    predictions = []
    spans = []
    for model in candidates:
        angles = np.array([model.low_angle, model.high_angle])
        predictions.append(
            np.cos(angles)[:, None] * np.asarray(model.center)
            + np.sin(angles)[:, None] * np.asarray(model.tangent)
        )
        spans.append(np.ptp(angles))
    points = np.array(predictions)
    spread = np.linalg.norm(points[:, None] - points[None, :], axis=-1).max(axis=(0, 1))
    endpoint = int(np.argmax(spread))
    return (
        endpoint if spread[endpoint] > 2 * DRIFT_TOLERANCE * np.median(spans) else None
    )


def recheck_setup_endpoint(
    order, times, captures, final_time, final_middle, endpoint_checks, recapture
):
    """Use at most one new setup mark before qualifying a fixed calibration."""
    args = (order, times, captures, final_time, final_middle)
    original, status = fit_anchors(*args, endpoint_checks=endpoint_checks)
    baseline = original["endpoint_check"]
    decision = {"chosen": "unqualified", "repeated_endpoint": None, "boundary": None}
    if status["endpoints"] != "unqualified":
        return baseline, {**decision, "chosen": "original"}

    steps = setup_step_candidates(order, captures, final_middle)
    alternatives = list(steps.values())
    if baseline is not None:
        alternatives.append(baseline)
    endpoint = disputed_endpoint(alternatives) if steps else None
    if endpoint is None:
        return baseline, decision
    decision["repeated_endpoint"] = endpoint
    revised = list(endpoint_checks)
    revised[endpoint] = recapture(endpoint)
    try:
        previous = unit_capture(endpoint_checks[endpoint][1])
        fresh = [unit_capture(mark) for _, mark in revised]
    except ValueError:
        return baseline, decision

    original, status = fit_anchors(*args, endpoint_checks=revised)
    if status["endpoints"] != "unqualified":
        return original["endpoint_check"], {
            **decision,
            "chosen": "original_after_repeat",
        }

    errors = {
        boundary: max(
            endpoint_error(model, fresh),
            abs(np.median(model.levels(previous)) - endpoint),
        )
        for boundary, model in steps.items()
    }
    boundary = min(errors, key=errors.get)
    if errors[boundary] <= DRIFT_TOLERANCE:
        return steps[boundary], {
            **decision,
            "chosen": "step_confirmed",
            "boundary": boundary,
        }
    return baseline, decision
