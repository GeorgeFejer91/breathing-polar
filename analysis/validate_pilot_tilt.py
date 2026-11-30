# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare signed, accelerometer-only tilt with the pilot ChestDT baselines."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

import reconstruct_pilot_feedback as replay
from validate_pilot_breathing import HZ, average, by_trial, load_recording, phase_rule, write_table


def signed_tilt(axes, calibration):
    """Resolve signed angle in the dominant calibration plane through gravity."""
    norms = np.linalg.norm(calibration, axis=1)
    if np.any(norms <= 1e-8):
        raise ValueError("Calibration includes a zero-length acceleration vector")
    direction = calibration / norms[:, None]
    gravity = direction.mean(axis=0)
    length = np.linalg.norm(gravity)
    if length <= 1e-8:
        raise ValueError("Calibration has no stable gravity direction")
    gravity /= length
    tangent = direction - (direction @ gravity)[:, None] * gravity
    _, spread, basis = np.linalg.svd(tangent - tangent.mean(axis=0), full_matrices=False)
    if spread[0] <= 1e-8:
        raise ValueError("Calibration has no measurable tilt variation")
    return np.arctan2(axes @ basis[0], axes @ gravity)


def remove_tilt_baseline(angles, width):
    """Subtract a trailing circular mean, ignoring unavailable samples."""
    known = np.isfinite(angles)
    components = np.column_stack((np.where(known, np.cos(angles), 0),
                                  np.where(known, np.sin(angles), 0), known))
    cosine, sine, _ = replay.trailing_mean(components, width).T
    difference = angles - np.arctan2(sine, cosine)
    return np.arctan2(np.sin(difference), np.cos(difference))


def calibrate(angle, reference, calibration):
    measured = angle[calibration]
    belt = reference[calibration]
    polarity = -1 if (measured - measured.mean()) @ (belt - belt.mean()) < 0 else 1
    lo, hi = replay.trimmed_range(polarity * measured)
    if hi - lo <= 1e-8:
        raise ValueError("The signed tilt calibration range is degenerate")
    return 0.5 + (polarity * angle - (lo + hi) / 2) / (1.4 * (hi - lo))


def run():
    data = replay.ROOT / "data"
    manifest = json.loads((data / "reconstructed-feedback/reconstruction.json").read_text(encoding="utf-8"))
    sources = sorted(path.parent for path in (data / "xdf-csv").glob("*/metadata.json"))
    trials = []
    for source, metadata in zip(sources, manifest["recordings"], strict=True):
        rec = load_recording(source, metadata)
        cal = metadata["calibration"]
        calibration = (rec.time >= cal["start_s"]) & (rec.time < cal["end_s"]) & rec.available
        if calibration.sum() < 20:
            raise ValueError("Expected at least 20 samples in the available tilt calibration")
        axes = np.where(rec.available[:, None], rec.features["orientation"], np.nan)
        angles = signed_tilt(axes, axes[calibration])
        methods = {"ChestDT-200s": rec.fixed["cal_dt"], "ChestDT-20s": rec.refinements["cal_dt20"],
                   "tilt-fixed": calibrate(angles, rec.reference, calibration),
                   "tilt-20s": calibrate(remove_tilt_baseline(angles, 20 * HZ), rec.reference, calibration)}
        for name, wave in methods.items():
            waveform = np.where(rec.available, wave, np.nan)
            phase = np.where(rec.available, phase_rule(waveform, rec.phase_threshold), -1)
            for outcome, rows in (
                ("waveform", by_trial(rec, rec.valid, rec.reference, waveform, "waveform")),
                ("phase", by_trial(rec, rec.valid & (rec.phase >= 0), rec.phase, phase, "phase")),
            ):
                trials.extend({"recording": rec.id, "method": name, "outcome": outcome, **row} for row in rows)
    measures = ("rmse", "pearson_r", "ccc", "coverage", "direction_f1", "macro_f1", "plateau_f1")
    rec_scores = average(trials, ("recording", "method", "outcome"), measures)
    pooled = average(rec_scores, ("method", "outcome"), measures)
    output = data / "pilot-validation/tilt-sensitivity.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_table(output, rec_scores + [{"recording": "equal-recording mean", **row} for row in pooled])
    for row in pooled:
        numerics = " ".join(f"{key}={row[key]:.3f}" for key in measures if key in row)
        print(row["outcome"], row["method"], numerics)
    print(output)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
