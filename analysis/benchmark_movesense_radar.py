# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare frozen chest-tilt readouts with independent radar chest motion."""

import argparse
import io
import json
import pickle
import zlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from benchmark_polar_only import spans, unit
from benchmark_tilt_axis import calibration_axis
from polar_signal_processing import ema
from score_wearer_control import hold, waveform

SETUP_S = 12.0
MIN_SPAN = 0.002
SMOOTH_S = 0.25
RADAR_FLAT_SPAN = 0.25
METHODS = ("sensor_y", "band_axis", "motion_penalized_axis")
DIAGNOSTIC_SHIFT = 5  # frames of the archive's 10 Hz radar clock


class RadarArrays(pickle.Unpickler):
    """Read the archive's two numeric buffers without importing pickle globals."""

    def find_class(self, module, name):
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if (
            module in ("numpy.core.numeric", "numpy._core.numeric")
            and name == "_frombuffer"
        ):
            return self.array
        raise pickle.UnpicklingError(
            f"Unexpected radar data constructor: {module}.{name}"
        )

    @staticmethod
    def array(data, dtype, shape, order):
        if dtype.kind not in "fc" or order not in ("C", "F"):
            raise pickle.UnpicklingError(
                "Expected floating point or complex radar arrays"
            )
        return np.frombuffer(data, dtype=dtype).reshape(shape, order=order)


def seconds(stamps, origin):
    offset = (stamps - origin) / np.timedelta64(1, "s")
    if not len(offset) or not np.isfinite(offset).all() or np.any(np.diff(offset) <= 0):
        raise ValueError("Non-increasing or invalid recorded timestamps")
    return offset


def causal_gravity(time, acc_time, xyz):
    stop = np.searchsorted(acc_time, time, side="right")
    start = np.searchsorted(acc_time, time - 0.12, side="right")
    prefix = np.vstack((np.zeros((1, 3)), np.cumsum(xyz, axis=0)))
    count = stop - start
    latest = acc_time[np.maximum(0, stop - 1)]
    available = (count >= 2) & (time - latest <= 0.1)
    averaged = (prefix[stop] - prefix[start]) / np.maximum(1, count)[:, None]
    gravity = np.full((len(time), 3), np.nan)
    for frame in spans(available):
        gravity[frame] = unit(ema(averaged[frame], SMOOTH_S))
    return gravity


def read_session(source, base):
    radar_stamps = np.loadtxt(
        source.open(base + "radar_timestamps.csv"), dtype="datetime64[ns]"
    )
    origin = radar_stamps[0]
    time = seconds(radar_stamps, origin)
    if not np.allclose(np.diff(time), 0.1, atol=1e-5):
        raise ValueError("Expected the archive's 10 Hz radar clock")
    parsed = np.loadtxt(
        source.open(base + "movesense_acc.csv"),
        delimiter=",",
        skiprows=1,
        dtype=[("time", "datetime64[ns]"), ("xyz", float, (3,))],
    )
    acc_time = seconds(parsed["time"], origin)
    if not np.isfinite(parsed["xyz"]).all():
        raise ValueError("Invalid chest acceleration")
    gravity = causal_gravity(time, acc_time, parsed["xyz"])
    heatmap, _ = RadarArrays(
        io.BytesIO(zlib.decompress(source.read(base + "radar_rFFTs.zlib")))
    ).load()
    if heatmap.ndim != 3 or len(heatmap) != len(time):
        raise ValueError("Radar frames and recorded timestamps differ")
    # Follow the public example's virtual-channel average at the first stored range bin.
    phasor = np.mean(heatmap[:, :, 0], axis=1)
    available = np.isfinite(phasor) & (np.abs(phasor) > 0)
    phase = np.full(len(time), np.nan)
    for frame in spans(available):
        phase[frame] = ema(np.unwrap(np.angle(phasor[frame])), SMOOTH_S)
    marks = None
    if base.endswith("/Rest/"):
        mark = np.loadtxt(
            source.open(base + "non_breathing_ts.csv"),
            dtype="datetime64[ns]",
            delimiter=",",
            usecols=(1,),
        )
        marks = seconds(mark, origin)
    return time, gravity, phase, marks


def frozen_maps(gravity, time):
    setup = gravity[(time >= 0.5) & (time < SETUP_S)]
    if not np.isfinite(setup).all() or len(setup) < 110:
        raise ValueError("Incomplete accelerometer setup")
    axes = (
        np.array([0, 1, 0]),
        calibration_axis(setup, None),
        calibration_axis(setup, 0.5),
    )
    result = {}
    for method, axis in zip(METHODS, axes, strict=True):
        axis = axis if axis[1] >= 0 else -axis
        low, center, high = np.quantile(setup @ axis, [0.1, 0.5, 0.9])
        if high - low >= MIN_SPAN:
            result[method] = axis, center, high - low
    return result


def shift_diagnostic(frames, reference, output):
    """Audit small synchronization errors offline on an identical trimmed support."""
    shifts = range(-DIAGNOSTIC_SHIFT, DIAGNOSTIC_SHIFT + 1)
    scores = []
    for shift in shifts:
        pairs = []
        for frame in frames:
            start = frame.start + DIAGNOSTIC_SHIFT
            stop = frame.stop - DIAGNOSTIC_SHIFT
            if stop - start >= 30:
                pair = np.column_stack(
                    (reference[start:stop], output[start + shift : stop + shift])
                )
                pairs.append(pair - pair.mean(axis=0))
        if not pairs:
            return None, None
        joined = np.concatenate(pairs)
        r = waveform(joined[:, 0], joined[:, 1])["signed_r"]
        if r is not None:
            scores.append((abs(r), shift))
    zero = next((value for value, shift in scores if shift == 0), None)
    return zero, max((value for value, _ in scores), default=None)


def score_readout(time, radar, output, marks):
    setup = (time >= 0.5) & (time < SETUP_S)
    rank = radar[setup & np.isfinite(radar)]
    if len(rank) < 110:
        raise ValueError("Incomplete radar setup")
    low, middle, high = np.quantile(rank, [0.1, 0.5, 0.9])
    if high - low < 1e-8:
        raise ValueError("Insufficient radar motion during setup")
    reference = (radar - middle) / (high - low)
    evaluation = time >= SETUP_S
    plateau = None
    if marks is not None:
        start, stop = marks
        if start < SETUP_S + 1 or stop > time[-1] or stop - start < 5.5:
            raise ValueError("Hold overlaps setup or lacks four settled seconds")
        plateau = (time >= start + 0.75) & (time < start + 4.75)
        evaluation &= (time < start - 1) | (time > stop + 1)

    # Center each separate movement region for the within-breath comparison.
    common = evaluation & np.isfinite(reference) & np.isfinite(output)
    frames = list(spans(common))
    pairs = []
    for frame in frames:
        if frame.stop - frame.start >= 30:
            pair = np.column_stack((reference[frame], output[frame]))
            pairs.append(pair - pair.mean(axis=0))
    r = None
    if pairs:
        joined = np.concatenate(pairs)
        r = waveform(joined[:, 0], joined[:, 1])["signed_r"]
    trimmed, shifted = shift_diagnostic(frames, reference, output)
    scale_ratio = None
    if common.sum() >= 30:
        ref_span = np.ptp(np.quantile(reference[common], [0.1, 0.9]))
        if ref_span > 1e-8:
            scale_ratio = float(
                np.ptp(np.quantile(output[common], [0.1, 0.9])) / ref_span
            )
    result = {
        "r_in_sensor_y_convention": r,
        "absolute_within_region_r": abs(r) if r is not None else None,
        "absolute_trimmed_r": trimmed,
        "absolute_best_half_second_shift_r_diagnostic": shifted,
        "excursion_ratio": scale_ratio,
        "absolute_output_center_units": float(abs(np.median(output[common])))
        if common.any()
        else None,
        "breathing_coverage": float(common.sum() / evaluation.sum()),
    }
    if (
        plateau is not None
        and plateau.sum() >= 39
        and np.isfinite(output[plateau]).all()
        and np.isfinite(reference[plateau]).all()
    ):
        static = hold(time[plateau], reference[plateau], output[plateau])
        result.update(
            radar_flat=static["reference_motion_range"] <= RADAR_FLAT_SPAN,
            radar_hold_range=static["reference_motion_range"],
            output_hold_range=static["output_motion_range"],
            absolute_output_hold_drift=abs(static["signed_drift"]),
        )
    return result


def summarize(rows):
    fields = (
        "absolute_within_region_r",
        "absolute_trimmed_r",
        "absolute_best_half_second_shift_r_diagnostic",
        "excursion_ratio",
        "absolute_output_center_units",
        "breathing_coverage",
    )
    grouped = {}
    for row in rows:
        for strategy, methods in row["methods"].items():
            for name, result in methods.items():
                if result["absolute_within_region_r"] is not None:
                    key = f"{row['posture']}/{row['condition']}/{strategy}/{name}"
                    grouped.setdefault(key, []).append(result)
    output = {}
    for key, records in grouped.items():
        flat = [row for row in records if row.get("radar_flat")]
        summary = {
            "recordings": len(records),
            "above_absolute_r_0.90": sum(
                row["absolute_within_region_r"] >= 0.9 for row in records
            ),
            "flat_radar_holds": len(flat),
        }
        for field in fields:
            values = [row[field] for row in records if row[field] is not None]
            summary[field] = float(np.median(values)) if values else None
        if flat:
            for field in (
                "radar_hold_range",
                "output_hold_range",
                "absolute_output_hold_drift",
            ):
                summary[field] = float(np.median([row[field] for row in flat]))
        output[key] = summary
    return output


def run(path):
    rows, skipped = [], []
    sessions, calibration = {}, {}
    with ZipFile(path) as source:
        bases = sorted(
            name.removesuffix("movesense_acc.csv")
            for name in source.namelist()
            if name.endswith("/movesense_acc.csv")
        )
        for base in bases:
            subject, posture, condition, _ = base.split("/")
            try:
                time, gravity, radar, marks = read_session(source, base)
                if condition == "Rest":
                    if marks[0] < SETUP_S + 1:
                        raise ValueError("Hold begins before the setup separation")
                    calibration[subject, posture] = frozen_maps(gravity, time)
                sessions[subject, posture, condition] = time, gravity, radar, marks
            except (ValueError, KeyError) as error:
                skipped.append({"recording": base.rstrip("/"), "reason": str(error)})
    for (subject, posture, condition), (
        time,
        gravity,
        radar,
        marks,
    ) in sessions.items():
        strategies = {"same_posture_rest": calibration.get((subject, posture), {})}
        if posture == "Lying":
            strategies["seated_rest"] = calibration.get((subject, "Sitting"), {})
        try:
            methods = {
                strategy: {
                    method: score_readout(
                        time, radar, (gravity @ axis - center) / scale, marks
                    )
                    for method, (axis, center, scale) in mapping.items()
                }
                for strategy, mapping in strategies.items()
            }
        except ValueError as error:
            skipped.append(
                {"recording": f"{subject}/{posture}/{condition}", "reason": str(error)}
            )
            continue
        rows.append(
            {
                "wearer": subject,
                "posture": posture,
                "condition": condition,
                "methods": methods,
            }
        )
    return {"recordings": rows, "skipped": skipped, "summary": summarize(rows)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    print(json.dumps(run(args.archive), indent=2, allow_nan=False))
