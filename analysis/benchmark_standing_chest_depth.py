# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Compare standing chest-marker motion with measured spirometric tidal depth.

Download the SpiroN.zip participant archives at https://doi.org/10.17866/rd.salford.32587968.v3
and extract each to its own SpiroN folder. Run with --data pointing to their parent.
Expected files are SpiroN/Full Marker Set/TestK.npy and SpiroN/Spirometer Files/TestK.txt.
Only the public original full marker set is used. See Handley et al., Appendix A, Table A1
(https://doi.org/10.3390/s26185793) for the placement of these physical markers.
"""

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import ClassVar

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

DATASET = "https://doi.org/10.17866/rd.salford.32587968.v3"
DT = 0.02
SHIFTS = (-0.25, 0.0, 0.25)
SITES = {"central": ("L9_3", "L9_4"), "right": ("L11_3", "L11_4")}
OUTPUTS = (*SITES, "thickness", "shape")
BACK_MARKERS = ("L4_1", "L7_1", "L4_7", "L7_7")
RELATIVE_SITES = tuple(
    f"{site}_{mode}" for site in SITES for mode in ("half", "relative")
)


class _Type:
    """Inert stand-in for the three dtype descriptors used in the public files."""

    def __init__(self, code, align=False, copy=True):
        if code not in ("O8", "i4", "f8"):
            raise ValueError(f"Unknown archive type {code!r}")
        self.code = code

    def __setstate__(self, state):
        if state[1] not in ("<", "|"):
            raise ValueError("Unexpected byte order")


class _Array:
    """Store object lists or numeric bytes. Never instantiate archived Python types."""

    def __setstate__(self, state):
        version, self.shape, dtype, fortran, data = state
        if version != 1 or len(self.shape) > 3 or math.prod(self.shape) > 2_000_000:
            raise ValueError("Unexpected archive array size")
        self.order = "F" if fortran else "C"
        if dtype.code == "O8" and isinstance(data, list):
            self.data = data
        elif dtype.code in ("i4", "f8") and isinstance(data, bytes):
            self.data = np.frombuffer(data, dtype="<" + dtype.code)
        else:
            raise ValueError("Unexpected archive array content")
        if len(self.data) != math.prod(self.shape):
            raise ValueError("Malformed archive array")

    def values(self, dtype=None):
        return np.asarray(self.data, dtype=dtype).reshape(self.shape, order=self.order)


def _new_array(*_):
    return _Array()


def _number(dtype, raw):
    if dtype.code not in ("i4", "f8"):
        raise ValueError("Unexpected scalar")
    return np.frombuffer(raw, dtype="<" + dtype.code).item()


class _Reader(pickle._Unpickler):
    """Read the fixed primitive NumPy encoding as data. No imports or extension registry."""

    _symbols: ClassVar = {
        ("numpy.core.multiarray", "_reconstruct"): _new_array,
        ("numpy.core.multiarray", "scalar"): _number,
        ("numpy", "ndarray"): _Array,
        ("numpy", "dtype"): _Type,
    }

    def find_class(self, module, name):
        try:
            return self._symbols[module, name]
        except KeyError as exc:
            raise ValueError("Unexpected global in participant archive") from exc

    def load_reduce(self):
        args = self.stack.pop()
        func = self.stack[-1]
        if func not in (_new_array, _number, _Type):
            raise ValueError("Unexpected archive constructor")
        self.stack[-1] = func(*args)

    def load_build(self):
        state = self.stack.pop()
        value = self.stack[-1]
        if type(value) not in (_Array, _Type):
            raise ValueError("Unexpected archive state")
        value.__setstate__(state)

    # Whitelist the original protocol 3 data opcodes. Only the inert constructors
    # above may receive REDUCE or BUILD; unsupported opcodes fail closed.
    # fmt: off
    _allowed = (
        "PROTO", "MARK", "NEWTRUE", "NEWFALSE", "NONE", "STOP", "BINPUT", "LONG_BINPUT",
        "BINGET", "LONG_BINGET", "EMPTY_TUPLE", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3",
        "EMPTY_LIST", "APPEND", "APPENDS", "EMPTY_DICT", "SETITEMS", "BININT", "BININT1",
        "BININT2", "BINFLOAT", "BINUNICODE", "SHORT_BINBYTES", "BINBYTES", "GLOBAL", "REDUCE", "BUILD",
    )
    # fmt: on
    dispatch: ClassVar = {
        getattr(pickle, op)[0]: pickle._Unpickler.dispatch[getattr(pickle, op)[0]]
        for op in _allowed
    }
    dispatch[pickle.REDUCE[0]] = load_reduce
    dispatch[pickle.BUILD[0]] = load_build


def read_camera(path, *, relative_to_back=False, extra_markers=()):
    with path.open("rb") as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError("Unknown NPY header")
        if np.lib.format.read_array_header_1_0(f) != ((), False, np.dtype("O")):
            raise ValueError("Expected the original scalar trial dictionary")
        data = _Reader(f).load().data[0]
    names = {m for pair in SITES.values() for m in pair} | {
        "L1_1",
        "L1_7",
        "L13_4",
        "L1_3",
    }
    if relative_to_back:
        names.update(BACK_MARKERS)
    names.update(extra_markers)
    out = {"xyz": {m: data["xyz"][m].values(float) for m in names}}
    for key in ("time_merged", "time_front", "time_back", "volume_tet", "volumes_1Hz"):
        out[key] = data[key].values()
    return out


def relative_seconds(stamps):
    # The source supplies all times within the same day. Keep only seconds in
    # memory and never include absolute acquisition timestamps in reports.
    return np.array(
        [int(s[9:11]) * 3600 + int(s[11:13]) * 60 + float(s[13:]) for s in stamps]
    )


def unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= 1e-8:
        raise ValueError("Degenerate setup geometry")
    return vector / length


def setup_axes(xyz):
    def median(marker):
        return np.nanmedian(xyz[marker], axis=0)

    up = unit(median("L1_1") - median("L1_7"))
    ap = unit(np.cross(median("L13_4") - median("L11_4"), up))
    if ap @ (median("L9_4") - median("L1_3")) < 0:
        ap = -ap
    return up, ap


def back_frame(xyz):
    """Use shoulder and pelvic marker pairs to measure the current torso frame."""
    left_top, right_top, left_low, right_low = (xyz[k] for k in BACK_MARKERS)
    up = (left_top + right_top) / 2 - (left_low + right_low) / 2
    left = ((left_top - right_top) + (left_low - right_low)) / 2

    def normalize(vectors):
        length = np.linalg.norm(vectors, axis=-1, keepdims=True)
        present = np.isfinite(length) & (length > 1e-8)
        return np.divide(
            vectors, length, out=np.full_like(vectors, np.nan), where=present
        )

    up = normalize(up)
    return up, normalize(np.cross(left, up))


def sagittal_pitch(delta, up, anterior):
    return np.degrees(
        np.arctan2(np.sum(delta * anterior, axis=-1), -np.sum(delta * up, axis=-1))
    )


def correlation(x, y):
    x, y = np.asarray(x), np.asarray(y)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3 or min(np.ptp(x[valid]), np.ptp(y[valid])) < 1e-8:
        return np.nan
    return float(np.corrcoef(x[valid], y[valid])[0, 1])


def supported(grid, timestamps):
    stamps = np.unique(timestamps[np.isfinite(timestamps)])
    if len(stamps) < 2:
        return np.zeros(len(grid), dtype=bool)
    ids = np.searchsorted(stamps, grid)
    inside = (ids > 0) & (ids < len(stamps))
    hi = np.clip(ids, 1, len(stamps) - 1)
    return inside & (stamps[hi] - stamps[hi - 1] <= 0.15)


def sample(stamps, values, grid):
    valid = np.isfinite(values) & np.isfinite(stamps)
    if valid.sum() < 2:
        return np.full(len(grid), np.nan)
    output = np.interp(grid, stamps[valid], values[valid])
    output[~supported(grid, stamps[valid])] = np.nan
    return output


def camera_waves(data, axes, *, relative_to_back=False):
    xyz = data["xyz"]
    up, ap = axes
    merged = relative_seconds(data["time_merged"])
    elapsed = merged - merged[0]
    grid = np.arange(0, elapsed[-1] + 1e-5, DT)
    front = supported(grid, relative_seconds(data["time_front"]) - merged[0])
    both = front & supported(grid, relative_seconds(data["time_back"]) - merged[0])
    back = back_frame(xyz) if relative_to_back else None
    waves = {}
    for site, (upper, lower) in SITES.items():
        delta = xyz[lower] - xyz[upper]
        pitch = np.degrees(np.arctan2(delta @ ap, -(delta @ up)))
        waves[site] = sample(elapsed, pitch, grid)
        if back is not None:
            relative = sagittal_pitch(delta, *back)
            difference = (relative - pitch + 180) % 360 - 180
            waves[f"{site}_relative"] = sample(elapsed, relative, grid)
            waves[f"{site}_half"] = sample(elapsed, pitch + difference / 2, grid)
    thickness = xyz["L9_4"] - xyz["L1_3"]
    waves["thickness"] = sample(elapsed, thickness @ ap, grid)
    if back is not None:
        waves["thickness_relative"] = sample(
            elapsed, np.sum(thickness * back[1], axis=-1), grid
        )
    waves["shape"] = sample(elapsed, data["volume_tet"], grid)
    for name, wave in waves.items():
        valid = np.isfinite(wave) & (front if name in SITES else both)
        count = np.convolve(valid.astype(int), np.ones(10, dtype=int))[: len(wave)]
        smoothed = np.convolve(np.where(valid, wave, 0), np.ones(10) / 10)[: len(wave)]
        smoothed[count != 10] = np.nan
        waves[name] = smoothed
    sync_volume = sample(elapsed, data["volumes_1Hz"], grid)
    return grid, waves, sync_volume


def turning_points(volume):
    good = np.flatnonzero(np.isfinite(volume))
    if len(good) < 11:
        return np.full(len(volume), np.nan), np.array([], int), np.array([], int)
    # This offline smoothing locates turns only. Depth uses the original Vol column.
    smooth = uniform_filter1d(
        np.interp(np.arange(len(volume)), good, volume[good]), 11, mode="nearest"
    )
    hi = signal.find_peaks(smooth, prominence=0.05, width=10)[0]
    lo = signal.find_peaks(-smooth, prominence=0.05, width=10)[0]
    return smooth, hi, lo


def sync_event(volume):
    smooth, hi, lo = turning_points(volume)
    events = []
    for peak in hi:
        previous = lo[lo < peak]
        if len(previous):
            start = previous[-1]
            events.append((float(smooth[peak] - smooth[start]), int(start), int(peak)))
    later = [e for e in events if e[2] > len(volume) // 2]
    if not later:
        return None
    depth, start, peak = max(later)
    earlier = [e[0] for e in events if e[2] < start]
    ratio = depth / np.median(earlier) if earlier else np.nan
    return start, peak, float(ratio)


def previous_sample(stamps, values, grid):
    indices = np.searchsorted(stamps, grid, side="right") - 1
    return np.where(indices >= 0, values[indices], np.nan)


def paired_trial(
    camera, spiro, *, match_waveforms=False, step_signals=(), phase_calibration=None
):
    grid, waves, sync_volume = camera
    t, volume = spiro[:, 0] / 1000, spiro[:, 1]
    t = t - t[0]
    if not np.allclose(np.diff(t), DT):
        raise ValueError("Expected a complete 50 Hz spirometer record")
    ce, se = sync_event(sync_volume), sync_event(volume)
    if ce is None or se is None:
        return None
    lag = grid[ce[1]] - t[se[1]]
    # Independent registration check using entire signals as in the paper. It
    # characterizes uncertain sync-breath identification; it never shifts the test.
    finite = np.flatnonzero(np.isfinite(sync_volume))
    smooth_shape = np.interp(np.arange(len(grid)), finite, sync_volume[finite])
    volume_corr = signal.correlate(
        signal.detrend(volume), smooth_shape - smooth_shape.mean()
    )
    xcorr_lag = (
        -signal.correlation_lags(len(volume), len(grid))[volume_corr.argmax()] * DT
    )
    _, peaks, valleys = turning_points(volume)
    stop = min(t[se[0]], grid[ce[0]] - lag - max(SHIFTS))
    common = (
        (t <= stop)
        & (t + lag + min(SHIFTS) >= grid[0])
        & (t + lag + max(SHIFTS) <= grid[-1])
    )
    intervals = []
    for peak in peaks[common[peaks]]:
        following = valleys[valleys > peak]
        if len(following):
            valley = following[0]
            if common[valley] and not np.any((peaks > peak) & (peaks < valley)):
                intervals.append((peak, valley))
    result = {
        "sync_lag_s": lag,
        "xcorr_lag_s": xcorr_lag,
        "sync_ratios": [ce[2], se[2]],
        "shifts": {},
    }
    for dt in SHIFTS:
        aligned = {
            key: (previous_sample if key in step_signals else sample)(
                grid, w, t + lag + dt
            )
            for key, w in waves.items()
        }
        wave_samples = (
            common & np.all(np.isfinite(list(aligned.values())), axis=0)
            if match_waveforms
            else common
        )
        breaths = []
        for a, b in intervals:
            row = {"liters": float(volume[a] - volume[b])}
            for key, w in aligned.items():
                row[key] = (
                    float(w[a] - w[b]) if np.isfinite(w[a : b + 1]).all() else None
                )
            breaths.append(row)
        result["shifts"][dt] = {
            "wave_r": {
                k: correlation(w[wave_samples], volume[wave_samples])
                for k, w in aligned.items()
            },
            "breaths": breaths,
        }
        if dt == 0 and phase_calibration:
            from score_wearer_control import cycle_score

            center, scale = phase_calibration["reference"]
            ref = np.where(wave_samples, (volume - center) / scale, np.nan)
            result["phase"] = {
                key: cycle_score(
                    t, ref, np.where(wave_samples, (aligned[key] - c) / s, np.nan), 0.1
                )
                for key, (c, s) in phase_calibration.items()
                if key != "reference"
            }
    return result


def finite_stats(values):
    rows = np.array([v for v in values if np.isfinite(v)], dtype=float)
    if not len(rows):
        return {
            "people": 0,
            "q25": None,
            "median": None,
            "q75": None,
            "min": None,
            "max": None,
            "positive": 0,
            "at_least_0.9": 0,
        }
    q25, median, q75 = np.percentile(rows, [25, 50, 75])
    return {
        "people": len(rows),
        "q25": float(q25),
        "median": float(median),
        "q75": float(q75),
        "min": float(rows.min()),
        "max": float(rows.max()),
        "positive": int(sum(rows > 0)),
        "at_least_0.9": int(sum(rows >= 0.9)),
    }


def summarize(
    people,
    shift=0.0,
    selection=None,
    required=(),
    *,
    outputs=OUTPUTS,
    oriented_sites=SITES,
):
    methods = {}
    alternatives = {
        **{k: (k, False) for k in outputs},
        **{f"{k}_setup_sign": (k, True) for k in oriented_sites},
    }
    for method, (key, oriented) in alternatives.items():
        by_person = {}
        all_depths = []
        opportunities = covered = correct = 0
        for person, record in people.items():
            sign = record["setup_sign"].get(key, 1) if oriented else 1
            depths, centered, trial_r = [], [], []
            for trial in record["trials"].values():
                if selection is not None and not selection(trial):
                    continue
                batch = trial["shifts"][shift]
                trial_r.append(sign * batch["wave_r"][key])
                opportunities += len(batch["breaths"])
                pairs = [
                    (sign * b[key], b["liters"])
                    for b in batch["breaths"]
                    if b[key] is not None
                    and np.isfinite(sign)
                    and all(b[k] is not None for k in required)
                ]
                if pairs:
                    rows = np.array(pairs)
                    depths.extend(pairs)
                    centered.extend(rows - rows.mean(axis=0))
            if not depths:
                continue
            rows = np.array(depths)
            all_depths.extend(rows[:, 1])
            covered += len(rows)
            correct += int(np.sum(rows[:, 0] > 0))
            finite_r = [v for v in trial_r if np.isfinite(v)]
            by_person[person] = {
                "covered": len(rows),
                "depth_r": correlation(*rows.T),
                "within_trial_centered_depth_r": correlation(*np.asarray(centered).T),
                "median_trial_waveform_r": np.median(finite_r) if finite_r else np.nan,
            }
        methods[method] = {
            "reference_expirations": opportunities,
            "covered_expirations": covered,
            "direction_correct": correct,
            "reference_liters_p10_median_p90": np.percentile(
                all_depths, [10, 50, 90]
            ).tolist()
            if all_depths
            else [],
            **{
                metric: finite_stats([entry[metric] for entry in by_person.values()])
                for metric in (
                    "depth_r",
                    "within_trial_centered_depth_r",
                    "median_trial_waveform_r",
                )
            },
            "per_person": by_person,
        }
    return methods


def trial_files(folder, suffix):
    return {
        f.stem.casefold(): f
        for f in folder.iterdir()
        if f.suffix.casefold() == suffix
        and f.stem.casefold().startswith("test")
        and f.stem[4:].isdigit()
    }


def register_subject(folder, *, relative_to_back=False):
    cameras = trial_files(folder / "Full Marker Set", ".npy")
    references = trial_files(folder / "Spirometer Files", ".txt")
    missing = [
        {"trial": key, "missing": "camera" if key not in cameras else "spirometer"}
        for key in sorted(cameras.keys() ^ references.keys())
    ]
    if "test1" not in cameras:
        return {
            "setup_sign": {},
            "trials": {},
            "missing": missing,
            "setup_available": False,
        }
    setup = read_camera(cameras["test1"], relative_to_back=relative_to_back)
    axes = setup_axes(setup["xyz"])
    _, waves, _ = camera_waves(setup, axes, relative_to_back=relative_to_back)
    oriented_sites = (*SITES, *RELATIVE_SITES) if relative_to_back else SITES
    signs = {
        k: float(np.sign(correlation(waves[k], waves["thickness"])))
        for k in oriented_sites
    }
    trials = {}
    for key in sorted((cameras.keys() & references.keys()) - {"test1"}):
        data = read_camera(cameras[key], relative_to_back=relative_to_back)
        reference = np.loadtxt(references[key], skiprows=1)
        trial = paired_trial(
            camera_waves(data, axes, relative_to_back=relative_to_back),
            reference,
            match_waveforms=relative_to_back,
        )
        if trial is None:
            missing.append({"trial": key, "missing": "identifiable sync maneuver"})
        else:
            trials[key] = trial
    return {
        "setup_sign": signs,
        "trials": trials,
        "missing": missing,
        "setup_available": True,
    }


def clean(value):
    """JSON null for insufficient data or an undefined correlation."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def back_frame_report(people, trials):
    outputs = (*OUTPUTS, *RELATIVE_SITES, "thickness_relative")
    sites = (*SITES, *RELATIVE_SITES)

    def concordant(trial):
        return abs(trial["sync_lag_s"] - trial["xcorr_lag_s"]) <= 0.5

    return clean(
        {
            "source": DATASET,
            "participants": len(people),
            "paired_later_trials": len(trials),
            "concordant_later_trials": sum(map(concordant, trials)),
            "earlier_setup_signs": {k: v["setup_sign"] for k, v in people.items()},
            "matched": summarize(
                people, outputs=outputs, required=outputs, oriented_sites=sites
            ),
            "matched_concordant": summarize(
                people,
                outputs=outputs,
                required=outputs,
                oriented_sites=sites,
                selection=concordant,
            ),
        }
    )


def report(data, *, relative_to_back=False):
    folders = sorted(
        (p for p in data.glob("Spiro*") if p.is_dir() and p.name[5:].isdigit()),
        key=lambda p: int(p.name[5:]),
    )
    if not folders:
        raise ValueError(f"No extracted SpiroN participant folders under {data}")
    people = {
        p.name: register_subject(p, relative_to_back=relative_to_back) for p in folders
    }
    trials = [t for p in people.values() for t in p["trials"].values()]
    if not trials:
        raise ValueError("No paired later trials with a sync maneuver")
    if relative_to_back:
        return back_frame_report(people, trials)
    lag_error = [abs(t["sync_lag_s"] - t["xcorr_lag_s"]) for t in trials]

    def concordant(t):
        return abs(t["sync_lag_s"] - t["xcorr_lag_s"]) <= 0.5

    def distinctive(t):
        return min(t["sync_ratios"]) >= 1.5

    def comparison(shift=0.0, selection=None, required=()):
        out = summarize(people, shift, selection, required)
        return {
            k: {
                field: v[field]
                for field in (
                    "reference_expirations",
                    "covered_expirations",
                    "direction_correct",
                    "depth_r",
                )
            }
            for k, v in out.items()
        }

    return clean(
        {
            "source": DATASET,
            "setup": "Test1 optical geometry and optional optical-thickness polarity, no spirometry",
            "units": {
                "central": "degrees",
                "right": "degrees",
                "thickness": "mm",
                "shape": "liters",
                "reference": "liters",
            },
            "participants": len(people),
            "available_setups": sum(p["setup_available"] for p in people.values()),
            "paired_later_trials": len(trials),
            "excluded_or_unpaired": {
                k: p["missing"] for k, p in people.items() if p["missing"]
            },
            "setup_polarities": {k: p["setup_sign"] for k, p in people.items()},
            "primary": summarize(people),
            "sensitivity": {
                "same_expirations_central_and_shape": {
                    k: v
                    for k, v in comparison(required=("central", "shape")).items()
                    if k in ("central", "central_setup_sign", "shape")
                },
                "same_reference_expirations_minus_0.25_s": comparison(-0.25),
                "same_reference_expirations_plus_0.25_s": comparison(0.25),
                "sync_vs_xcorr_absolute_difference_s_p50_max": [
                    float(np.median(lag_error)),
                    float(max(lag_error)),
                ],
                "sync_methods_within_0.5_s_trials": sum(map(concordant, trials)),
                "sync_methods_within_0.5_s": comparison(selection=concordant),
                "both_sync_depths_at_least_1.5_times_previous_median_trials": sum(
                    map(distinctive, trials)
                ),
                "both_sync_depths_at_least_1.5_times_previous_median": comparison(
                    selection=distinctive
                ),
            },
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Parent of the extracted SpiroN participant folders",
    )
    cli.add_argument(
        "--back-frame",
        action="store_true",
        help="Compare tilt with torso orientation removed",
    )
    args = cli.parse_args()
    print(
        json.dumps(
            report(args.data, relative_to_back=args.back_frame),
            indent=2,
            allow_nan=False,
        )
    )
