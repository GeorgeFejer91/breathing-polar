# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Compare scalar inertial and strain-gauge levels during strain-labelled holds.

Run with the original Breath_dataset_and_apps.zip (doi:10.34808/ray2-4g53).
The paper (doi:10.1038/s41597-025-04625-5) describes published classes 1 and
3 as retention after exhalation and inhalation. In the archive's raw labelled
TXT files these are 0 and 2: scripts/load_data.py:save_sequences adds one to
each original tag; scripts/categorise_by_model.py:save_tagged_data subtracts
one for export. The archive README describes the directories, not this mapping.

The two mixed-pattern 'test' files contain both labels under one fixed setup.
The 'yellow' file is a supplementary retention task described as tensometer-only
in the paper despite the paired scalar files in the release. WitMotion uses
tilt-angle readings. Neither stream supplies the Polar XYZ data needed to test
its geometry or timing correction. Labels refer to processed strain timestamps;
airflow and a prescribed four-phase box sequence were not recorded.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from benchmark_volitional_packet_trend import HZ, calibration_span, forecast
from polar_signal_processing import ema

STATES = {0: "after_exhale", 2: "after_inhale"}
MOTION_LIMITS = (None, 0.05, 0.10, 0.20)
CHANNELS = ("strain", "direct", "smooth_0.12s")
SETUP_SECONDS = 20
HOLD_SECONDS = 4


def fixed_scale(stamps, values):
    """Freeze each channel's own 5th/95th percentiles over its first 20 s."""
    setup = values[stamps < stamps[0] + SETUP_SECONDS]
    span = calibration_span(stamps, values)
    if not np.isfinite(span) or span <= 0:
        raise ValueError("Missing or flat setup signal")
    return (values - np.quantile(setup, 0.05)) / span


def score_record(acceleration, gauge, annotations):
    at, av = acceleration
    gt, gv = gauge
    _, tags, lt = annotations
    for stamps in (at, gt, lt):
        if (
            not len(stamps)
            or not np.isfinite(stamps).all()
            or np.any(np.diff(stamps) <= 0)
        ):
            raise ValueError("Expected finite, strictly increasing source timestamps")
    if not np.isin(tags, [-1, 0, 1, 2, 999]).all():
        raise ValueError("Unknown phase label in released TXT data")
    grid = np.arange(np.floor(min(at[-1], gt[-1]) * HZ) + 1) / HZ
    # Use the same sample-and-hold and fixed scale as the earlier scalar audit.
    # The gauge never sets the scalar direction, scale, filter or output.
    direct = forecast(at, fixed_scale(at, av), None, grid, None)
    strain = forecast(gt, fixed_scale(gt, gv), None, grid, None)
    smooth = np.full_like(direct, np.nan)
    fresh = np.flatnonzero(np.isfinite(direct))
    for segment in np.split(fresh, np.flatnonzero(np.diff(fresh) > 1) + 1):
        if len(segment):
            smooth[segment] = ema(direct[segment], 0.12)
    samples = np.column_stack((strain, direct, smooth))
    bouts = []
    # Do not merge over movement, an unknown label or a gap in the 10 Hz annotation.
    changes = np.flatnonzero((tags[1:] != tags[:-1]) | (np.diff(lt) > 0.35)) + 1
    for ix in np.split(np.arange(len(lt)), changes):
        tag = tags[ix[0]]
        if tag not in STATES:
            continue
        start, end = lt[ix[[0, -1]]]
        bout = {
            "state": STATES[tag],
            "start_s": float(start),
            "duration_s": float(end - start),
        }
        bouts.append(bout)
        if start < max(at[0], gt[0]) + SETUP_SECONDS:
            bout["status"] = "began_during_setup"
            continue
        if end - start + 1e-9 < HOLD_SECONDS:
            bout["status"] = "short"
            continue
        # Half-open window on an integer 10 Hz grid. No relabelling or shifting
        # to a quieter interval within the bout.
        first = int(np.ceil(start * HZ - 1e-9))
        window = samples[first : first + HOLD_SECONDS * HZ]
        if len(window) != HOLD_SECONDS * HZ or not np.isfinite(window).all():
            bout["status"] = "missing_signal"
            continue
        bout["status"] = "scored"
        for name, wave in zip(CHANNELS, window.T, strict=True):
            bout[name] = {
                "level": float(np.median(wave)),
                "motion": float(np.ptp(np.quantile(wave, [0.05, 0.95]))),
                "drift": float(np.mean(wave[-HZ:]) - np.mean(wave[:HZ])),
            }
    return bouts


def median(values):
    return float(np.median(values)) if len(values) else None


def summarize(bouts, limit):
    kept = [
        b
        for b in bouts
        if b["status"] == "scored" and (limit is None or b["strain"]["motion"] <= limit)
    ]
    by_state = {
        state: [b for b in kept if b["state"] == state] for state in STATES.values()
    }
    states = {}
    for state, group in by_state.items():
        result = {"n": len(group)}
        for channel in CHANNELS:
            result[channel] = {
                key: median([b[channel][key] for b in group])
                for key in ("level", "motion", "drift")
            }
            if channel != "strain":
                for key in ("level", "drift"):
                    error = [b[channel][key] - b["strain"][key] for b in group]
                    result[channel][f"median_signed_{key}_error"] = median(error)
                    result[channel][f"median_absolute_{key}_error"] = median(
                        np.abs(error)
                    )
        states[state] = result
    low, high = by_state["after_exhale"], by_state["after_inhale"]
    contrast = None
    if low and high:
        # A contrast only within one continuous recording on one setup scale.
        # Each possible high/low comparison is descriptive and reuses bouts.
        differences = {
            ch: np.subtract.outer(
                [b[ch]["level"] for b in high], [b[ch]["level"] for b in low]
            )
            for ch in CHANNELS
        }
        reference = differences["strain"]
        contrast = {"all_high_low_combinations": int(reference.size)}
        for ch, diffs in differences.items():
            delta = (
                states["after_inhale"][ch]["level"]
                - states["after_exhale"][ch]["level"]
            )
            contrast[ch] = {
                "high_minus_low": delta,
                "high_greater": int((diffs > 0).sum()),
            }
            if ch != "strain":
                ref_delta = contrast["strain"]["high_minus_low"]
                contrast[ch].update(
                    {
                        "difference_gain": delta / ref_delta
                        if abs(ref_delta) > 1e-9
                        else None,
                        "signed_difference_error": delta - ref_delta,
                        "direction_matches_strain": int(
                            ((diffs * reference) > 0).sum()
                        ),
                    }
                )
    return {"by_state": states, "contrast": contrast}


def analyze_archive(path, *, details=False):
    recordings = {}
    with ZipFile(path) as archive:

        def read(member, header=0):
            with archive.open(member) as stream:
                return np.loadtxt(stream, delimiter=",", skiprows=header, unpack=True)

        for sensor in ("inode_acc", "wit_motion_acc"):
            recordings[sensor] = {}
            prefix = f"data/tens/synchronous_with_{sensor}/"
            for name in sorted(archive.namelist()):
                if not name.startswith(prefix + "labelled/tens_") or not name.endswith(
                    ".txt"
                ):
                    continue
                condition = Path(name).stem.removeprefix("tens_")

                bouts = score_record(
                    read(f"data/{sensor}/raw/acc_{condition}.csv", 1),
                    read(f"{prefix}raw/tens_{condition}.csv", 1),
                    read(name),
                )
                counts = {
                    state: {
                        status: sum(
                            b["state"] == state and b["status"] == status for b in bouts
                        )
                        for status in (
                            "began_during_setup",
                            "short",
                            "missing_signal",
                            "scored",
                        )
                    }
                    for state in STATES.values()
                }
                record = {
                    "counts": counts,
                    "stability": {
                        ("all" if m is None else f"{m:.2f}"): summarize(bouts, m)
                        for m in MOTION_LIMITS
                    },
                }
                if details:
                    record["bouts"] = bouts
                recordings[sensor][condition] = record
            if "test" not in recordings[sensor]:
                raise ValueError(f"Missing mixed-pattern test recording for {sensor}")
    return recordings


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument(
        "--details",
        action="store_true",
        help="Include every annotated bout and its scoring status",
    )
    args = cli.parse_args()
    print(
        json.dumps(
            analyze_archive(args.archive, details=args.details),
            indent=2,
            allow_nan=False,
        )
    )
