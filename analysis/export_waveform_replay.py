"""Project private Respyra plot rows into the approved matched-trial replay fields."""

import argparse
from collections import defaultdict
import csv
from itertools import product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


CONDITIONS = ("normal", "deep", "shallow", "normal_no_feedback", "deep_no_feedback", "shallow_no_feedback")
PILOTS = ("pilot-01", "pilot-02")
REPEATS = range(1, 7)
DURATION_MS = 40_000
COLUMNS = (
    "vernier_calibrated",
    "wave_chest_pca", "wave_chest_dt_200s", "wave_chest_dt_20s", "wave_bandpass_pca",
    "wave_signed_tilt_bandpass", "wave_rolling_pca", "wave_recursive_tangent_pca", "wave_calibration_fir",
    "adr_pca_waveform_scaled", "adr_pca_relative_amplitude_scaled", "adr_axis_mean_difference_scaled",
    "adr_moving_average_difference_scaled", "adr_axis_difference_magnitude_scaled",
    "phan_score_g", "phan_threshold_g", "phan_abs_dx_g", "phan_abs_dy_g", "phan_abs_dz_g",
    "phan_bpm", "phan_breath_events_since_previous_plot",
)


def number(value):
    if not value:
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("A replay value is not finite")
    return round(numeric, 6)


def project(rows):
    expected = list(product(CONDITIONS, REPEATS))
    groups = defaultdict(list)
    for row in rows:
        if row["row_type"] != "plot":
            continue
        slot = row["condition"], int(row["condition_repeat"])
        pilot = row["recording_id"]
        elapsed = float(row["trial_time_s"])
        if pilot not in PILOTS or slot not in expected or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Unexpected recording, condition, repeat or time in plot rows")
        if elapsed * 1000 > DURATION_MS:
            continue
        time = round(elapsed * 1000)
        track = groups[(slot, pilot)]
        if track and time <= track[-1][0]:
            raise ValueError("Expected strictly ordered, distinct millisecond samples")
        track.append([time, *(number(row[column]) for column in COLUMNS)])

    if set(groups) != set(product(expected, PILOTS)):
        raise ValueError("The projection needs both pilots for all 36 matched trials")
    return {
        "format": "respyra-waveforms-v1",
        "columns": list(COLUMNS),
        "trials": [
            {"condition": slot[0], "repeat": slot[1], "tracks": [groups[(slot, pilot)] for pilot in PILOTS]}
            for slot in expected
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as handle:
        payload = project(csv.DictReader(handle))
    with TemporaryDirectory(dir=args.output.parent) as stage:
        temporary = Path(stage) / args.output.name
        temporary.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        temporary.replace(args.output)
    count = sum(len(track) for slot in payload["trials"] for track in slot["tracks"])
    print(f"Wrote {count:,} samples across {len(payload['trials'])} matched slots and {len(COLUMNS)} display columns")


if __name__ == "__main__":
    main()
