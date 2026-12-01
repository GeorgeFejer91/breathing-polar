"""Build a private browser replay file from the condition index and MPI pilot replay."""

from bisect import bisect_right
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile


DATA = Path(__file__).resolve().parents[1] / "data"
HERTZ = 20
DURATION = 40
MAX_FRAME_AGE_S = 0.15
POLAR_FIELDS = ("polar_chest_pca_feedback", "polar_chest_dt_feedback")
NATIVE_FORMAT = "respyra-original-replay-v1"


def unit_height(value):
    return round(min(1.0, max(0.0, value)), 5) if math.isfinite(value) else None


def time_grid(samples):
    times, values, _ = zip(*samples, strict=True)
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Replay frames are not in increasing trial time")
    result = []
    for frame in range(1 + HERTZ * DURATION):
        time = frame / HERTZ
        index = bisect_right(times, time) - 1
        available = index >= 0 and time - times[index] <= MAX_FRAME_AGE_S
        result.append(values[index] if available else (None,) * 4)
    return result


def export(data):
    replay_dir = data / "reconstructed-feedback"
    csv_path = replay_dir / "pilot-feedback-reconstructed.csv"
    manifest = json.loads((replay_dir / "reconstruction.json").read_text(encoding="utf-8"))
    with csv_path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != manifest["csv_sha256"]:
            raise ValueError("Pilot feedback CSV differs from its manifest")
    calibrated = {row["recording_id"]: row["calibration"] for row in manifest["recordings"]}
    groups = defaultdict(list)
    previous_belt_sample = {}
    cue_hues = {}
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            recording = row["recording_id"]
            cal = calibrated[recording]
            lo, hi = cal["display_min_n"], cal["display_max_n"]
            target = (float(row["target_force_n"]) - lo) / (hi - lo)
            values = tuple(unit_height(value) for value in (
                target, *(float(row[key]) for key in ("vernier_feedback", *POLAR_FIELDS)),
            ))
            key = (recording, row["trial_number"], row["condition"])
            time = float(row["trial_time_s"])
            age = float(row["vernier_sample_age_s"])
            belt_sample = time - age
            previous = previous_belt_sample.get(key)
            if not row["condition"].endswith("_no_feedback") and math.isfinite(age):
                if previous is not None and belt_sample - previous > 0.00001:
                    center = cal["center_n"]
                    force = float(row["vernier_force_n"])
                    shown = center + float(row["feedback_gain"]) * (force - center)
                    error = abs(float(row["target_force_n"]) - shown)
                    cue_hues[key] = round(120 * (1 - math.sqrt(min(error / 3, 1))))
                previous_belt_sample[key] = belt_sample
            groups[key].append((time, values, cue_hues.get(key)))

    slots = defaultdict(dict)
    native = defaultdict(list)
    with (data / "condition-ordered" / "trial-index.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            recording, number, condition = (row[key] for key in ("recording_id", "trial_number", "condition"))
            slot = (condition, int(row["condition_repeat"]))
            if recording in slots[slot]:
                raise ValueError(f"Duplicate recording for condition {slot}")
            frames = groups.pop((recording, number, condition))
            slots[slot][recording] = time_grid(frames)
            native[recording].append((int(number), float(row["tracking_start_s"]), float(row["tracking_end_s"]),
                                      condition, slot[1], frames))
    pilots = ("pilot-01", "pilot-02")
    expected_repeats = set(range(1, 7))
    if (groups or len(slots) != 36 or any(set(tracks) != set(pilots) for tracks in slots.values())
            or any({repeat for name, repeat in slots if name == condition} != expected_repeats for condition, _ in slots)):
        raise ValueError("Expected six matched repeats for each of the six conditions")

    payload = {
        "format": "respyra-replay-v1", "step_s": 1 / HERTZ, "duration_s": DURATION,
        "trials": [{"condition": condition, "repeat": repeat, "tracks": [tracks[pilot] for pilot in pilots]}
                   for (condition, repeat), tracks in slots.items()],
    }
    output = data / "replay" / "respyra-pilot-replay.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, payload)

    recordings = []
    for recording in pilots:
        ordered = sorted(native[recording])
        origin = ordered[0][1]
        recordings.append([
            {"condition": condition, "repeat": repeat, "start_ms": round(1000 * (start - origin)),
             "end_ms": round(1000 * (end - origin)),
             "frames": [[round(1000 * time), *positions, hue] for time, positions, hue in frames]}
            for _, start, end, condition, repeat, frames in ordered
        ])
    write_json(output.with_name("respyra-original-replay.json"), {"format": NATIVE_FORMAT, "recordings": recordings})
    print(f"Wrote {len(slots)} paired replay slots and both original timelines to {output.parent}")


def write_json(output, payload):
    with NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False) as handle:
        temp = Path(handle.name)
        json.dump(payload, handle, separators=(",", ":"), allow_nan=False)
    temp.replace(output)


if __name__ == "__main__":
    export(DATA)
