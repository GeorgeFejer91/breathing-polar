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


def unit_height(value):
    return round(min(1.0, max(0.0, value)), 5) if math.isfinite(value) else None


def time_grid(samples):
    times, values = zip(*samples, strict=True)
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
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            recording = row["recording_id"]
            cal = calibrated[recording]
            lo, hi = cal["display_min_n"], cal["display_max_n"]
            target = (float(row["target_force_n"]) - lo) / (hi - lo)
            values = tuple(unit_height(value) for value in (
                target, *(float(row[key]) for key in ("vernier_feedback", *POLAR_FIELDS)),
            ))
            groups[recording, row["trial_number"], row["condition"]].append((float(row["trial_time_s"]), values))

    slots = defaultdict(dict)
    with (data / "condition-ordered" / "trial-index.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            recording, number, condition = (row[key] for key in ("recording_id", "trial_number", "condition"))
            slot = (condition, int(row["condition_repeat"]))
            if recording in slots[slot]:
                raise ValueError(f"Duplicate recording for condition {slot}")
            slots[slot][recording] = time_grid(groups.pop((recording, number, condition)))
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
    with NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False) as handle:
        temp = Path(handle.name)
        json.dump(payload, handle, separators=(",", ":"), allow_nan=False)
    temp.replace(output)
    print(f"Wrote {len(slots)} paired replay slots to {output}")


if __name__ == "__main__":
    export(DATA)
