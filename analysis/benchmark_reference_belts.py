# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8", "openpyxl==3.1.5"]
# ///
"""Compare two recorded respiratory belts with the co-worn Vernier at published row times.

Input is the unmodified Alsagri et al. archive (doi:10.5281/zenodo.22101287).
The authors aligned the separate force recorder before release. Rows have task
labels and a nominal 10 Hz cadence, without per-sensor timestamps. No additional
alignment, polarity correction, missing-row interpolation or signal fit is used.
"""

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
from benchmark_uncued_breaths import score

ARCHIVE_MD5 = "47cca69ad0eb4f6dfb02641a73116a35"
CHANNELS = ("Force", "RIP", "PZT")
PHASES = {"normal_breathing": "natural", "controlled_breathing": "controlled"}
HZ = 10
SETUP = 30 * HZ
LENGTH = 60 * HZ
CONTROL_SKIP = 5 * HZ


def read_blocks(rows):
    """Keep contiguous rows from the first block of each selected activity."""
    header = [str(c).strip().lower() for c in next(rows)]
    indices = [header.index(c.lower()) for c in CHANNELS]
    # One published worksheet (A_P_52) spells the column heading "Tasl".
    task_index = header.index("task" if "task" in header else "tasl")
    limits = {"natural": SETUP + LENGTH, "controlled": CONTROL_SKIP + LENGTH}
    blocks, seen = {k: [] for k in limits}, set()
    previous = None
    active = None
    for row in rows:
        task = PHASES.get(str(row[task_index]).strip().lower())
        if task != previous:
            active = task if task is not None and task not in seen else None
            seen.add(task)
            previous = task
        if active and len(blocks[active]) < limits[active]:
            blocks[active].append([row[i] for i in indices])
        if all(len(blocks[k]) >= limit for k, limit in limits.items()):
            break
    return {
        task: np.array(
            [
                [v if isinstance(v, (int, float)) else np.nan for v in row]
                for row in raw
            ],
            dtype=float,
        ).reshape(-1, len(CHANNELS))
        for task, raw in blocks.items()
    }


def compare_window(setup, window):
    """Score one belt pair. Missing samples exclude the fixed window as a whole."""
    if len(setup) != SETUP or not np.isfinite(setup).all():
        return {"excluded": "incomplete initial 30 s natural setup"}
    low, high = np.quantile(setup, (0.05, 0.95), axis=0)
    if np.any(high <= low):
        return {"excluded": "zero setup 5th-to-95th percentile span"}
    if len(window) != LENGTH or not np.isfinite(window).all():
        return {"excluded": "incomplete fixed 60 s evaluation"}
    reference, other = ((window - low) / (high - low)).T
    varying = np.ptp(reference) > 0 and np.ptp(other) > 0
    corr = float(np.corrcoef(reference, other)[0, 1]) if varying else None
    events = score(np.arange(LENGTH) / HZ, reference, other)
    result = {"r": corr, "belt_cycles": events["belt_cycles"]}
    for landmark in ("peaks", "troughs"):
        result[landmark] = {
            k: events[landmark][k]
            for k in (
                "belt",
                "polar",
                "matched",
                "median_signed_s",
                "median_absolute_s",
            )
        }
        # The common scorer calls the candidate "polar". Here it is a second belt.
        result[landmark]["other"] = result[landmark].pop("polar")
    result["matched_cycles"] = events["at_matched_turns"]["rise"]["n"]
    for where in ("at_belt_turns", "at_matched_turns"):
        result[where] = {}
        for direction in ("rise", "fall"):
            part = events[where][direction]
            result[where][direction] = {
                k: part[k]
                for k in (
                    "spearman",
                    "median_signed_gain",
                    "correct_direction",
                    "positive_belt_excursions",
                )
            }
    return result


def participant(blocks):
    setup = blocks["natural"][:SETUP]
    windows = {
        "natural": blocks["natural"][SETUP : SETUP + LENGTH],
        "controlled": blocks["controlled"][CONTROL_SKIP : CONTROL_SKIP + LENGTH],
    }
    result = {}
    for phase, window in windows.items():
        result[phase] = {}
        for column, name in enumerate(CHANNELS[1:], 1):
            pair = [0, column]
            result[phase][name] = compare_window(setup[:, pair], window[:, pair])
    return result


def distribution(values):
    values = [v for v in values if v is not None]
    return {
        "people": len(values),
        "p25_median_p75": np.quantile(values, (0.25, 0.50, 0.75)).tolist()
        if values
        else None,
    }


def ratio(n, d):
    return n / d if d else None


def summarize(results):
    excluded = Counter(r["excluded"] for r in results if "excluded" in r)
    rows = [r for r in results if "excluded" not in r]
    corr = [r["r"] for r in rows if r["r"] is not None]
    corr90 = sum(r >= 0.9 for r in corr)
    out = {
        "scored_people": len(rows),
        "excluded_people": dict(excluded),
        "r": distribution(corr),
        "r_ge_0.90_count": corr90,
        "r_ge_0.90_fraction": ratio(corr90, len(corr)),
        "r_positive_count": sum(r > 0 for r in corr),
    }
    for label in ("peaks", "troughs"):
        events = [r[label] for r in rows]
        out[label] = {
            k: sum(e[k] for e in events) for k in ("belt", "other", "matched")
        }
        out[label].update(
            {
                "participant_recall": distribution(
                    ratio(e["matched"], e["belt"]) for e in events
                ),
                "participant_precision": distribution(
                    ratio(e["matched"], e["other"]) for e in events
                ),
                "participant_median_signed_lag_s": distribution(
                    e["median_signed_s"] for e in events
                ),
                "participant_median_absolute_lag_s": distribution(
                    e["median_absolute_s"] for e in events
                ),
            }
        )
    out["cycles"] = {
        "belt": sum(r["belt_cycles"] for r in rows),
        "fully_matched": sum(r["matched_cycles"] for r in rows),
        "participant_match_fraction": distribution(
            ratio(r["matched_cycles"], r["belt_cycles"]) for r in rows
        ),
    }
    for where in ("at_belt_turns", "at_matched_turns"):
        out[where] = {}
        for direction in ("rise", "fall"):
            breaths = [r[where][direction] for r in rows]
            out[where][direction] = {
                "participant_depth_rank": distribution(b["spearman"] for b in breaths),
                "participant_median_signed_gain": distribution(
                    b["median_signed_gain"] for b in breaths
                ),
                "positive_vernier_excursions": sum(
                    b["positive_belt_excursions"] for b in breaths
                ),
                "same_direction": sum(b["correct_direction"] for b in breaths),
                "participant_direction_fraction": distribution(
                    ratio(b["correct_direction"], b["positive_belt_excursions"])
                    for b in breaths
                ),
            }
    return out


def read_archive(path):
    from openpyxl import load_workbook

    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "md5").hexdigest()
    if digest != ARCHIVE_MD5:
        raise ValueError(f"Expected published archive MD5 {ARCHIVE_MD5}, got {digest}")
    records = {}
    with zipfile.ZipFile(path) as archive:
        paths = sorted(
            PurePosixPath(n)
            for n in archive.namelist()
            if n.startswith("Dataset updated/Raw Data/") and n.endswith(".xlsx")
        )
        if len(paths) != 104 or len({p.stem for p in paths}) != len(paths):
            raise ValueError("Expected 104 distinct raw participant workbooks")
        for p in paths:
            wb = load_workbook(
                io.BytesIO(archive.read(str(p))), read_only=True, data_only=True
            )
            try:
                if len(wb.worksheets) != 1:
                    raise ValueError(
                        f"Expected a single raw data worksheet in {p.name}"
                    )
                records[p.stem] = read_blocks(wb.active.values)
            finally:
                wb.close()
    return digest, records


def run(path):
    digest, blocks = read_archive(path)
    records = {name: participant(stages) for name, stages in blocks.items()}
    summary = {
        phase: {
            name: summarize([r[phase][name] for r in records.values()])
            for name in CHANNELS[1:]
        }
        for phase in PHASES.values()
    }
    return {"archive_md5": digest, "participants": len(records), "summary": summary}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "archive", type=Path, help="published ZIP from doi:10.5281/zenodo.22101287"
    )
    print(json.dumps(run(cli.parse_args().archive), indent=2, allow_nan=False))
