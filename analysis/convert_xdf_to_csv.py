# /// script
# requires-python = ">=3.10"
# dependencies = ["pyxdf==1.17.5"]
# ///
"""Export XDF streams with their original LSL timestamps.

Run with `uv run analysis/convert_xdf_to_csv.py FILE.xdf [FILE.xdf ...]`.
Each recording produces one CSV per stream, a clock-offset CSV, and a JSON
sidecar containing the XDF headers and footers. Use --output-dir to choose
where they are written. The default is the repository's data/xdf-csv directory.
"""

import argparse
import csv
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pyxdf


def channel_labels(info):
    count = int(info["channel_count"][0])
    description = (info.get("desc") or [None])[0] or {}
    channels = (description.get("channels") or [None])[0] or {}
    labels = [
        (channel.get("label") or [""])[0]
        for channel in (channels.get("channel") or [])
    ]
    defaults = [f"channel_{index}" for index in range(1, count + 1)]
    if len(labels) != count or not all(labels):
        return defaults
    if len(set(labels + ["lsl_timestamp_s"])) != count + 1:
        return defaults
    return labels


def export_recording(source, destination):
    streams, file_header = pyxdf.load_xdf(
        str(source), synchronize_clocks=False, dejitter_timestamps=False
    )
    if not streams:
        raise ValueError("Recording contains no stream headers")

    metadata = {
        "source_file": source.name,
        "timestamps": "Original LSL seconds, without clock correction or dejittering",
        "file_header": file_header,
        "streams": [],
    }
    with TemporaryDirectory(dir=destination.parent) as staging:
        export = Path(staging) / "recording"
        export.mkdir()
        with (export / "clock-offsets.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            offsets = csv.writer(handle)
            offsets.writerow(["stream_id", "clock_time_s", "offset_s"])
            for stream in streams:
                info = stream["info"]
                stream_id = info["stream_id"]
                name = re.sub(r"[^A-Za-z0-9_-]+", "_", info["name"][0])
                filename = f"{stream_id:02d}_{name[:100]}.csv"
                footer = stream.get("footer")
                stamps = stream["time_stamps"]
                recorded_count = (footer or {}).get("info", {}).get("sample_count")
                if recorded_count and int(recorded_count[0]) != len(stamps):
                    raise ValueError(f"Stream {stream_id} sample count differs from its XDF footer")

                with (export / filename).open("w", encoding="utf-8", newline="") as samples:
                    writer = csv.writer(samples)
                    writer.writerow(["lsl_timestamp_s", *channel_labels(info)])
                    for stamp, values in zip(stamps, stream["time_series"], strict=True):
                        # Convert NumPy numbers to Python values for round-trip precision.
                        if not isinstance(values, list):
                            values = values.tolist()
                        writer.writerow([stamp, *values])

                offsets.writerows(
                    (stream_id, time, offset)
                    for time, offset in zip(
                        stream["clock_times"], stream["clock_values"], strict=True
                    )
                )
                metadata["streams"].append(
                    {
                        "csv": filename,
                        "sample_count": len(stamps),
                        "header": {
                            key: value
                            for key, value in info.items()
                            if key not in {"effective_srate", "segments", "clock_segments"}
                        },
                        "footer": footer,
                    }
                )
        (export / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        export.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+", type=Path, help="Input XDF files")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "xdf-csv",
        help="Directory for the per-recording exports",
    )
    args = parser.parse_args()
    names = set()
    for source in args.recordings:
        if not source.is_file() or source.suffix.lower() != ".xdf":
            parser.error(f"Expected an existing .xdf file: {source}")
        destination = args.output_dir / source.stem
        if source.stem.casefold() in names or destination.exists():
            parser.error(f"Output directory already exists or would be duplicated: {destination}")
        names.add(source.stem.casefold())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for source in args.recordings:
        destination = args.output_dir / source.stem
        try:
            export_recording(source, destination)
        except (OSError, ValueError) as error:
            parser.exit(1, f"{source}: {error}\n")
        print(destination)


if __name__ == "__main__":
    main()
