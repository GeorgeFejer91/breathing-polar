# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.6", "matplotlib==3.10.8", "plotly==6.5.0"]
# ///
"""Pair the measured Vernier waveform with Polar Stream Mini outputs from real pilot ACC."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import reconstruct_pilot_feedback as replay


MODES = (
    ("adr_pca_waveform", "Chest Motion", "g", ("adr_pca_valid",), "#005A9C", "dash"),
    ("adr_pca_relative_amplitude", "ADR PCA relative amplitude", "0–1", ("adr_pca_valid",), "#875594", "dot"),
    ("adr_axis_mean_difference", "Chest Motion DT", "g", ("adr_pca_valid", "adr_axis_difference_valid"), "#A33E00", "dashdot"),
    ("adr_moving_average_difference", "ADR moving-average difference", "ratio", ("adr_moving_average_valid",), "#006B62", "longdash"),
    ("adr_axis_difference_magnitude", "ADR rectified axis difference", "g", ("adr_axis_difference_valid",), "#826200", "longdashdot"),
)
MODE_IDS = tuple(mode[0] for mode in MODES)
METRICS = (*MODE_IDS, "adr_pca_valid", "adr_pca_quality", "adr_axis_difference_valid", "adr_moving_average_valid")
MAX_AGE_S = 1.0
MAX_BELT_GAP_S = 0.3


def pair_packets(packet_times, belt_times):
    indices = replay.previous_indices(packet_times, belt_times)
    ages = belt_times - packet_times[np.maximum(indices, 0)]
    valid = (indices >= 0) & (ages <= MAX_AGE_S)
    return np.where(valid, indices, -1), np.where(valid, ages, np.nan)


def build_engine(polar_repo, scratch):
    polar_rev = subprocess.check_output(["git", "-C", polar_repo, "rev-parse", "HEAD"], text=True).strip()
    dirty_engine = subprocess.check_output(
        ["git", "-C", polar_repo, "status", "--porcelain", "--", "Cargo.toml", "Cargo.lock", "crates"], text=True,
    )
    if dirty_engine:
        raise ValueError("The Polar Stream Mini engine must match a committed revision for replay provenance")
    source = Path(__file__).with_name("replay_polar_metrics.rs")
    crates = polar_repo / "crates"
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")
    manifest = scratch / "Cargo.toml"
    manifest.write_text(
        '[package]\nname = "respyra-polar-replay"\nversion = "0.1.0"\nedition = "2024"\n'
        '[[bin]]\nname = "respyra-polar-replay"\n'
        f'path = {json.dumps(source.as_posix())}\n[dependencies]\n'
        f'polar-h10-core = {{ path = {json.dumps((crates / "polar-h10-core").as_posix())} }}\n'
        f'polar-h10-metrics = {{ path = {json.dumps((crates / "polar-h10-metrics").as_posix())} }}\n',
        encoding="utf-8",
    )
    shutil.copyfile(polar_repo / "Cargo.lock", scratch / "Cargo.lock")
    target = replay.ROOT / ".for-ai-local" / "breathing-replay-cargo"
    subprocess.run([cargo, "build", "--release", "--manifest-path", manifest, "--target-dir", target], check=True)
    exe = "respyra-polar-replay.exe" if os.name == "nt" else "respyra-polar-replay"
    return target / "release" / exe, polar_rev


def run_engine(engine, scratch, axes, rate, count):
    if not np.isfinite(axes).all() or np.max(np.abs(axes)) > 32767 or not np.array_equal(axes, np.rint(axes)):
        raise ValueError("Pilot ACC must contain signed integer mg values")
    engine_input, engine_output = scratch / "acc.csv", scratch / "metrics.csv"
    np.savetxt(engine_input, axes, fmt="%d", delimiter=",")
    with engine_input.open("rb") as samples, engine_output.open("wb") as metrics:
        subprocess.run([engine, str(replay.PACKET_SAMPLES), str(round(1e9 / rate)), *METRICS],
                       stdin=samples, stdout=metrics, check=True)
    packets = np.genfromtxt(engine_output, delimiter=",", names=True, ndmin=1)
    if len(packets) != count or packets.dtype.names != METRICS:
        raise ValueError("Metric engine output does not match the recorded packet count or expected schema")
    return packets


def analyze_recording(source, recording_id, engine, scratch, writer):
    streams = replay.read_recording(source)
    acc_times, axes, rate = streams["Accelerometer"]
    packet_stamps = acc_times.reshape(-1, replay.PACKET_SAMPLES)
    packet_times = packet_stamps[:, -1]
    if (not np.allclose(np.diff(packet_stamps, axis=1), 1 / rate, rtol=0, atol=1e-6)
            or np.any(np.diff(packet_times) <= 0)
            or np.any(np.diff(packet_times) > 2 * replay.PACKET_SAMPLES / rate)):
        raise ValueError("Unexpected pilot packet timing. Review the grouping and source clock assumptions.")
    packets = run_engine(engine, scratch, axes, rate, len(packet_times))
    belt_times, force, _ = streams["Respiration"]
    force = force[:, 0]
    marker_times, markers, _ = streams["markers"]
    origin, start, end, center, amplitude, tracking = replay.parse_markers(marker_times, markers)
    cal = replay.belt_calibration(belt_times, force, start, end, center, amplitude)
    indices, ages = pair_packets(packet_times, belt_times)
    paired_packets = packets[np.maximum(indices, 0)]
    paired_axes = axes[replay.PACKET_SAMPLES - 1::replay.PACKET_SAMPLES][np.maximum(indices, 0)]
    reference = 0.5 + (force - cal["center_n"]) / (cal["display_max_n"] - cal["display_min_n"])
    cal_window = (belt_times >= cal["start_s"]) & (belt_times < cal["end_s"])
    display = []
    scales = {}
    for metric, _, _, flags, _, _ in MODES:
        values = paired_packets[metric]
        valid = (indices >= 0) & np.isfinite(values)
        for flag in flags:
            valid &= paired_packets[flag] == 1
        if metric == "adr_pca_relative_amplitude":
            scales[metric] = {"scaling": "native 0–1", "polarity": 1}
            display.append(np.where(valid, values, np.nan))
            continue
        use = cal_window & valid
        if use.sum() < 20:
            raise ValueError(f"Insufficient valid calibration samples for {metric} in {recording_id}")
        candidate, belt = values[use], force[use]
        covariance = (candidate - candidate.mean()) @ (belt - belt.mean())
        oriented = metric != "adr_axis_difference_magnitude"
        sign = -1 if oriented and covariance < 0 else 1
        lo, hi = np.quantile(sign * candidate, (0.05, 0.95))
        if hi <= lo:
            raise ValueError(f"Degenerate waveform calibration for {metric} in {recording_id}")
        scales[metric] = {"polarity": sign, "p05": float(lo), "p95": float(hi), "paired_samples": int(use.sum())}
        display.append(np.where(valid, 0.5 + (sign * values - (lo + hi) / 2) / (1.4 * (hi - lo)), np.nan))

    trials = []
    for number, condition, gain, start, end in tracking:
        belt_rows = np.flatnonzero((belt_times >= start) & (belt_times < end))
        t = belt_times[belt_rows] - start
        waves = [reference[belt_rows], *(wave[belt_rows] for wave in display)]
        for ordinal, row in enumerate(belt_rows):
            index = indices[row]
            packet_fields = [index, round(float(packet_times[index] - origin), 9), round(float(ages[row]), 9),
                             *paired_axes[row], *paired_packets[row]] if index >= 0 else [None] * (6 + len(METRICS))
            writer.writerow([recording_id, number, condition, gain, row, round(float(belt_times[row] - origin), 9),
                             round(float(t[ordinal]), 9), force[row], *packet_fields,
                             *(wave[ordinal] for wave in waves)])
        # Add discontinuities to the plot without inventing CSV observations.
        gaps = np.flatnonzero(np.diff(t) > MAX_BELT_GAP_S) + 1
        trials.append((f"{recording_id} · Trial {number:02d} · {condition.replace('_', ' ')} · gain {gain:g}",
                       np.insert(t, gaps, np.nan), [np.insert(wave, gaps, np.nan) for wave in waves]))
    return trials, {"recording_id": recording_id, "packets": len(packet_times), "trials": len(trials),
                    "rows": int(sum(np.count_nonzero(np.isfinite(t)) for _, t, _ in trials)),
                    "belt_calibration": {**cal, "start_s": cal["start_s"] - origin, "end_s": cal["end_s"] - origin},
                    "polar_display_calibration": scales}


def draw_overlay(trials, output):
    import plotly.graph_objects as go

    def coords(values):
        return [float(value) if np.isfinite(value) else None for value in values]

    _, time, waves = trials[0]
    figure = go.Figure()
    for i, (name, color, dash) in enumerate([("Vernier belt force", "#171B24", "solid"),
                                             *((m[1], m[4], m[5]) for m in MODES)]):
        figure.add_scatter(x=coords(time), y=coords(waves[i]), name=name, mode="lines", connectgaps=False,
                           line={"color": color, "dash": dash, "width": 2.8 if i == 0 else 2},
                           visible=True if i in (0, 1, 3) else "legendonly",
                           hovertemplate="%{y:.3f}<extra>%{fullData.name}</extra>")
    figure.update_layout(template="plotly_white", height=530, margin=dict(l=60, r=20, t=15, b=135),
                         xaxis_title="Time since tracking began (s)", yaxis_title="Relative waveform amplitude",
                         hovermode="x unified", legend=dict(orientation="h", y=-0.22))
    payload = json.dumps([(label, coords(t), [coords(wave) for wave in waves]) for label, t, waves in trials],
                         separators=(",", ":")).replace("<", "\\u003c")
    script = f"const trials = {payload};" + r"""
const picker = document.getElementById('trial');
const details = document.getElementById('details');
const groups = new Map();
trials.forEach(([label], index) => {
    const [recording, trial] = label.split(' · ');
    if (!groups.has(recording)) {
        const group = document.createElement('optgroup');
        group.label = recording;
        picker.append(group);
        groups.set(recording, group);
    }
    groups.get(recording).append(new Option(trial, index));
});
details.textContent = trials[0][0];
picker.disabled = false;
picker.addEventListener('change', () => {
    const [label, time, waves] = trials[picker.value];
    Plotly.update('{plot_id}', {x: waves.map(() => time), y: waves},
                  {'xaxis.autorange': true, 'yaxis.autorange': true});
    details.textContent = label;
});
"""
    chart = figure.to_html(full_html=False, include_plotlyjs=True, post_script=script,
                           config={"displaylogo": False, "responsive": True})
    page = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vernier vs. Polar breathing waveforms</title>
<style>
body { max-width: 76rem; margin: 0 auto; padding: 1rem; color: #171b24; font: 1rem/1.5 system-ui; }
h1 { margin: 0 0 .75rem; font-size: 1.5rem; }
select { font: inherit; margin-inline-start: .5rem; padding: .25rem; }
p { margin: .5rem 0; }
</style>
<main>
<h1>Vernier vs. Polar breathing waveforms</h1>
<label for="trial">Tracking trial</label><select id="trial" disabled></select>
<p id="details" role="status"></p>
""" + chart + """
<p>Click a legend entry to show or hide a waveform. ADR PCA relative amplitude uses its native 0–1 scale.
The other traces are scaled using the initial calibration. Gaps indicate unavailable or invalid values.</p>
<p><a href="paired-breathing.csv">Download the paired data (CSV)</a> ·
<a href="breathing-overlay.png">View a static comparison of the first trial</a></p>
</main>
</html>
"""
    (output / "breathing-overlay.html").write_text(page, encoding="utf-8")


def draw_preview(trial, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    label, time, (belt, *waves) = trial
    fig, panels = plt.subplots(5, 1, sharex=True, sharey=True, figsize=(9, 8), layout="constrained")
    fig.suptitle(f"Vernier vs. Polar breathing waveforms\n{label}", x=0.11, ha="left", fontsize=14)
    for ax, (_, name, _, _, color, _), wave in zip(panels, MODES, waves, strict=True):
        ax.plot(time, belt, color="#171B24", lw=1.5, label="Vernier belt force")
        ax.plot(time, wave, color=color, lw=1.25, ls="--", label=name)
        ax.set_xlim(0, 40)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="x", color="#E6E7E8")
        ax.legend(loc="upper right", ncol=2, fontsize=8)
    fig.supylabel("Relative waveform amplitude")
    panels[-1].set_xlabel("Time since tracking began (s)")
    fig.savefig(output / "breathing-overlay.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--polar-repo", type=Path, default=replay.ROOT.parent / "polar-stream-mini")
    args = parser.parse_args()
    source = replay.ROOT / "data" / "xdf-csv"
    output = replay.ROOT / "data" / "breathing-benchmark"
    inputs = sorted(path.parent for path in source.glob("*/metadata.json"))
    if len(inputs) != 2:
        raise ValueError("Expected the two pilot XDF exports")
    output.mkdir(parents=True, exist_ok=True)
    trials, recordings = [], []
    with TemporaryDirectory(dir=output) as temp:
        scratch = Path(temp)
        engine, revision = build_engine(args.polar_repo.resolve(), scratch)
        table = scratch / "paired-breathing.csv"
        with table.open("w", encoding="utf-8", newline="") as handle:
            raw_writer = csv.writer(handle)

            def write(values):
                raw_writer.writerow([None if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v for v in values])

            write(("recording_id", "trial_number", "condition", "feedback_gain", "vernier_sample_index",
                   "recording_time_s", "trial_time_s", "vernier_force_n", "polar_packet_index", "polar_packet_end_s",
                   "polar_packet_age_s", "polar_acc_x_mg", "polar_acc_y_mg", "polar_acc_z_mg", *METRICS,
                   "vernier_scaled", *(f"{name}_scaled" for name in MODE_IDS)))
            for index, path in enumerate(inputs, 1):
                plot_trials, info = analyze_recording(path, f"pilot-{index:02d}", engine, scratch, raw_writer)
                trials.extend(plot_trials)
                recordings.append(info)
        draw_overlay(trials, scratch)
        draw_preview(trials[0], scratch)
        with table.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        manifest = {"data_origin": "paired pilot replay", "polar_stream_mini_commit": revision,
                    "paired_csv_sha256": digest,
                    "pairing": "One row per measured belt sample during tracking. Last corrected Polar packet endpoint at or before belt time, up to 1 second old.",
                    "processing_clock": "Nominal 100 Hz sample order within the Polar engine; corrected LSL packet endpoints for pairing. No waveform-derived shift.",
                    "recordings": recordings}
        (scratch / "benchmark.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in (table.name, "breathing-overlay.html", "breathing-overlay.png", "benchmark.json"):
            (scratch / name).replace(output / name)
    print(f"Wrote {sum(info['rows'] for info in recordings):,} belt samples across {len(trials)} tracking trials to {output}")


if __name__ == "__main__":
    main()
