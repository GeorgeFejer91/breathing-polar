# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Draw all six inter-block rests on the original 10 Hz clock and one level scale."""

import argparse
from pathlib import Path

import numpy as np
from benchmark_rest_breaks import break_samples
from matplotlib.figure import Figure
from polar_repeat_setup import HZ, MATCHED_TIMING
from reconstruct_pilot_feedback import ROOT, read_recording
from replay_figures import figure_style, save_svg
from threadpoolctl import threadpool_limits


def draw(recordings, output):
    fig = Figure(figsize=(4.8, 10.1))
    axes = fig.subplots(6, 1, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.115, right=0.95, top=0.882, bottom=0.074, hspace=0.72)
    fig.text(0.045, 0.977, "Breathing level in setup units", fontsize=16, va="top")
    all_levels, durations = [], []
    for pilot, file in enumerate(recordings, 1):
        rests = break_samples(read_recording(file.parent))
        for ax, (meta, time, belt, waves) in zip(
            axes[(pilot - 1) * 3 : pilot * 3], rests, strict=True
        ):
            polar = waves[MATCHED_TIMING]
            if not np.allclose(np.diff(time), 1 / HZ, rtol=0, atol=1e-7):
                raise ValueError("Expected uninterrupted 10 Hz inference ticks")
            duration = meta["duration_s"]
            if not (0 <= time[0] <= time[-1] < duration):
                raise ValueError("Rest samples fall outside their recorded markers")
            durations.append(duration)
            after = meta["after_trial"]
            key = f"pilot{pilot}-after{after}"
            for name, wave, label, color, line in (
                ("vernier", belt, "Vernier belt", "#247da6", "-"),
                (
                    "polar",
                    polar,
                    "Polar · matched timing",
                    "#753257",
                    (0, (3, 1.8)),
                ),
            ):
                ax.plot(
                    time,
                    wave,
                    color=color,
                    linestyle=line,
                    linewidth=1.35,
                    label=label,
                    gid=f"{key}-{name}",
                )
                all_levels.append(wave[np.isfinite(wave)])
            paired = np.isfinite(belt) & np.isfinite(polar)
            r = np.corrcoef(belt[paired], polar[paired])[0, 1]
            ax.set_title(
                f"Pilot {pilot} · after trial {after}", loc="left", fontsize=15.5, pad=2
            )
            ax.set_title(f"r = {r:.3f}", loc="right", fontsize=15.5, pad=2)
            ax.set_xticks([0, 30, 60, 90])
            ax.tick_params(labelsize=15.5, pad=2, length=2)
            ax.grid(color="#d5dddf", linewidth=0.5)
            if after == 27:
                ax.tick_params(axis="x", labelbottom=True, pad=5)
    values = np.concatenate(all_levels)
    # Keep every peak, trough and post-90-second tick within the common limits.
    axes[0].set(
        xlim=(0, max(durations)), ylim=(np.floor(values.min()), np.ceil(values.max()))
    )
    axes[0].set_yticks([-4, 0, 4, 8])
    axes[-1].set_xlabel("Seconds from start of break", fontsize=15.5)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.024, 0.948),
        frameon=False,
        ncols=2,
        handlelength=1.3,
        handletextpad=0.45,
        columnspacing=1,
        fontsize=15.5,
    )
    save_svg(
        fig,
        output,
        "Vernier belt and Polar H10 across six uncued breaks",
        "Each pilot's breaks after trials 9, 18 and 27 are shown in full. Blue solid lines show "
        "the measured Vernier belt on the Polar comparison clock. Purple dashed lines show the "
        "frozen Polar-only matched-timing estimate. Both series retain their original setup units. "
        "Each panel shows signed Pearson correlation at the same sample times.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument(
        "--output", type=Path, default=ROOT / "docs/replay/pilot-rest-breaks.svg"
    )
    args = cli.parse_args()
    files = sorted(args.data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected both original pilot exports in recording order")
    with threadpool_limits(1), figure_style("respyra-rest-breaks"):
        draw(files, args.output)
