# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Draw both final three-minute Polar and Vernier baselines on one fixed scale."""

import argparse
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import FAST, ROOT, analyze
from matplotlib.figure import Figure
from reconstruct_pilot_feedback import read_recording
from replay_figures import figure_style, save_svg
from threadpoolctl import threadpool_limits


def draw(pilots, output, *, mobile):
    segments = 3 if mobile else 1
    seconds = 180 // segments
    data = np.concatenate([wave for _, belt, polar in pilots for wave in (belt, polar)])
    bottom = min(0, np.nanmin(data)) - 0.06
    top = max(1, np.nanmax(data)) + 0.06
    last_tick = max(180, *(time[-1] for time, _, _ in pilots))
    fig = Figure(figsize=(3.25, 8.6) if mobile else (8.5, 4.65))
    axes = fig.subplots(2 * segments, 1, sharey=True)
    if mobile:
        fig.subplots_adjust(left=0.11, right=0.95, bottom=0.055, top=0.885, hspace=0.59)
    else:
        fig.subplots_adjust(left=0.065, right=0.97, bottom=0.12, top=0.81, hspace=0.49)
    fig.text(0.015, 0.982, "Breathing level (setup units)", va="top")
    for i, (time, belt, polar) in enumerate(pilots):
        mean_error = np.nanmean(polar - belt)
        for segment in range(segments):
            ax = axes[i * segments + segment]
            start = seconds * segment
            stop = start + seconds
            right = last_tick if segment == segments - 1 else stop
            # Include the adjacent samples so the line meets each panel boundary.
            selection = slice(
                max(0, time.searchsorted(start) - 1), time.searchsorted(right) + 1
            )
            clock = time[selection]
            ax.plot(clock, belt[selection], label="Vernier belt", color="#247da6")
            ax.plot(
                clock,
                polar[selection],
                label="Polar H10",
                color="#397436",
                dashes=(3, 2),
            )
            ax.set(xlim=(start, right), ylim=(bottom, top))
            ax.set_xticks(np.arange(start, stop + 1, 15 if mobile else 30))
            ticks = np.arange(np.ceil(2 * bottom), np.floor(2 * top) + 1) / 2
            ax.set_yticks(ticks, [f"{value:g}" if value else "0" for value in ticks])
            ax.grid(axis="y", color="#ced7d5", linewidth=0.6)
            if segment == 0:
                ax.set_title(
                    f"Pilot {i + 1} · Mean Polar − Vernier {mean_error:+.2f}",
                    loc="left",
                    fontsize=10 if mobile else 12,
                    pad=6,
                )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0, 0.962 if mobile else 0.94),
        ncols=2,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.3,
    )
    fig.supxlabel("Seconds from baseline start", fontsize=10, y=0.015)
    save_svg(
        fig,
        output,
        "Final three-minute baselines in both pilots",
        "Vernier belt level and the fast-smoothed Polar H10 estimate "
        "at 10 Hz. The scale is shared across pilots. Levels retain "
        "their original calibration and extend beyond 0 and 1.",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--output", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    folders = sorted(args.data.glob("*/metadata.json"))
    if len(folders) != 2:
        raise ValueError("Expected the two original Polar pilot exports")
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        pilots = []
        for file in folders:
            _, plots = analyze(read_recording(file.parent))
            time, belt, estimates = plots["post_baseline"]
            pilots.append((time, belt, estimates[FAST]))
    with figure_style("respyra-baselines"):
        draw(pilots, args.output / "pilot-baselines.svg", mobile=False)
        draw(pilots, args.output / "pilot-baselines-mobile.svg", mobile=True)


if __name__ == "__main__":
    main()
