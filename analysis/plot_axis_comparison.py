# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Draw two complete resting baselines with Vernier and four causal Polar readouts."""

import argparse
import csv
from pathlib import Path

import numpy as np
from benchmark_blind_axes import blind_readouts
from benchmark_pilot_baselines import FAST, final_readouts, prepare_baselines
from benchmark_polar_only import packet_grid
from benchmark_repeat_setup import PRIMARY as REPEAT_PRIMARY
from benchmark_repeat_setup import repeat_setup_readouts
from benchmark_translation import PRIMARY as RADIAL_PRIMARY
from benchmark_translation import readouts
from matplotlib.figure import Figure
from reconstruct_pilot_feedback import ROOT, read_recording
from replay_figures import figure_style, save_svg
from threadpoolctl import threadpool_limits

SERIES = (
    ("vernier", "Vernier belt", "#206c91", "-", 1.15),
    ("fast", "Polar fast", "#347139", (0, (5, 2)), 1.35),
    ("sobi", "SOBI tilt", "#754078", (0, (5, 2, 1, 2)), 1.15),
    ("radial", "Radial correction", "#a13e06", (0, (1, 2.4)), 1.15),
    ("repeat", "Repeat-setup tilt", "#343b41", (0, (7, 2, 1, 2, 1, 2)), 1.15),
)


def baseline_traces(streams):
    timeline, belt = prepare_baselines(streams)
    packet, xyz, clock = timeline.packet, timeline.xyz, timeline.clock
    begin, stop = timeline.periods["post_baseline"]
    fast = final_readouts(
        packet,
        xyz,
        {30: timeline.range_setup},
        timeline.windows,
        clock,
        streams["Accelerometer"][1],
        stop,
    )[FAST]
    blind, _ = blind_readouts(
        packet, xyz, timeline.range_setup, clock, timeline.periods["pre_baseline"][0]
    )
    repeat, _ = repeat_setup_readouts(timeline, streams["Accelerometer"][1])
    raw, fresh, _ = packet_grid(packet, xyz, clock)
    norm = np.where(fresh, np.linalg.norm(raw, axis=1), np.nan)
    corrected, _ = readouts(fast, norm, clock, timeline.windows[0][-2])
    use = (clock >= begin) & (clock < stop)
    return clock[use] - begin, np.column_stack(
        (
            belt,
            fast,
            blind["sobi_tilt_1"],
            corrected[RADIAL_PRIMARY],
            repeat[REPEAT_PRIMARY],
        )
    )[use]


def bounds(pilots):
    low = min(0, *(np.nanmin(waves) for _, waves in pilots))
    high = max(1, *(np.nanmax(waves) for _, waves in pilots))
    return np.floor((low - 0.05) * 2) / 2, np.ceil((high + 0.05) * 2) / 2


def draw(pilots, output, *, mobile):
    segments = 3 if mobile else 1
    seconds = 180 // segments
    lower, upper = bounds(pilots)
    right_edge = max(180, *(clock[-1] for clock, _ in pilots))
    fig = Figure(figsize=(3.05, 9.9) if mobile else (8.5, 5.25))
    axes = fig.subplots(2 * segments, 1, sharey=True)
    fig.subplots_adjust(
        left=0.105 if mobile else 0.055,
        right=0.95 if mobile else 0.98,
        top=0.865 if mobile else 0.825,
        bottom=0.055 if mobile else 0.11,
        hspace=0.6 if mobile else 0.44,
    )
    fig.text(0.012, 0.99, "Breathing level (setup units)", va="top", fontsize=11)
    for pilot, (clock, waves) in enumerate(pilots, 1):
        for segment in range(segments):
            ax = axes[(pilot - 1) * segments + segment]
            start = seconds * segment
            stop = start + seconds
            right = right_edge if segment == segments - 1 else stop
            # Keep neighbors at internal segment boundaries so lines meet the panel edge.
            part = slice(
                max(0, clock.searchsorted(start) - 1),
                clock.searchsorted(right, side="right") + 1,
            )
            for col, (name, label, color, line, width) in enumerate(SERIES):
                ax.plot(
                    clock[part],
                    waves[part, col],
                    label=label,
                    color=color,
                    linestyle=line,
                    linewidth=width,
                    zorder=4 if name == "vernier" else 2,
                    gid=f"pilot{pilot}-{segment}-{name}",
                )
            ax.set(
                xlim=(start, right),
                ylim=(lower, upper),
                xticks=np.arange(start, stop + 1, 15 if mobile else 30),
                yticks=np.arange(np.ceil(lower), np.floor(upper) + 1),
            )
            ax.set_title(f"Pilot {pilot}", loc="left", fontsize=11, pad=4)
            ax.grid(axis="y", color="#ccd5d4", linewidth=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0, 0.964 if mobile else 0.95),
        ncols=2 if mobile else 5,
        fontsize=9.5 if mobile else 10,
        handlelength=2.2,
        columnspacing=1.35,
    )
    fig.supxlabel("Seconds from baseline start", fontsize=10, y=0.014)
    save_svg(
        fig,
        output,
        "Measured resting levels and four Polar estimates",
        "Both pilots' complete final three-minute baselines. Solid blue shows the Vernier belt, "
        "dashed green the fast Polar readout, dash-dot purple the gain-one SOBI tilt projection, "
        "dotted orange the eight-tick radial correction mixed at 0.25, and charcoal with "
        "a dash and two dots the repeat-setup tilt with regularization 0.25. "
        "All panels preserve their original independent setup calibration and share the same vertical scale.",
    )


def draw_breath_depth(pilots, output):
    """Plot every complete Vernier-defined rise at its recorded times for both sensors."""
    fig = Figure(figsize=(3.85, 3.8))
    ax = fig.subplots()
    fig.subplots_adjust(left=0.19, right=0.96, top=0.86, bottom=0.17)
    bounds = [0, 1]
    for (pilot, cycles), marker, color in zip(
        pilots, ("o", "^"), ("#005c79", "#a6412b"), strict=True
    ):
        x = [cycle["belt_rise"] for cycle in cycles]
        y = [cycle["polar_rise"] for cycle in cycles]
        ax.scatter(
            x,
            y,
            marker=marker,
            s=24,
            facecolors="none",
            edgecolors=color,
            linewidths=1.1,
            label=f"Pilot {pilot} ({len(x)} breaths)",
            gid=f"pilot{pilot}-breaths",
        )
        bounds.extend([*x, *y])
    lower = np.floor(min(bounds) * 4) / 4
    upper = np.ceil(max(bounds) * 4) / 4
    ax.plot([lower, upper], [lower, upper], "--", color="#6b7477", zorder=0)
    ax.set(
        xlim=(lower - 0.045, upper + 0.045),
        ylim=(lower - 0.045, upper + 0.045),
        aspect="equal",
        xticks=np.arange(lower, upper + 0.01, 0.5),
        yticks=np.arange(lower, upper + 0.01, 0.5),
        xlabel="Vernier rise (setup spans)",
        ylabel="Polar rise (setup spans)",
    )
    ax.tick_params(labelsize=12)
    ax.xaxis.label.set_size(14)
    ax.yaxis.label.set_size(14)
    ax.grid(color="#dce1e0", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.legend(
        loc="upper center",
        ncols=2,
        frameon=False,
        handletextpad=0.2,
        columnspacing=0.7,
        handlelength=0.9,
        fontsize=12,
    )
    save_svg(
        fig,
        output,
        "Chest movement during uncued breathing",
        "Each point compares one complete Vernier trough-to-peak rise with matched-timing Polar "
        "at the same times. The dashed diagonal is equal rise in the two sensors.",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--output", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--breath-depth",
        action="store_true",
        help="Draw the uncued breath-depth comparison",
    )
    args = cli.parse_args()
    files = sorted(args.data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected the two original H10 pilot exports")
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1), figure_style("respyra-axis-comparison"):
        if args.breath_depth:
            from benchmark_uncued_breaths import analyze

            pilots = [
                (
                    pilot,
                    analyze(read_recording(file.parent))["methods"]["matched"][
                        "primary"
                    ]["cycles"],
                )
                for pilot, file in enumerate(files, 1)
            ]
            draw_breath_depth(pilots, args.output / "pilot-uncued-depth.svg")
            fields = (
                "pilot",
                "start_s",
                "peak_s",
                "end_s",
                "belt_rise",
                "polar_rise",
                "belt_fall",
                "polar_fall",
            )
            with (args.output / "pilot-uncued-depth.csv").open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                for pilot, cycles in pilots:
                    for cycle in cycles:
                        writer.writerow(
                            {
                                "pilot": pilot,
                                **{k: round(cycle[k], 6) for k in fields[1:]},
                            }
                        )
            return
        pilots = [baseline_traces(read_recording(file.parent)) for file in files]
        draw(pilots, args.output / "pilot-axis-comparison.svg", mobile=False)
        draw(pilots, args.output / "pilot-axis-comparison-mobile.svg", mobile=True)


if __name__ == "__main__":
    main()
