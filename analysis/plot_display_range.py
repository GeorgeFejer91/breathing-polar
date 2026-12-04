# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Draw both live meter rules on the complete break with the longest clipped Polar run."""

import argparse
from pathlib import Path

import numpy as np
from benchmark_display_range import (
    METER_PX,
    SCALES,
    display_windows,
    longest_pin,
    meter_positions,
)
from matplotlib.figure import Figure
from polar_repeat_setup import HZ
from reconstruct_pilot_feedback import ROOT, read_recording
from replay_figures import figure_style, save_svg
from threadpoolctl import threadpool_limits


def longest_break(files):
    examples = []
    for pilot, file in enumerate(files, 1):
        windows = [
            w
            for w in display_windows(read_recording(file.parent), ())
            if w[0] == "breaks"
        ]
        if len(windows) != 3:
            raise ValueError("Expected three marked inter-block breaks per pilot")
        pin = longest_pin(windows, 1)
        if pin:
            window = next(w for w in windows if w[1] == pin["window"])
            examples.append((pin, pilot, window))
    if not examples:
        raise ValueError("Neither pilot has a Polar level at a screen edge")
    return max(examples, key=lambda e: e[0]["ticks"])


def draw(example, output):
    pin, pilot, (_, label, clock, start, belt, polar) = example
    time = clock - start
    if not np.allclose(np.diff(time), 1 / HZ, rtol=0, atol=1e-7):
        raise ValueError("Expected a complete 10 Hz clock in the selected break")
    # meter_positions reports logical pixels down from the top. Percent runs upward.
    positions = {
        key: 100 * (1 - meter_positions(polar, scale) / METER_PX)
        for key, scale in SCALES.items()
    }
    trial = int(label.removeprefix("after_"))
    fig = Figure(figsize=(4.35, 5.85))
    fig.text(
        0.035,
        0.985,
        f"Pilot {pilot} · Break after trial {trial}",
        fontsize=16,
        va="top",
    )
    levels = fig.add_axes((0.155, 0.585, 0.79, 0.23))
    meter = fig.add_axes((0.155, 0.12, 0.79, 0.24), sharex=levels)

    levels.plot(
        time,
        belt,
        color="#247da6",
        linewidth=1.2,
        label="Vernier belt",
        gid="vernier-level",
    )
    levels.plot(
        time,
        polar,
        color="#753257",
        dashes=(3, 1.7),
        linewidth=1.4,
        label="Polar output",
        gid="polar-emitted-level",
    )
    fig.text(0.035, 0.915, "Breathing level (setup units)", fontsize=14.5, va="top")
    levels.legend(
        loc="lower left",
        bbox_to_anchor=(-0.16, 1.0),
        frameon=False,
        ncols=2,
        fontsize=13.5,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=0.85,
    )
    sampled = np.r_[belt[np.isfinite(belt)], polar[np.isfinite(polar)]]
    low, high = 2 * np.floor(sampled.min() / 2), 2 * np.ceil(sampled.max() / 2)
    levels.set(ylim=(low, high), yticks=np.arange(low, high + 1, 2))
    levels.tick_params(axis="x", labelbottom=False)

    fig.text(0.035, 0.509, "Simulated meter position", fontsize=14.5, va="top")
    meter.plot(
        time,
        positions["clip"],
        color="#9b4b1f",
        dashes=(4, 1.7),
        linewidth=1.55,
        label="Hard clipping",
        gid="linear-meter",
    )
    meter.plot(
        time,
        positions["compressed"],
        color="#116862",
        linewidth=1.5,
        label="Reduced-gain edges",
        gid="compressed-meter",
    )
    meter.legend(
        loc="lower left",
        bbox_to_anchor=(-0.16, 1.0),
        frameon=False,
        ncols=1,
        fontsize=13.5,
        handlelength=1.4,
        handletextpad=0.4,
        labelspacing=0.2,
    )
    meter.set(ylim=(-4, 104), yticks=[0, 50, 100], yticklabels=["0%", "50%", "100%"])
    duration = pin["nominal_tick_coverage_s"]
    first = pin["first_from_marker_s"]
    meter.axvspan(
        first,
        first + duration,
        color="#e7eeec",
        linewidth=0,
        zorder=-1,
        gid="longest-edge-run",
    )
    boundary = "top" if pin["edge"] == "upper" else "bottom"
    meter.text(
        first + duration / 2,
        22 if boundary == "top" else 78,
        f"{duration:.1f} s\nat the {boundary}",
        ha="center",
        va="center",
        fontsize=13,
        color="#384c4e",
    )
    meter.set_xlabel("Seconds from start of break", fontsize=14.5)
    for ax in (levels, meter):
        ax.set(xlim=(0, max(90, time[-1])), xticks=[0, 30, 60, 90])
        ax.tick_params(labelsize=13, pad=2, length=3)
        ax.grid(axis="y", color="#ccd5d3", linewidth=0.6)
    save_svg(
        fig,
        output,
        f"Two meter scales during Pilot {pilot}’s break after trial {trial}",
        "This is the full inter-block break with the longest stretch at one edge of the original meter. "
        "Top: the recorded Vernier belt and the frozen matched-timing Polar estimate in setup units. "
        "Bottom: two hypothetical displays of exactly the same Polar output at 10 Hz; "
        "0% is the bottom of each meter and 100% is the top. The shaded interval marks "
        f"{duration:.1f} seconds at the {boundary} of the hard-clipped meter. "
        "The reduced-gain edges preserve visible changes during this interval.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument(
        "--output", type=Path, default=ROOT / "docs/replay/pilot-display-range.svg"
    )
    args = cli.parse_args()
    files = sorted(args.data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected both original pilot exports")
    with threadpool_limits(1), figure_style("respyra-display-range"):
        draw(longest_break(files), args.output)
