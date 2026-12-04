# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Plot a Vernier-selected low, quiet interval from each pilot on the original level scale."""

import argparse
from pathlib import Path

import numpy as np
from benchmark_quiet_levels import SECONDS, analyze
from matplotlib.figure import Figure
from reconstruct_pilot_feedback import ROOT, read_recording
from replay_figures import figure_style, save_svg
from threadpoolctl import threadpool_limits


def draw(examples, output):
    if len(examples) != 2 or any(e is None for e in examples):
        raise ValueError("Both pilots must have a qualifying example")
    values = np.concatenate(
        [wave for _, _, belt, polar in examples for wave in (belt, polar)]
    )
    finite = values[np.isfinite(values)]
    limits = (
        0.5 * np.floor(min(0, finite.min()) / 0.5),
        0.5 * np.ceil(max(1, finite.max()) / 0.5),
    )
    ticks = np.arange(np.ceil(limits[0]), np.floor(limits[1]) + 1)
    fig = Figure(figsize=(4.4, 5.65))
    fig.text(0.035, 0.981, "Breathing level (setup units)", fontsize=17, va="top")
    lines = []
    descriptions = []
    for pilot, (location, example) in enumerate(
        zip((0.52, 0.133), examples, strict=True), 1
    ):
        window, time, belt, polar = example
        block = (
            "Final rest"
            if window.block == "final_rest"
            else f"Break after trial {int(window.block.removeprefix('after_'))}"
        )
        ax = fig.add_axes((0.166, location, 0.79, 0.218))
        ax.text(
            0,
            1.50,
            f"Pilot {pilot} · {block}",
            transform=ax.transAxes,
            fontsize=14.5,
            ha="left",
            va="top",
        )
        interval = f"{window.start_s:g}–{window.start_s + SECONDS:g} s"
        ax.text(
            0,
            1.23,
            f"{interval} from the start",
            transform=ax.transAxes,
            fontsize=12.8,
            ha="left",
            va="top",
        )
        (a,) = ax.plot(
            time,
            belt,
            color="#247da6",
            linewidth=1.65,
            label="Vernier belt",
            gid=f"vernier-pilot-{pilot}",
        )
        (b,) = ax.plot(
            time,
            polar,
            color="#704366",
            linewidth=1.7,
            dashes=(3, 1.9),
            label="Polar H10",
            gid=f"polar-pilot-{pilot}",
        )
        lines = [a, b]
        ax.set(xlim=(0, SECONDS), ylim=limits, xticks=range(5), yticks=ticks)
        ax.tick_params(labelsize=12.5, pad=2, length=3)
        ax.grid(axis="y", color="#ccd5d3", linewidth=0.6)
        descriptions.append(f"Pilot {pilot}, {block.lower()}, {interval}.")
        if pilot == 1:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Seconds within the interval", fontsize=14)
    fig.legend(
        handles=lines,
        loc="upper left",
        bbox_to_anchor=(0.027, 0.933),
        frameon=False,
        ncols=2,
        fontsize=14,
        columnspacing=1.1,
        handlelength=1.4,
        handletextpad=0.4,
    )
    description = (
        "Vernier belt force and the frozen matched-timing Polar estimate, both on their original "
        "setup scales. Both panels use the same vertical axis. Each interval was chosen solely "
        "by its Vernier movement being nearest the median among low, quiet four-second intervals "
        "for that pilot. " + " ".join(descriptions)
    )
    save_svg(
        fig, output, "Four seconds of quiet Vernier force in each pilot", description
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument(
        "--output", type=Path, default=ROOT / "docs/replay/quiet-vernier-levels.svg"
    )
    args = cli.parse_args()
    files = sorted(args.data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected both original pilot exports")
    with threadpool_limits(1), figure_style("respyra-quiet-vernier-levels"):
        draw([analyze(read_recording(f.parent))[1] for f in files], args.output)
