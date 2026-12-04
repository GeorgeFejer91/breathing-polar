# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Plot a simulated box breath using the measured normal setup range for each H10."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from reconstruct_pilot_feedback import ROOT
from replay_figures import figure_style, save_svg
from threadpoolctl import threadpool_limits
from verify_rest_gain_live import verify


def plot(pilots, output, mobile):
    fig = Figure(figsize=(3.25, 5.45) if mobile else (8.5, 3.5), facecolor="white")
    axes = (
        fig.subplots(2, 1, sharey=True) if mobile else fig.subplots(1, 2, sharey=True)
    )
    if mobile:
        fig.subplots_adjust(left=0.17, right=0.965, top=0.78, bottom=0.115, hspace=0.50)
    else:
        fig.subplots_adjust(left=0.072, right=0.97, top=0.675, bottom=0.21, wspace=0.19)
    fig.text(0.028, 0.974, "Simulated box breath", weight="bold", fontsize=16, va="top")
    fig.text(
        0.028,
        0.917 if mobile else 0.864,
        "Feedback height in setup spans",
        fontsize=11.2,
        va="top",
    )
    for ax, p in zip(axes, ("1", "2"), strict=True):
        trial = pilots[p]["box_check"]["plot_1x"]
        t = np.asarray(trial["time_s"])
        if (
            not np.allclose(t, np.arange(-40, 161) / 10)
            or not np.isfinite([trial["adjusted"], trial["settled_for_command"]]).all()
        ):
            raise ValueError(
                "Expected the complete normal-range simulated box on the 10 Hz clock"
            )
        for start in (4, 12):
            ax.axvspan(start, start + 4, color="#e1eae6", linewidth=0)
        ax.plot(
            t,
            trial["settled_for_command"],
            color="#555157",
            lw=1.6,
            dashes=(4, 2.4),
            label="Settled height",
            gid=f"pilot-{p}-settled",
        )
        ax.plot(
            t,
            trial["adjusted"],
            color="#00636b",
            lw=1.7,
            label="Polar feedback",
            gid=f"pilot-{p}-emitted",
        )
        ax.set_title(f"Pilot {p} setup", loc="left", fontsize=12, weight="bold", pad=5)
        ax.set(xlim=(-4, 16), xticks=[-4, 0, 4, 8, 12, 16])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=10.4 if mobile else 11)
        ax.grid(axis="y", color="#647478", alpha=0.25, linewidth=0.5)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.024, 0.88 if mobile else 0.815),
        ncols=2,
        frameon=False,
        handlelength=2,
        handletextpad=0.36,
        columnspacing=0.75,
        fontsize=10.2 if mobile else 11.5,
        borderaxespad=0,
    )
    fig.text(
        0.53,
        0.027 if mobile else 0.057,
        "Seconds from start of rise",
        ha="center",
        fontsize=11.5,
    )
    save_svg(
        fig,
        output,
        "Simulated four-second box breath",
        "Simulated strap movement uses each pilot's measured normal setup range. After a low lead-in, "
        "the strap rises for four seconds, holds high for four, falls for four, and holds low for four. "
        "Shading marks both holds. Dashed gray is the settled height for each imposed orientation. "
        "Solid teal shows the causal Polar estimate. Both panels share the same scale.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--output", type=Path, default=ROOT / "docs/replay/polar-rest-gain-box.svg"
    )
    args = cli.parse_args()
    with threadpool_limits(1), figure_style("rest-gain-box"):
        pilots = verify(args.data, args.replay, include_box=True)
        plot(pilots, args.output, mobile=False)
        plot(pilots, args.output.with_stem(args.output.stem + "-mobile"), mobile=True)
