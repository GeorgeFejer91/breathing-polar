# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Draw every paired deep-minus-shallow excursion on the original setup scale."""

import argparse
from pathlib import Path

import numpy as np
from benchmark_depth_conditions import report
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from reconstruct_pilot_feedback import ROOT
from replay_figures import figure_style, save_svg

SENSORS = (
    ("Vernier", "Vernier belt", "#156687", "o"),
    ("control_projection_matched", "Polar · matched timing", "#79345b", "D"),
)


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def draw(groups, output):
    rows = sorted(groups, key=lambda g: (g["pilot"], g["repeat"], g["display"]))
    expected = [(p, r, d) for p in (1, 2) for r in (5, 6) for d in ("color", "gray")]
    if [(g["pilot"], g["repeat"], g["display"]) for g in rows] != expected:
        raise ValueError("Expected both displays and repeats 5–6 for each wearer")
    values = np.array([[g["deep_minus_shallow"][k] for k, *_ in SENSORS] for g in rows])
    if not np.isfinite(values).all():
        raise ValueError("Expected all eight paired contrasts to be available")
    low, high = (
        np.floor(min(0, values.min()) * 2) / 2,
        np.ceil(max(0, values.max()) * 2) / 2,
    )
    ticks = np.arange(low, high + 0.25, 0.5)

    fig = Figure(figsize=(4.5, 8.3))
    axes = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(left=0.265, right=0.965, top=0.815, bottom=0.10, hspace=0.31)
    fig.text(0.025, 0.975, "Deep minus shallow excursion", va="top", fontsize=17)
    handles = [
        Line2D(
            [],
            [],
            marker=marker,
            markersize=6.5,
            linestyle="none",
            color=color,
            label=label,
        )
        for _, label, color, marker in SENSORS
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.018, 0.932),
        ncols=2,
        frameon=False,
        handlelength=0.85,
        handletextpad=0.4,
        columnspacing=0.9,
        fontsize=14,
    )
    for pilot, ax in enumerate(axes, 1):
        ax.set_title(
            f"Pilot {pilot}", loc="left", fontsize=15.5, pad=3, fontweight="bold"
        )
        ax.set(xlim=(low - 0.03, high + 0.03), ylim=(3.63, -0.66))
        ax.set_xticks(ticks, [f"{t:g}".replace("-", "−") for t in ticks])
        ax.set_yticks(
            range(4),
            [f"Repeat {r}\n{d.capitalize()}" for _, r, d in expected[:4]],
            linespacing=1.35,
        )
        ax.tick_params(axis="both", labelsize=14, pad=3, length=0)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.grid(axis="x", color="#d6dfe1", linewidth=0.65)
        ax.axvline(0, color="#53666d", linewidth=1.1, zorder=1)
        for y, row in enumerate(rows[(pilot - 1) * 4 : pilot * 4]):
            key = f"pilot{pilot}-repeat{row['repeat']}-{row['display']}"
            points = row["deep_minus_shallow"]
            ax.plot(
                [points[k] for k, *_ in SENSORS],
                [y, y],
                color="#98a5aa",
                lw=1,
                zorder=2,
            )
            for i, (name, _, color, marker) in enumerate(SENSORS):
                value = points[name]
                ax.plot(
                    value,
                    y,
                    marker=marker,
                    markersize=6.1,
                    color=color,
                    linestyle="none",
                    zorder=3,
                    gid=f"{key}-{'vernier' if i == 0 else 'polar'}",
                )
                ax.annotate(
                    signed(value),
                    (value, y),
                    xytext=(0, 5 if i == 0 else -5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if i == 0 else "top",
                    color=color,
                    fontsize=15,
                )
    axes[-1].set_xlabel("Difference in setup spans", fontsize=15, labelpad=5)
    save_svg(
        fig,
        output,
        "Deep minus shallow breathing excursion by wearer",
        "All eight matched condition comparisons. Blue circles show Vernier. Purple diamonds "
        "show Polar H10 matched timing. Positive values indicate more excursion in the deep "
        "condition. Each trial's excursion is its median of ten-second 90th-minus-10th "
        "percentile spans. Both signals retain their frozen setup scales. No trial display "
        "gain is applied.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--output", type=Path, default=ROOT / "docs/replay/pilot-depth-conditions.svg"
    )
    args = cli.parse_args()
    with figure_style("respyra-deep-shallow-conditions"):
        draw(report(args.replay)["groups"], args.output)
