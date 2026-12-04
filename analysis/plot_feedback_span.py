# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Draw normal-midpoint and trial-specific retrospective correlations for all reserved trials."""

import argparse
from pathlib import Path

import numpy as np
from benchmark_feedback_span import report
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from reconstruct_pilot_feedback import ROOT
from replay_figures import figure_style, save_svg
from threadpoolctl import threadpool_limits

GREEN = "#166057"
PURPLE = "#773b76"
SERIES = (
    ("Normal midpoint · live-compatible", "o", GREEN, GREEN),
    ("Hindsight fit to this trial’s Vernier · 17 traces", "D", PURPLE, "white"),
)


def trial_groups(rows):
    groups = []
    for pilot in (1, 2):
        group = sorted(
            (r for r in rows if r["pilot"] == pilot), key=lambda r: r["number"]
        )
        conditions = {r["condition"] for r in group}
        if (
            len(group) != 12
            or len({r["number"] for r in group}) != 12
            or len(conditions) != 6
            or {(r["condition"], r["repeat"]) for r in group}
            != {(condition, repeat) for condition in conditions for repeat in (5, 6)}
        ):
            raise ValueError(
                f"Expected both reserved repetitions of every condition in Pilot {pilot}"
            )
        for row in group:
            actual, hindsight = row["normal_midpoint_r"], row["extended"]["r"]
            if not (
                0 <= actual <= hindsight + 1e-10 and actual <= 1 and 0 <= hindsight <= 1
            ):
                raise ValueError(
                    "A trial violates the plotted scale or fitted comparison"
                )
        groups.append(group)
    if sum(map(len, groups)) != len(rows):
        raise ValueError("Unexpected additional trial")
    return groups


def condition_label(row):
    depth, _, suffix = row["condition"].partition("_")
    if depth not in ("normal", "deep", "shallow") or suffix not in ("", "no_feedback"):
        raise ValueError(f"Unknown condition {row['condition']!r}")
    return f"{row['number']}   {depth.title()} · {'gray' if suffix else 'color'}"


def draw(groups, path, *, mobile):
    # These are physical extents; tick labels remain fully editable SVG text.
    if mobile:
        fig = Figure(figsize=(3.55, 8.35), facecolor="white")
        panels = ((0.40, 0.531, 0.57, 0.335), (0.40, 0.078, 0.57, 0.335))
        title_size, legend_size, label_size = 15, 10.2, 10.2
        legend_top = 0.951
    else:
        fig = Figure(figsize=(9.0, 4.35), facecolor="white")
        panels = ((0.175, 0.15, 0.307, 0.58), (0.675, 0.15, 0.307, 0.58))
        title_size, legend_size, label_size = 18, 12, 11
        legend_top = 0.905
    fig.text(
        0.017,
        0.988,
        "Agreement with Vernier",
        va="top",
        fontsize=title_size,
        weight="bold",
    )
    handles = [
        Line2D(
            [],
            [],
            marker=m,
            linestyle="none",
            color=c,
            markerfacecolor=fill,
            markeredgewidth=1.5,
            markersize=6.4,
            label=name,
        )
        for name, m, c, fill in SERIES
    ]
    fig.legend(
        handles=handles,
        ncols=1 if mobile else 2,
        loc="upper left",
        bbox_to_anchor=(0.015, legend_top),
        borderaxespad=0,
        borderpad=0,
        frameon=False,
        handlelength=1.2,
        handletextpad=0.4,
        labelspacing=0.4,
        columnspacing=1.25,
        fontsize=legend_size,
    )
    for pilot, (rows, box) in enumerate(zip(groups, panels, strict=True), 1):
        ax = fig.add_axes(box)
        span = len(rows)
        ax.set(xlim=(0, 1), ylim=(span - 0.5, -0.5))
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.text(
            0.9,
            1.015,
            "0.90",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=label_size,
            color="#465257",
        )
        ax.set_yticks(np.arange(span), [condition_label(row) for row in rows])
        ax.tick_params(axis="x", labelsize=label_size, pad=3, length=3)
        ax.tick_params(axis="y", labelsize=label_size, pad=4, length=0)
        ax.spines["left"].set_visible(False)
        for x in (0, 0.5, 1):
            ax.axvline(x, color="#d4dcd9", lw=0.7, zorder=0)
        ax.axvline(
            0.9,
            color="#566367",
            linestyle=(0, (3, 3)),
            lw=1,
            gid=f"pilot-{pilot}-goal",
            zorder=0,
        )
        for y in (1.5, 3.5, 5.5, 7.5, 9.5):
            ax.axhline(y, color="#e1e6e2", lw=0.6, zorder=0)
        fig.text(
            0.017 if mobile or pilot == 1 else 0.517,
            box[1] + box[3] + (0.018 if mobile else 0.025),
            f"Pilot {pilot}",
            fontsize=label_size + 2,
            weight="bold",
        )
        ax.set_xlabel("Signed correlation (r)", fontsize=label_size + 1, labelpad=4)
        for y, row in enumerate(rows):
            xs = (row["normal_midpoint_r"], row["extended"]["r"])
            ys = (y + 0.13, y - 0.13)
            prefix = f"pilot-{pilot}-trial-{row['number']}"
            ax.plot(xs, ys, color="#81908f", lw=1.1, zorder=1, gid=f"{prefix}-pair")
            for x, level, style, name in zip(
                xs, ys, SERIES, ("live", "hindsight"), strict=True
            ):
                _, marker, color, fill = style
                ax.plot(
                    x,
                    level,
                    marker,
                    ms=5.5,
                    mec=color,
                    mfc=fill,
                    mew=1.3,
                    zorder=2,
                    gid=f"{prefix}-{name}",
                )
    current_count = sum(
        r["normal_midpoint_r"] >= 0.9 for group in groups for r in group
    )
    hindsight_count = sum(r["extended"]["r"] >= 0.9 for group in groups for r in group)
    description = (
        f"Each row is one reserved paced trial. The left labels give trial number, instructed depth, "
        f"and original display color condition. Within each depth and color pair, the first row is repeat 5 "
        f"and the second is repeat 6. Filled green circles show the normal-midpoint Polar estimate; "
        f"open purple diamonds show a separate retrospective fit of all 17 Polar traces to that trial’s Vernier. "
        f"The dashed line marks 0.90: {current_count} of 24 trials reached it with the live-compatible estimate "
        f"and {hindsight_count} with the retrospective fit."
    )
    save_svg(
        fig, path, "Signed correlation with Vernier in 24 reserved trials", description
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument("--output", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1), figure_style("polar-feedback-span"):
        groups = trial_groups(report(args.data, args.replay)["trials"])
        for mobile, suffix in ((False, ""), (True, "-mobile")):
            draw(
                groups, args.output / f"pilot-feedback-span{suffix}.svg", mobile=mobile
            )
