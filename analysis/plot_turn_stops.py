# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Plot four seconds of fixed-input Polar feedback after measured Vernier turns."""

import argparse
from pathlib import Path

import numpy as np
from benchmark_turn_stops import SCORED, report
from matplotlib.figure import Figure
from polar_repeat_setup import HZ
from reconstruct_pilot_feedback import ROOT
from replay_figures import figure_style, save_svg
from threadpoolctl import threadpool_limits


def draw(stops, output, mobile=False):
    fig = Figure(figsize=(2.8, 6.5) if mobile else (4.0, 4.8))
    fig.text(
        0.025,
        0.98,
        "Median change from entry\n(setup spans)"
        if mobile
        else "Median change from entry (setup spans)",
        weight="bold",
        fontsize=14,
        va="top",
    )
    if mobile:
        axes = fig.subplots(4, 1, sharex=True, sharey=True).reshape(2, 2)
        fig.subplots_adjust(left=0.18, right=0.97, bottom=0.09, top=0.775, hspace=0.72)
    else:
        axes = fig.subplots(2, 2, sharex=True, sharey=True)
        fig.subplots_adjust(
            left=0.16, right=0.98, bottom=0.15, top=0.73, wspace=0.17, hspace=0.86
        )
    groups = []
    for pilot, pair, top in zip((1, 2), axes, (0.8, 0.425), strict=True):
        counts = []
        for ax, turn, title in zip(
            pair, ("peak", "trough"), ("Belt peak", "Belt trough"), strict=True
        ):
            events = [s for s in stops if s["pilot"] == pilot and s["turn"] == turn]
            curves = np.asarray(
                [
                    np.column_stack((s["delta_levels"], s["limited_delta"]))
                    for s in events
                ]
            )
            if (
                not events
                or curves.shape[1:] != (4 * HZ + 1, len(SCORED))
                or not np.isfinite(curves).all()
            ):
                raise ValueError(
                    f"Incomplete fixed-input curves for Pilot {pilot}, {turn}"
                )
            medians = np.median(curves, axis=0)
            groups.append(medians)
            counts.append(len(events))
            time = np.arange(len(medians)) / HZ
            ax.axhspan(-0.1, 0.1, color="#e5eceb", zorder=0)
            ax.axhline(0, color="#808c8e", linewidth=0.65)
            ax.plot(
                time,
                medians[:, SCORED.index("full")],
                color="#27667b",
                linewidth=2.2,
                label="Full timing",
                gid=f"pilot-{pilot}-{turn}-full",
            )
            ax.plot(
                time,
                medians[:, SCORED.index("hold_stable")],
                color="#863e21",
                linewidth=1.6,
                dashes=(3, 1.5, 1, 1.5),
                marker="D",
                markevery=(5, 10),
                markersize=3.1,
                markerfacecolor="white",
                label="Limited timing",
                gid=f"pilot-{pilot}-{turn}-limited",
            )
            ax.plot(
                time,
                medians[:, SCORED.index("direct")],
                color="#075e49",
                linewidth=1.8,
                dashes=(3, 1.8),
                label="Direct tilt",
                gid=f"pilot-{pilot}-{turn}-direct",
            )
            if mobile:
                title = f"Pilot {pilot} · {len(events)} belt {turn}s"
            ax.set_title(title, fontsize=11.8, loc="left", pad=4)
            ax.set(xlim=(0, 4), xticks=[0, 2, 4])
            ax.tick_params(labelsize=11, pad=2, length=2.5)
        if counts[0] != counts[1]:
            raise ValueError("Each selected breath must contribute both turns")
        if not mobile:
            fig.text(
                0.025,
                top,
                f"Pilot {pilot} · {counts[0]} breath cycles",
                weight="bold",
                fontsize=12.8,
            )
    bound = max(0.2, 0.1 * np.ceil(np.max(np.abs(groups)) / 0.1))
    axes[0, 0].set(
        ylim=(-bound, bound),
        yticks=[-bound, 0, bound],
        yticklabels=[f"−{bound:g}", "0", f"+{bound:g}"],
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.005, 0.91 if mobile else 0.935),
        ncols=2 if mobile else 3,
        frameon=False,
        handlelength=1.6,
        handletextpad=0.4,
        columnspacing=0.8,
        fontsize=11.6 if mobile else 10.8,
    )
    fig.text(
        0.52,
        0.018 if mobile else 0.045,
        "Seconds with input held fixed",
        ha="center",
        fontsize=12,
    )
    save_svg(
        fig,
        output,
        "Four simulated seconds after a measured breathing turn",
        "The lines show median changes from each readout’s own entry level after the last Polar "
        "acceleration vector is repeated. Each panel starts at one wearer’s Vernier peaks or "
        "troughs. Solid blue shows the normal-midpoint readout with timing correction. "
        "The brown line with diamonds shows limited timing adjustment. Dashed green shows "
        "direct tilt alone on the same setup scale. Shading spans ±0.10 "
        "of the setup range from the entry level.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--output", type=Path, default=ROOT / "docs/replay/pilot-turn-stops.svg"
    )
    args = cli.parse_args()
    with threadpool_limits(1), figure_style("respyra-turn-stops"):
        stops = report(args.data, args.replay, include_curves=True)["stops"]
        draw(stops, args.output)
        draw(stops, args.output.with_stem(args.output.stem + "-mobile"), mobile=True)
