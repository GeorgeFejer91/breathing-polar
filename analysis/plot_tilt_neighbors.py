# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Plot the closest two measured orientation histories in different contexts for each wearer."""

import argparse
from pathlib import Path

import numpy as np
from benchmark_tilt_neighbors import report
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from reconstruct_pilot_feedback import ROOT
from replay_figures import figure_style, save_svg
from threadpoolctl import threadpool_limits


def context_label(sample):
    kind, _, number = sample["context"].rpartition("_")
    if kind == "trial":
        name = f"Trial {number}"
    elif kind == "break_after":
        name = f"Break after trial {number}"
    else:
        name = "Final rest"
    return f"{name} · {sample['end_s']:.1f} s"


def draw(pilots, output):
    examples = {p: pilot["closest_trajectory"] for p, pilot in pilots.items()}
    levels = [
        v
        for w in examples.values()
        for s in w["pair"]
        for k in ("vernier", "matched")
        for v in s[k]
    ]
    low, high = (
        np.floor(2 * min(0, min(levels))) / 2,
        np.ceil(2 * max(1, max(levels))) / 2,
    )
    max_angle = np.ceil(10 * max(max(w["angle_deg"]) for w in examples.values())) / 10
    for pilot, example in examples.items():
        fig = Figure(figsize=(4.0, 5.85))
        axes = fig.subplots(3, 1, sharex=True)
        fig.subplots_adjust(left=0.145, right=0.97, top=0.73, bottom=0.095, hspace=0.88)
        t = example["relative_s"]
        fig.text(0.028, 0.972, f"Pilot {pilot}", fontsize=18, va="top", weight="bold")
        axes[0].plot(t, example["angle_deg"], color="#434d56", lw=1.8, gid="angle")
        axes[0].set(ylim=(0, max_angle), yticks=[0, max_angle / 2, max_angle])
        axes[0].set_title("H10 angle between intervals (°)", loc="left", fontsize=13.8)
        for ax, key, title in zip(
            axes[1:],
            ("vernier", "matched"),
            ("Vernier belt (setup spans)", "Polar matched timing (setup spans)"),
            strict=True,
        ):
            ax.set(ylim=(low, high))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
            ax.set_title(title, fontsize=13.8, loc="left")
            for i, (s, color, style) in enumerate(
                zip(example["pair"], ("#126152", "#8d461b"), ("-", "--"), strict=True)
            ):
                ax.plot(
                    t,
                    s[key],
                    label=context_label(s),
                    color=color,
                    linestyle=style,
                    lw=1.8,
                    gid=f"{key}-interval-{i + 1}",
                )
        for ax in axes:
            ax.set(xlim=(-2, 0), xticks=[-2, -1, 0])
            ax.grid(axis="y", color="#d3dbd9", lw=0.6)
            ax.tick_params(labelsize=12)
        axes[-1].set_xlabel("Seconds relative to interval end", fontsize=13.5)
        fig.legend(
            *axes[1].get_legend_handles_labels(),
            loc="upper left",
            bbox_to_anchor=(0.022, 0.932),
            fontsize=13.5,
            handlelength=1.6,
            labelspacing=0.24,
            borderpad=0.15,
            frameon=False,
        )
        save_svg(
            fig,
            output / f"similar-tilt-pilot-{pilot}.svg",
            f"Pilot {pilot}: two intervals with similar Polar orientation",
            f"The closest pair in this wearer, RMS angle {example['rms_deg']:.3f} degrees. "
            "Comparison uses the same level scale for measured belt and matched-timing Polar feedback.",
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument("--output", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    with threadpool_limits(1), figure_style("similar-h10-tilt"):
        draw(report(args.data, args.replay)["pilots"], args.output)
