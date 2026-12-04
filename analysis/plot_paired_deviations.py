# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Draw the Vernier and Polar differences measured on each same-condition repeat pair."""

import argparse
from pathlib import Path

import numpy as np
from benchmark_paired_deviations import (
    ROOT,
    correlation,
    matched_indices,
    released_estimates,
)
from benchmark_polar_correlation import CONDITIONS, load_trials
from matplotlib.figure import Figure
from replay_figures import figure_style, save_svg


def paired_series(directory):
    trials = [r for r in load_trials(directory) if r.repeat in (5, 6)]
    estimates, methods = released_estimates(directory, trials)
    column = methods.index("control_gravity_fast")
    slots = {(t.pilot, t.condition, t.repeat): t for t in trials}
    pairs = {}
    for pilot in (1, 2):
        for condition in CONDITIONS:
            a, b = [slots[pilot, condition, repeat] for repeat in (5, 6)]
            ia, ib = matched_indices(a, b)
            left, right = (
                estimates[a.pilot, a.number][ia],
                estimates[b.pilot, b.number][ib],
            )
            shared = np.isfinite(
                np.column_stack((left, right, a.references[ia], b.references[ib]))
            ).all(axis=1)
            # Keep each gap in place when drawing lines on the original repeat-5 clock.
            traces = np.full((len(a.elapsed_ms), 2), np.nan)
            traces[ia[shared], 0] = (
                a.references[ia[shared], 1] - b.references[ib[shared], 1]
            )
            traces[ia[shared], 1] = left[shared, column] - right[shared, column]
            pairs[pilot, condition] = a.elapsed_ms / 1000, traces
    return pairs


def draw(pairs, output, *, mobile):
    amplitude = max(np.nanmax(np.abs(trace)) for _, trace in pairs.values())
    bound = np.ceil(1.05 * amplitude * 10) / 10
    fig = Figure(figsize=(3.25, 16.8) if mobile else (9, 8.8))
    axes = fig.subplots(12 if mobile else 6, 1 if mobile else 2, squeeze=False)
    if mobile:
        fig.subplots_adjust(left=0.11, right=0.96, top=0.944, bottom=0.041, hspace=0.62)
    else:
        fig.subplots_adjust(
            left=0.068, right=0.98, top=0.874, bottom=0.068, wspace=0.16, hspace=0.50
        )
        for i in range(2):
            fig.text(
                axes[0, i].get_position().x0,
                0.914,
                f"Pilot {i + 1}",
                fontsize=13,
                fontweight="bold",
            )
    fig.text(0.015, 0.992, "Repeat 5 − repeat 6 (setup units)", va="top")
    for col, pilot in enumerate((1, 2)):
        for row, condition in enumerate(CONDITIONS):
            ax = axes[col * len(CONDITIONS) + row, 0] if mobile else axes[row, col]
            time, trace = pairs[pilot, condition]
            shared = np.isfinite(trace).all(axis=1)
            r = correlation(*trace[shared].T)
            ax.axhline(0, color="#a6b0ae", linewidth=0.7)
            ax.plot(time, trace[:, 0], label="Vernier belt", color="#247da6")
            ax.plot(
                time,
                trace[:, 1],
                label="Polar H10 · fast",
                color="#397436",
                dashes=(3, 2),
            )
            ax.set(
                xlim=(0, 40),
                ylim=(-bound, bound),
                xticks=[0, 10, 20, 30, 40],
                yticks=[-1, 0, 1],
            )
            if not mobile and row != len(CONDITIONS) - 1:
                ax.tick_params(labelbottom=False)
            depth = condition.split("_", maxsplit=1)[0]
            color = "gray" if condition.endswith("_no_feedback") else "color"
            prefix = f"Pilot {pilot} · " if mobile else ""
            ax.set_title(
                f"{prefix}{depth.capitalize()} · {color} target",
                loc="left",
                fontsize=9.5 if mobile else 11,
            )
            ax.set_title(
                f"r {r:+.2f}" if r is not None else "r unavailable",
                loc="right",
                fontsize=9,
            )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0, 0.976),
        ncols=2,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.3,
    )
    fig.supxlabel("Seconds into repeat 5", fontsize=10, y=0.012)
    save_svg(
        fig,
        output,
        "Same-condition repeat differences for both pilots",
        "Vernier belt and fast-smoothed Polar H10 estimates, "
        "each subtracting repeat 6 from repeat 5 at matched 10 Hz ticks. "
        "Positive means repeat 5 was higher. Every condition uses one scale.",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument("--output", type=Path, default=ROOT / "docs/replay")
    args = cli.parse_args()
    pairs = paired_series(args.replay)
    args.output.mkdir(parents=True, exist_ok=True)
    with figure_style("respyra-repeat-differences"):
        draw(pairs, args.output / "pilot-repeat-differences.svg", mobile=False)
        draw(pairs, args.output / "pilot-repeat-differences-mobile.svg", mobile=True)


if __name__ == "__main__":
    main()
