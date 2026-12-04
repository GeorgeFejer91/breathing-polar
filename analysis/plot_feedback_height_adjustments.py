# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Plot two preselected normal/color trials with fixed Polar-only height adjustments."""

import argparse
from pathlib import Path

import numpy as np
from benchmark_feedback_gain_curve import AFFINE, apply_curve
from benchmark_feedback_gain_curve import report as gain_report
from benchmark_marked_rest_offset import report as rest_report
from benchmark_paired_deviations import released_estimates
from benchmark_polar_correlation import load_trials
from matplotlib.figure import Figure
from reconstruct_pilot_feedback import ROOT
from replay_figures import figure_style, save_svg
from threadpoolctl import threadpool_limits

ADJUSTMENTS = (
    ("gain", "Setup gain + midpoint"),
    ("rest", "Rest recenter"),
    ("combined", "Live rest + gain"),
)


def examples(data, replay):
    trials = [
        t for t in load_trials(replay) if t.condition == "normal" and t.repeat == 5
    ]
    if [t.pilot for t in trials] != [1, 2]:
        raise ValueError("Expected both first reserved normal/color trials")
    released, columns = released_estimates(replay, trials)
    fits = gain_report(data, replay)["setups"]
    rests = rest_report(data, replay)["pilots"]
    rows = []
    for t in trials:
        fit = fits[t.pilot][AFFINE]
        rest = rests[str(t.pilot)]
        trial_rest = next(row for row in rest["paced"] if row["trial"] == t.number)
        if max(fit["trial"], rest["anchor_before_trial"]) >= t.number:
            raise ValueError("Both original setup captures must precede the example")
        # Replay coordinates retain the recorded millisecond clock and six-decimal Polar height.
        use = t.score_span
        time = t.elapsed_ms[use] / 1000
        original = released[t.pilot, t.number][
            use, columns.index("control_stage_normal_center")
        ]
        traces = {
            "vernier": t.references[use, 1],
            "original": original,
            "gain": apply_curve(original, fit),
            "rest": original + trial_rest["shift"],
            "combined": rest["anchor"]["polar"]
            + rest["gain"] * (original - trial_rest["anchor"]["polar"]),
        }
        if (
            not np.all(np.diff(t.elapsed_ms[use]) == 100)
            or not np.isfinite(list(traces.values())).all()
            or trial_rest["ticks"] != len(time)
        ):
            raise ValueError("Expected the complete registered scored window")
        # Replay coordinates round the parent heights to six decimals before scaling.
        rmse = np.sqrt(np.mean((traces["combined"] - traces["vernier"]) ** 2))
        if (
            abs(rmse - trial_rest["methods"]["rest_offset_and_gain"]["level_rmse"])
            > rest["gain"] * 5.1e-7
        ):
            raise ValueError(
                "Combined height disagrees with the full-precision benchmark"
            )
        rows.append((t.pilot, t.number, time, traces))
    return rows


def draw(rows, output, mobile):
    fig = Figure(figsize=(3.15, 11.6) if mobile else (8.5, 7.3), facecolor="white")
    if mobile:
        axes = fig.subplots(6, 1)
        fig.subplots_adjust(
            left=0.16, right=0.965, bottom=0.053, top=0.870, hspace=0.81
        )
    else:
        axes = fig.subplots(3, 2)
        fig.subplots_adjust(
            left=0.075, right=0.98, bottom=0.095, top=0.829, hspace=0.69, wspace=0.21
        )
    fig.text(
        0.024,
        0.985,
        "Height in setup spans",
        weight="bold",
        fontsize=16 if mobile else 19,
        va="top",
    )
    fig.text(
        0.024,
        0.959 if mobile else 0.936,
        "Normal depth, color feedback · repeat 5",
        fontsize=11.2 if mobile else 14,
        va="top",
    )
    values = np.concatenate(
        [wave for _, _, _, traces in rows for wave in traces.values()]
    )
    lower, upper = (
        np.floor(min(0, values.min()) * 2) / 2,
        np.ceil(max(1, values.max()) * 2) / 2,
    )
    # Keep the four individual comparisons in reading order, then compare the
    # live combination for both wearers on the last row (last two phone panels).
    ordered = axes.reshape(-1)
    for i, (pilot, number, time, traces) in enumerate(rows):
        panels = (ordered[2 * i], ordered[2 * i + 1], ordered[4 + i])
        for ax, (key, name) in zip(panels, ADJUSTMENTS, strict=True):
            prefix = f"pilot-{pilot}-trial-{number}-{key}"
            title = (
                f"Pilot {pilot} · trial {number}"
                + ("\n" if mobile else "   /   ")
                + name
            )
            ax.set_title(
                title,
                fontsize=11.3 if mobile else 13.1,
                weight="bold",
                loc="left",
                linespacing=1.5,
                pad=4,
            )
            for height in range(int(np.ceil(lower)), int(np.floor(upper)) + 1):
                ax.axhline(height, linewidth=0.7, color="#dce3e1", zorder=0)
            ax.plot(
                time,
                traces["vernier"],
                color="#17607d",
                lw=1.6,
                label="Vernier belt",
                gid=f"{prefix}-vernier",
            )
            ax.plot(
                time,
                traces["original"],
                color="#36594d",
                lw=1.4,
                dashes=(4.5, 2.4),
                label="Original Polar",
                gid=f"{prefix}-original",
            )
            ax.plot(
                time,
                traces[key],
                color="#943c19",
                lw=1.55,
                dashes=(3, 1.4, 0.8, 1.4),
                label="Adjusted Polar",
                gid=f"{prefix}-adjusted",
            )
            ax.set(
                xlim=(0, 40),
                ylim=(lower, upper),
                xticks=[0, 10, 20, 30, 40],
                yticks=np.arange(np.ceil(lower), np.floor(upper) + 1),
            )
            ax.tick_params(labelsize=10.6 if mobile else 12, length=3, pad=2)
    fig.legend(
        *ordered[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.015, 0.940 if mobile else 0.888),
        frameon=False,
        ncols=2 if mobile else 3,
        borderpad=0,
        borderaxespad=0,
        labelspacing=0.28,
        handlelength=2.3,
        handletextpad=0.45,
        columnspacing=0.82,
        fontsize=11 if mobile else 12,
    )
    fig.text(
        0.53,
        0.016 if mobile else 0.033,
        "Seconds from trial start",
        ha="center",
        fontsize=12,
    )
    description = (
        "Each wearer's first reserved normal-depth trial with color feedback. "
        "Solid blue is measured Vernier, dashed green is the normal-midpoint Polar estimate, "
        "and dash-dot brown is the alternative named above each panel. One adjusts gain and midpoint "
        "from earlier normal setup breaths. The rest recenter shifts the level once. "
        "The two final panels apply the live rest-and-gain calculation to the recorded Polar trace. "
        "It scales each movement from the preceding rest and adds the first rest's fixed height. "
        "All panels use the same height and time scales and retain the original registered sample times."
    )
    save_svg(
        fig,
        output,
        "Recorded breathing with three Polar height adjustments",
        description,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument("--replay", type=Path, default=ROOT / "docs/replay")
    cli.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/replay/pilot-feedback-height-adjustments.svg",
    )
    args = cli.parse_args()
    with threadpool_limits(1), figure_style("polar-feedback-height-adjustments"):
        rows = examples(args.data, args.replay)
        draw(rows, args.output, mobile=False)
        draw(rows, args.output.with_stem(args.output.stem + "-mobile"), mobile=True)
