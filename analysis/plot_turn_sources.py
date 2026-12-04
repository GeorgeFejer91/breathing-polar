# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "scipy==1.17.1", "scikit-learn==1.8.0", "matplotlib==3.10.8"]
# ///
"""Draw Pilot 2's frozen Polar feedback and the times marked by two peak detectors."""

import argparse
from pathlib import Path

import numpy as np
from benchmark_pilot_baselines import prepare_baselines
from benchmark_repeat_setup import repeat_setup_readouts
from benchmark_turn_sources import detected
from matplotlib.figure import Figure
from polar_repeat_setup import HZ, MATCHED_TIMING
from reconstruct_pilot_feedback import ROOT, read_recording
from replay_figures import figure_style, save_svg
from threadpoolctl import threadpool_limits


def rest_samples(streams):
    timeline, belt = prepare_baselines(streams)
    waves, _ = repeat_setup_readouts(
        timeline, streams["Accelerometer"][1], projection_matched=True
    )
    start, stop = timeline.periods["post_baseline"]
    ix = (timeline.clock >= start) & (timeline.clock < stop)
    time = timeline.clock[ix] - start
    belt = belt[ix]
    polar = waves[MATCHED_TIMING][ix]
    if not (
        np.allclose(np.diff(time), 1 / HZ)
        and np.isfinite(belt).all()
        and np.isfinite(polar).all()
    ):
        raise ValueError("This figure expects continuous paired final-rest samples")
    return time, belt, polar


def draw(time, belt, polar, output):
    # Detect events over the whole marked rest before restricting the trace illustration.
    markers = [
        ("vernier", "Vernier belt", "#247da6", detected(belt, 0.15)[0]),
        ("polar-015", "Polar · 0.15 s", "#753257", detected(polar, 0.15)[0]),
        ("polar-100", "Polar · 1.0 s", "#85420d", detected(polar, 1.0)[0]),
    ]
    visible = time < 30
    fig = Figure(figsize=(4.25, 5.65))
    fig.text(
        0.03, 0.98, "Pilot 2 · Peak times during final rest", fontsize=15, va="top"
    )
    ax = fig.add_axes((0.14, 0.56, 0.81, 0.22))
    ax.plot(
        time[visible],
        belt[visible],
        color=markers[0][2],
        label="Vernier belt",
        gid="vernier-level",
    )
    ax.plot(
        time[visible],
        polar[visible],
        color="#397436",
        dashes=(3, 2),
        label="Polar H10",
        gid="polar-level",
    )
    for (key, _, color, indices), shape, size, face, label in zip(
        markers[1:],
        ("o", "^"),
        (9, 5),
        ("none", markers[2][2]),
        ("Peaks · σ 0.15 s", "Peaks · σ 1.0 s"),
        strict=True,
    ):
        indices = indices[visible[indices]]
        ax.plot(
            time[indices],
            polar[indices],
            linestyle="none",
            marker=shape,
            markersize=size,
            markerfacecolor=face,
            markeredgecolor=color,
            markeredgewidth=1.2,
            label=label,
            gid=f"{key}-wave-peaks",
        )
    heights = np.r_[belt[visible], polar[visible]]
    bottom = min(0, np.floor(2 * (heights.min() - 0.04)) / 2)
    top = max(1, np.ceil(2 * (heights.max() + 0.04)) / 2)
    ax.set(xlim=(0, 30), ylim=(bottom, top), xticks=[0, 10, 20, 30])
    ticks = np.arange(bottom, top + 0.1, 0.5)
    ax.set_yticks(ticks, [f"{value:g}" for value in ticks])
    ax.set_title("Breathing level (setup units)", loc="left", fontsize=14)
    ax.grid(axis="y", color="#ced7d5", linewidth=0.6)
    ax.set_xlabel("Seconds from start of rest", fontsize=14)
    ax.tick_params(labelsize=13)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.015, 0.94),
        ncols=2,
        frameon=False,
        handlelength=2,
        columnspacing=1.2,
        fontsize=13.5,
    )

    rug = fig.add_axes((0.14, 0.115, 0.81, 0.26))
    rug.set_title("Peak times across all 180 seconds", loc="left", fontsize=15, pad=5)
    for row, (key, label, color, indices) in zip((2, 1, 0), markers, strict=True):
        rug.text(0, row + 0.20, f"{label} ({len(indices)})", fontsize=13.5, va="bottom")
        # A narrow tick keeps events distinguishable when many peaks are close on a phone.
        rug.plot(
            time[indices],
            np.full(len(indices), row),
            linestyle="none",
            marker="|",
            markersize=7,
            markeredgewidth=1.1,
            color=color,
            gid=f"{key}-all-peaks",
        )
    rug.set(xlim=(0, 180), ylim=(-0.37, 2.69), xticks=[0, 60, 120, 180], yticks=[])
    rug.spines["left"].set_visible(False)
    rug.set_xlabel("Seconds from start of rest", fontsize=14)
    rug.tick_params(labelsize=13)
    save_svg(
        fig,
        output,
        "Peak markers and feedback level during Pilot 2’s final rest",
        "Top: first 30 seconds. Solid blue shows the Vernier belt; dashed green shows "
        "the frozen matched-timing Polar estimate, both in original setup units. Circles "
        "and triangles mark independently detected Polar peaks with 0.15 s and 1.0 s "
        "Gaussian sigma, respectively. Their heights are the original Polar output at "
        "the marked times. Smoothing affects the offline event detector only. Bottom: "
        "every detected peak in the full final rest, including the Vernier reference "
        "using 0.15 s sigma. Times are seconds relative to the recorded start marker.",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/xdf-csv")
    cli.add_argument(
        "--output", type=Path, default=ROOT / "docs/replay/pilot-rest-peak-markers.svg"
    )
    args = cli.parse_args()
    files = sorted(args.data.glob("*/metadata.json"))
    if len(files) != 2:
        raise ValueError("Expected the two original pilot exports in recording order")
    with threadpool_limits(1), figure_style("respyra-rest-peak-markers"):
        draw(*rest_samples(read_recording(files[1].parent)), args.output)


if __name__ == "__main__":
    main()
