# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.2", "pylsl==1.18.2", "pyxdf==1.17.5", "scipy==1.17.0"]
# ///
"""Generate two-stage bench commands and compile observed XDF markers for scoring."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from combiner_tape_geometry import CHEST_FRACTIONS, DEFAULT_CHEST_FRACTION, stage_gains
from pyxdf import load_xdf
from wearer_control_markers import STREAM_TYPE, record, recorded_blocks

SCHEMA = "polar-combiner-plan-v1"
KINDS = ("plateaus", "redistributions", "waveforms")
PLATEAU_S = 6
BOX_PHASE_S = 4
RAMP_S = 1.25
OUTER_MM = 4
APPROACH_MM = 0.75
REVERSAL_TAPE_MM = 0.5
BACK_REVERSAL_TAPE_MM = 0.48
GUIDE_TRAVEL_MM = 2
BACK_ONLY_RATIOS = (1, 1.5)


class BenchPlan:
    def __init__(self):
        self.frames = [(0.0, 0.0, 0.0)]
        self.windows = []
        self.reversals = []
        self.plateaus = 0

    @property
    def time(self):
        return self.frames[-1][0]

    def advance(self, seconds, a, b):
        self.frames.append((round(self.time + seconds, 6), a, b))

    def window(self, kind, condition, start):
        window = {
            "id": f"w{len(self.windows) + 1:02d}",
            "kind": kind,
            "condition": condition,
            "nominal_start_s": start,
            "nominal_end_s": self.time,
        }
        self.windows.append(window)
        return window

    def plateau(self, condition, a, b, *, ramp_s=RAMP_S):
        self.advance(ramp_s, a, b)
        start = self.time
        self.advance(PLATEAU_S, a, b)
        self.window("plateaus", condition, start)
        self.plateaus += 1


def stage_targets(
    midpoint, offset, active, *, raw_feed=False, chest_fraction=DEFAULT_CHEST_FRACTION
):
    if active == "A":
        return midpoint + 2 * offset, midpoint
    if active == "B":
        return midpoint, midpoint + 2 * offset
    if raw_feed:
        return midpoint + 2 * chest_fraction * offset, midpoint + 2 * (
            1 - chest_fraction
        ) * offset
    return midpoint + offset, midpoint + offset


def append_reversals(
    plan, ratio, levels, *, raw_feed=False, chest_fraction=DEFAULT_CHEST_FRACTION
):
    step = (BACK_REVERSAL_TAPE_MM if raw_feed else REVERSAL_TAPE_MM) / ratio
    approach = 2 / ratio if raw_feed else APPROACH_MM
    for level, center in levels:
        for active in ("A", "B", "both"):
            for direction in (-1, 1):
                condition = f"{level} {active} reversal {direction:+d}"
                first = plan.plateaus
                for offset, ramp in (
                    (direction * approach, RAMP_S),
                    (0, RAMP_S),
                    (direction * step, 0.4 if raw_feed else RAMP_S),
                ):
                    targets = stage_targets(
                        center,
                        offset,
                        active,
                        raw_feed=raw_feed,
                        chest_fraction=chest_fraction,
                    )
                    plan.plateau(condition, *targets, ramp_s=ramp)
                plan.reversals.append(
                    {
                        "condition": condition,
                        "input": active,
                        "direction": direction,
                        "target_mean_step_mm": step,
                        "approach": first,
                        "from": first + 1,
                        "to": first + 2,
                    }
                )


def append_back_reversals(plan, ratio):
    for level, center in (("middle", 0), ("high", OUTER_MM), ("low", -OUTER_MM)):
        for direction in (-1, 1):
            condition = f"{level} back strap reversal {direction:+d}"
            first = plan.plateaus
            raw_center = ratio * center
            for offset in (ratio * APPROACH_MM, 0, BACK_REVERSAL_TAPE_MM):
                plan.plateau(condition, raw_center + direction * offset, 0)
            plan.reversals.append(
                {
                    "condition": condition,
                    "direction": direction,
                    "target_input_step_mm": BACK_REVERSAL_TAPE_MM,
                    "approach": first,
                    "from": first + 1,
                    "to": first + 2,
                }
            )


def append_guide_holds(plan, ratio):
    checks = []
    for level, center in (("low", -OUTER_MM), ("high", OUTER_MM)):
        condition = f"{level} hold with guide motion"
        anchor = ratio * center
        plan.plateau(condition, anchor, 0)
        for offset in (-GUIDE_TRAVEL_MM, GUIDE_TRAVEL_MM):
            before = plan.plateaus - 1
            plan.plateau(condition, anchor, offset)
            plan.plateau(condition, anchor, 0)
            checks.append(
                {
                    "condition": condition,
                    "target_guide_step_mm": offset,
                    "before": before,
                    "during": before + 1,
                    "after": before + 2,
                }
            )
    plan.advance(RAMP_S, 0, 0)
    return checks


def append_redistributions(plan, levels, *, half_travel=3, directions=(1,)):
    for level, center in levels:
        for direction in directions:
            a, b = center - direction * half_travel, center + direction * half_travel
            plan.advance(RAMP_S, a, b)
            start = plan.time
            plan.advance(1.5, a, b)
            plan.advance(3, b, a)
            plan.advance(1.5, b, a)
            label = f"{level} exchange"
            if len(directions) > 1:
                label += f" {direction:+d}"
            plan.window("redistributions", label, start)


def append_varied_pace(
    plan, ratio, *, back_strap=False, chest_fraction=DEFAULT_CHEST_FRACTION
):
    def targets(mean, exchange):
        if back_strap:
            return mean, 0
        chest_gain, waist_gain = stage_gains(ratio, chest_fraction)
        return (
            chest_gain * (mean + 4 * (1 - chest_fraction) * exchange),
            waist_gain * (mean - 4 * chest_fraction * exchange),
        )

    plan.advance(RAMP_S, *targets(-3, 0))
    start = plan.time
    for period, depth in ((7, 6), (10, 10), (6, 7), (12, 12), (8, 8), (9, 6)):
        for i in range(1, 10 * period + 1):
            phase = 2 * math.pi * i / (10 * period)
            mean = -3 + depth * (1 - math.cos(phase)) / 2
            exchange = 0.8 * math.sin(phase)
            plan.advance(0.1, *targets(mean, exchange))
    plan.window("waveforms", "varied depth and pace", start)


def append_box(plan, *, back_ratio=None, cycles=4, levels=(-OUTER_MM, OUTER_MM)):
    def targets(level):
        return (back_ratio * level, 0) if back_ratio is not None else (level, level)

    low, high = levels
    plan.advance(RAMP_S, *targets(low))
    start = plan.time
    holds = []
    for cycle in range(1, cycles + 1):
        for label, level in (("high", high), ("low", low)):
            plan.advance(BOX_PHASE_S, *targets(level))
            onset = plan.time
            plan.advance(BOX_PHASE_S, *targets(level))
            holds.append(
                {
                    "label": f"box {cycle} {label}",
                    "nominal_start_s": onset,
                    "nominal_end_s": plan.time,
                }
            )
    plan.advance(RAMP_S, 0, 0)
    plan.window("waveforms", "four-second box", start)["holds"] = holds


def build_plan(
    ratio,
    *,
    back_strap=False,
    guide_holds=False,
    feed_play_positions=None,
    chest_fraction=DEFAULT_CHEST_FRACTION,
):
    if guide_holds and not back_strap:
        raise ValueError("Guide holds require a single back strap")
    if ratio not in (2, 3, 4) and not (back_strap and ratio in BACK_ONLY_RATIOS):
        raise ValueError(
            "Choose 2:1, 3:1 or 4:1, or 1:1 or 3:2 for a single back strap"
        )
    if ratio == int(ratio):
        ratio = int(ratio)
    if chest_fraction != DEFAULT_CHEST_FRACTION and (
        back_strap or feed_play_positions is None
    ):
        raise ValueError(
            "A different chest fraction requires a two-tape feed play plan"
        )
    if feed_play_positions is not None:
        if back_strap:
            raise ValueError("Feed play requires the two tape inputs")
        low, high = feed_play_positions
        if not (math.isfinite(low) and math.isfinite(high) and low < 0 < high):
            raise ValueError("Feed play positions must straddle the middle at zero")
        stage_gains(ratio, chest_fraction)
    else:
        low, high = -OUTER_MM, OUTER_MM
    levels = (("middle", 0), ("high", high), ("low", low))
    plan = BenchPlan()
    if back_strap:
        append_back_reversals(plan, ratio)
        append_varied_pace(plan, ratio, back_strap=True)
        append_box(plan, back_ratio=ratio, cycles=2)
    else:
        raw_feed = feed_play_positions is not None
        append_reversals(
            plan, ratio, levels, raw_feed=raw_feed, chest_fraction=chest_fraction
        )
        if raw_feed:
            append_redistributions(
                plan, levels, half_travel=0.36 / ratio, directions=(-1, 1)
            )
        else:
            append_redistributions(plan, levels)
        append_varied_pace(plan, ratio, chest_fraction=chest_fraction)
        append_box(
            plan, levels=(low, high) if chest_fraction == 0.5 else (-OUTER_MM, OUTER_MM)
        )
    protocol = {
        "schema": SCHEMA,
        "reduction": ratio,
        "windows": plan.windows,
        "reversals": plan.reversals,
    }
    if back_strap:
        protocol["mechanism"] = "back_strap"
    if guide_holds:
        protocol["guide_holds"] = append_guide_holds(plan, ratio)
    if feed_play_positions is not None:
        protocol["capstan_ratio"] = ratio
        protocol["chest_fraction"] = chest_fraction
    return plan.frames, protocol


def write_plan(destination, ratio, **options):
    if destination.exists():
        raise FileExistsError("Choose a new bench plan directory")
    frames, plan = build_plan(ratio, **options)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "bench"
        staged.mkdir()
        with (staged / "stage-targets.csv").open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.writer(file)
            writer.writerow(("elapsed_s", "target_a_mm", "target_b_mm"))
            writer.writerows((f"{t:.6f}", f"{a:.6f}", f"{b:.6f}") for t, a, b in frames)
        if "capstan_ratio" in plan:
            a_gain, b_gain = stage_gains(plan["capstan_ratio"], plan["chest_fraction"])
            with (staged / "raw-tape-targets.csv").open(
                "w", encoding="utf-8", newline=""
            ) as file:
                writer = csv.writer(file)
                writer.writerow(
                    ("elapsed_s", "raw_chest_target_mm", "raw_waist_target_mm")
                )
                writer.writerows(
                    (f"{t:.6f}", f"{-a / a_gain:.6f}", f"{-b / b_gain:.6f}")
                    for t, a, b in frames
                )
        (staged / "plan.json").write_text(
            json.dumps(plan, indent=2) + "\n", encoding="utf-8"
        )
        staged.rename(destination)


def planned_windows(plan):
    if plan.get("schema") != SCHEMA:
        raise ValueError("Expected a generated combiner plan")
    ids = set()
    for window in plan["windows"]:
        if window["kind"] not in KINDS or window["id"] in ids:
            raise ValueError("Expected unique planned windows with known kinds")
        ids.add(window["id"])
    if not ids:
        raise ValueError("The bench plan has no windows")
    return plan["windows"]


def marker_guide(plan):
    for w in planned_windows(plan):
        label = f"{w['id']} {w['condition']}"
        yield (
            f"Start {label} at observed onset (planned {w['nominal_start_s']:g} s)",
            f"block {w['kind']} {w['id']}",
        )
        for hold in w.get("holds", []):
            yield (
                f"Start {hold['label']} hold (planned {hold['nominal_start_s']:g} s)",
                f"hold {hold['label']}",
            )
            yield (
                f"End {hold['label']} hold (planned {hold['nominal_end_s']:g} s)",
                "end",
            )
        yield f"End {label} (planned {w['nominal_end_s']:g} s)", "end"
    yield "Save completion while LabRecorder is still recording", "quit"


def windows_from_xdf(xdf, plan, marker_id, setup_mm, tolerance, min_excursion):
    windows = planned_windows(plan)
    if (
        len(setup_mm) != 3
        or not all(math.isfinite(x) for x in setup_mm)
        or not setup_mm[0] < setup_mm[1] < setup_mm[2]
    ):
        raise ValueError("Provide three measured, ordered carriage anchors")
    if not all(math.isfinite(n) and n > 0 for n in (tolerance, min_excursion)):
        raise ValueError("Set positive, finite clock and cycle tolerances")
    streams, _ = load_xdf(
        str(xdf),
        synchronize_clocks=False,
        dejitter_timestamps=False,
        select_streams=[{"type": STREAM_TYPE, "source_id": marker_id}],
    )
    blocks = recorded_blocks(streams, marker_id, tolerance)
    expected = [(window["kind"], window["id"]) for window in windows]
    found = [(block["condition"], block["name"]) for block in blocks]
    if found != expected or any(b["score_cycles"] or b["cues"] for b in blocks):
        raise ValueError(
            "Recorded markers must match every planned window once and in order"
        )
    result = {kind: [] for kind in KINDS}
    box_holds = []
    for window, observed in zip(windows, blocks, strict=True):
        result[window["kind"]].append(
            {
                "condition": window["condition"],
                "start_s": observed["start_s"],
                "end_s": observed["end_s"],
            }
        )
        holds = observed["opportunities"]
        expected_holds = [("hold", h["label"]) for h in window.get("holds", [])]
        if [(h["kind"], h["label"]) for h in holds] != expected_holds:
            raise ValueError(
                f"Recorded holds must match the planned holds in {window['id']}"
            )
        box_holds.extend(
            {
                "condition": h["label"],
                "start_s": h["start_mark_s"],
                "end_s": h["end_mark_s"],
            }
            for h in holds
        )
    protocol = {
        "setup_mm": setup_mm,
        "min_cycle_excursion_mm": min_excursion,
        **result,
        "reversals": plan["reversals"],
        "box_holds": box_holds,
    }
    if plan.get("mechanism") == "back_strap":
        protocol.update(mechanism="back_strap", reduction=plan["reduction"])
        if "guide_holds" in plan:
            protocol["guide_holds"] = plan["guide_holds"]
    if "capstan_ratio" in plan:
        protocol["capstan_ratio"] = plan["capstan_ratio"]
        fraction = plan.get("chest_fraction", DEFAULT_CHEST_FRACTION)
        stage_gains(plan["capstan_ratio"], fraction)
        protocol["chest_fraction"] = fraction
    return protocol


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    generate = commands.add_parser("plan")
    generate.add_argument("destination", type=Path)
    generate.add_argument(
        "--ratio", type=float, choices=(*BACK_ONLY_RATIOS, 2, 3, 4), required=True
    )
    generate.add_argument(
        "--back-strap",
        action="store_true",
        help="Generate the single-input back strap program",
    )
    generate.add_argument(
        "--guide-holds",
        action="store_true",
        help="Add guide motion during fixed high and low strap positions",
    )
    generate.add_argument(
        "--feed-play-positions",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        help="Run the raw tape reversal check at two positions relative to setup middle (mm)",
    )
    generate.add_argument(
        "--chest-fraction",
        type=float,
        choices=CHEST_FRACTIONS,
        default=DEFAULT_CHEST_FRACTION,
    )
    mark = commands.add_parser("mark")
    mark.add_argument("plan", type=Path)
    mark.add_argument("destination", type=Path)
    compile_windows = commands.add_parser("windows")
    compile_windows.add_argument("plan", type=Path)
    compile_windows.add_argument("xdf", type=Path)
    compile_windows.add_argument("destination", type=Path)
    compile_windows.add_argument("--marker-source-id", required=True)
    compile_windows.add_argument("--setup-mm", type=float, nargs=3, required=True)
    compile_windows.add_argument("--clock-tolerance-s", type=float, required=True)
    compile_windows.add_argument("--min-cycle-excursion-mm", type=float, required=True)
    args = parser.parse_args()
    if args.action == "plan":
        if args.ratio in BACK_ONLY_RATIOS and not args.back_strap:
            generate.error("--ratio 1 or 1.5 requires --back-strap")
        if args.guide_holds and not args.back_strap:
            generate.error("--guide-holds requires --back-strap")
        if args.feed_play_positions and args.back_strap:
            generate.error("--feed-play-positions requires the two tape inputs")
        if (
            args.chest_fraction != DEFAULT_CHEST_FRACTION
            and not args.feed_play_positions
        ):
            generate.error("--chest-fraction 0.5 requires --feed-play-positions")
        write_plan(
            args.destination,
            args.ratio,
            back_strap=args.back_strap,
            guide_holds=args.guide_holds,
            feed_play_positions=args.feed_play_positions,
            chest_fraction=args.chest_fraction,
        )
    elif args.action == "mark":
        plan = json.loads(args.plan.read_bytes())
        planned_windows(plan)
        record(args.destination, guidance=marker_guide(plan))
    else:
        windows = windows_from_xdf(
            args.xdf,
            json.loads(args.plan.read_bytes()),
            args.marker_source_id,
            args.setup_mm,
            args.clock_tolerance_s,
            args.min_cycle_excursion_mm,
        )
        with args.destination.open("x", encoding="utf-8") as file:
            file.write(json.dumps(windows, indent=2, allow_nan=False) + "\n")
