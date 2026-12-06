import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from benchmark_paired_deviations import evaluate, released_estimates
from benchmark_pilot_baselines import prepare_baselines
from benchmark_polar_correlation import ROOT, balanced, load_trials
from benchmark_quiet_levels import TICKS, Window, level_windows
from benchmark_repeat_setup import PRIMARY, repeat_setup_inputs
from benchmark_rest_breaks import rest_breaks
from benchmark_setup_tempo import readouts as tempo_readouts
from benchmark_volitional_feedback import OUTCOMES, pilot_inputs, vernier_scores
from export_control_replay import (
    COLUMNS,
    COUPLING_COLUMN,
    MOTION_COLUMNS,
    PACKET_MEAN_COLUMNS,
    POSE_MIDPOINT_COLUMN,
    POSE_STEP_COLUMN,
    POSTURE_COLUMNS,
    RECALIBRATION_COLUMNS,
    TRIAL_METRICS,
    control_values,
    hold_stable_readout,
    normal_center_readout,
    quiet_plot,
    quiet_plot_asset,
    quiet_rest_scores,
    rest_change,
    rest_change_scores,
)
from polar_repeat_setup import MATCHED_TIMING, RepeatSetupTracker
from polar_setup_tempo import HOLD
from polar_stage_centers import pre_baseline_period, stage_center_readouts
from reconstruct_pilot_feedback import PACKET_SAMPLES, read_recording


def expected_normal_center(pause, windows, clock):
    normal = next(w for w in windows if w[1] == "normal")
    offset = 0.0
    if normal[0] != windows[0][0]:
        onset = normal[-2]
        indices = np.flatnonzero((clock >= onset) & (clock < onset + 20))
        cue = 0.25 * np.sin(2 * np.pi * (clock[indices] - onset) / 10)
        offsets = [
            np.quantile(cue[s] + .5, (.1, .9)) - np.quantile(pause[indices[s]], (.1, .9))
            for s in (slice(0, 100), slice(100, 200))
        ]
        offset = np.mean(offsets)
    return np.where(clock >= normal[-1], pause + offset, np.nan)


class ControlReplayTest(unittest.TestCase):
    def test_posture_replay_uses_the_same_clock_and_frozen_half_and_full_corrections(self):
        replay = ROOT / "docs/replay"
        waves = json.loads((replay / "pilot-winners-control.json").read_bytes())
        scores = json.loads((replay / "pilot-control-scores.json").read_bytes())
        self.assertEqual(waves["format"], "respyra-control-traces-v2")
        identifiers = (COUPLING_COLUMN, "control_posture_half", "control_posture_full")
        columns = [waves["columns"].index(name) + 1 for name in identifiers]
        for trial in waves["trials"]:
            for frame in trial["tracks"]:
                base, half, full = np.asarray(frame, dtype=float)[:, columns].T
                np.testing.assert_array_equal(np.isfinite(half), np.isfinite(base))
                np.testing.assert_allclose(half, (base + full) / 2, atol=1e-6)
        self.assertAlmostEqual(scores["scores"][identifiers[1]]["r"], .77296, places=5)
        self.assertAlmostEqual(scores["scores"][identifiers[2]]["r"], .76400, places=5)

    def test_packet_means_have_traces_and_scores_on_the_reserved_vernier_clock(self):
        replay = ROOT / "docs/replay"
        scores = json.loads((replay / "pilot-control-scores.json").read_bytes())
        waves = json.loads((replay / "pilot-winners-control.json").read_bytes())
        quiet = json.loads((replay / "pilot-quiet-windows.json").read_bytes())
        slots = {(row["condition"], row["repeat"]): row["tracks"] for row in waves["trials"]}
        for ms, expected in ((30, .500), (60, .537), (120, .568)):
            name = f"control_packet_mean_{ms}ms"
            column = waves["columns"].index(name)
            self.assertEqual(quiet["columns"][column], name)
            self.assertAlmostEqual(scores["scores"][name]["r"], expected, places=3)
            for measured in scores["trial_scores"]["trials"]:
                tracks = slots[measured["condition"], measured["repeat"]]
                trace = [row[column + 1] for row in tracks[measured["pilot"] - 1]]
                self.assertGreater(sum(value is not None for value in trace), 300)
                self.assertTrue(np.isfinite(measured["scores"][name]).all())

    def test_normal_center_requires_completed_normal_color_trial_and_complete_capture(self):
        windows = [(1, "deep", 1, 0, 40), (2, "normal_no_feedback", 1, 45, 85),
                   (3, "normal", 1, 90, 130)]
        clock = .037 + np.arange(1500) / 10
        wave = .8 + .5 * np.sin(2 * np.pi * clock / 10)
        self.assertTrue(np.isnan(normal_center_readout(wave, windows[:2], clock)).all())
        actual = normal_center_readout(wave, windows, clock)
        self.assertTrue(np.isnan(actual[clock < 130]).all())
        np.testing.assert_allclose(actual, expected_normal_center(wave, windows, clock))
        wave[920] = np.nan
        self.assertTrue(np.isnan(normal_center_readout(wave, windows, clock)).all())

    def test_rest_change_uses_median_endpoints_signed_gain_and_independent_coverage(self):
        windows = []
        time = .062 + np.arange(TICKS) / 10
        stamps = np.arange(-1, 5, .1)
        gap = stamps[(stamps < 1) | (stamps > 2.5)]
        for delta in (.049999, .05, -.199999, .20, -.30):
            reference = np.zeros(TICKS)
            reference[-5:] = delta
            reference[0], reference[-1] = 100, -100
            direct = 2 * reference
            values = np.column_stack((direct, -direct, np.zeros(TICKS), *([direct] * (len(COLUMNS) - 3))))
            rows = [level_windows("final", 4, time, reference, wave, stamps,
                                  gap if i == 3 else stamps, TICKS)[0]
                    for i, wave in enumerate(values.T)]
            windows.append(rest_change(rows, reference, values))
        missing_ref = level_windows("final", 4, time, reference, direct, gap, stamps, TICKS)[0]
        windows.append(rest_change([missing_ref] * len(COLUMNS), reference, values))
        scores = rest_change_scores(windows)
        self.assertEqual(scores["reference_windows"], 5)
        self.assertEqual(scores["opportunities"], {"small": 2, "large": 2})
        for band in scores["opportunities"]:
            measured = scores["methods"]
            for col, expected in enumerate((2.0, -2.0, 0.0, None)):
                self.assertEqual(measured[COLUMNS[col]][band], {
                    "covered": 0 if expected is None else 2, "correct": 2 if col == 0 else 0,
                    "median_gain": expected,
                })

    def test_quiet_plot_honors_native_gaps_and_keeps_metrics_before_rounding(self):
        time = .062345 + np.arange(TICKS) / 10
        stamps = np.arange(-1, 5, .1)
        belt = .13 + .01 * np.sin(time)
        trace = .11 + np.linspace(0, .100003 / .90, TICKS)
        gap = stamps[(stamps < 1) | (stamps > 2.5)]
        rows = [level_windows("9", 4, time, belt, trace, stamps, packets, TICKS)[0]
                for packets in (stamps, gap)]
        plot = quiet_plot(2, 9, rows, time, belt, np.column_stack((trace, trace)))
        self.assertEqual(plot["t"], time.round(4).tolist())
        self.assertEqual(plot["vernier"], belt.round(4).tolist())
        self.assertEqual(plot["polar"], [trace.round(4).tolist(), [None] * TICKS])
        self.assertAlmostEqual(plot["spread"][0], .100003, places=12)
        self.assertAlmostEqual(plot["mae"][0], np.mean(np.abs(trace - belt)), places=12)
        self.assertIsNone(plot["spread"][1])
        self.assertIsNone(plot["mae"][1])

    def test_all_quiet_plots_match_the_native_ticks_and_the_scored_belt_windows(self):
        replay = ROOT / "docs/replay"
        asset = json.loads((replay / "pilot-quiet-windows.json").read_bytes())
        score = json.loads((replay / "pilot-control-scores.json").read_bytes())["quiet_rest"]
        keys = [(w["pilot"], w["after"], w["start_s"]) for w in asset["windows"]]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(keys, sorted(keys, key=lambda x: (x[0], 36 if x[1] == "final" else x[1], x[2])))
        self.assertEqual(asset, quiet_plot_asset(asset["windows"], score))
        published = {(w["pilot"], w["after"], w["start_s"]): w for w in asset["windows"]}
        matched = COLUMNS.index("control_projection_matched")
        pause = COLUMNS.index("control_stage_pause")
        center = COLUMNS.index("control_stage_normal_center")
        for pilot, file in enumerate(sorted((ROOT / "data/xdf-csv").glob("*/metadata.json")), 1):
            streams = read_recording(file.parent)
            t, reference = prepare_baselines(streams)
            waves, _ = repeat_setup_inputs(t.packet, t.xyz, t.range_setup, t.clock, t.windows[0][-2],
                                           None, projection_matched=True)
            held = tempo_readouts(t.packet, t.xyz, t.range_setup, t.clock,
                                  t.periods["pre_baseline"], t.windows[0][-2])[HOLD]
            centered = expected_normal_center(held, t.windows, t.clock)
            blocks = [(n, a, b) for n, a, b, _ in
                      rest_breaks(*streams["markers"][:2], t.windows, streams["stim"][0])]
            for block, first, last in [*blocks, ("final", *t.periods["post_baseline"])]:
                use = (t.clock >= first) & (t.clock < last)
                time = t.clock[use] - first
                y, x = reference[use], waves[MATCHED_TIMING][use]
                rows = level_windows(str(block), last - first, time, y, x,
                                     streams["Respiration"][0] - first, t.packet - first, TICKS)
                for r in rows:
                    id_ = (pilot, block, r.start_s)
                    if not (r.belt_level <= .25 and r.belt_motion <= .10):
                        self.assertNotIn(id_, published)
                        continue
                    w = published.pop(id_)
                    select = (time >= r.start_s) & (time < r.start_s + 4)
                    self.assertEqual(int(select.sum()), TICKS)
                    np.testing.assert_array_equal(w["t"], (time[select] - r.start_s).round(4))
                    np.testing.assert_array_equal(w["vernier"], y[select].round(4))
                    np.testing.assert_array_equal(w["polar"][matched], x[select].round(4))
                    np.testing.assert_array_equal(w["polar"][pause], held[use][select].round(4))
                    np.testing.assert_array_equal(w["polar"][center], centered[use][select].round(4))
                    self.assertAlmostEqual(w["spread"][matched], r.polar_motion)
                    self.assertAlmostEqual(w["mae"][matched], r.mae)
                    polar = np.asarray(w["polar"])
                    self.assertEqual(polar.shape, (len(COLUMNS), TICKS))
                    np.testing.assert_allclose(np.ptp(np.quantile(polar, (.05, .95), axis=1), axis=0),
                                               w["spread"], rtol=0, atol=1e-4)
                    np.testing.assert_allclose(np.abs(polar - w["vernier"]).mean(axis=1),
                                               w["mae"], rtol=0, atol=1e-4)
        self.assertFalse(published)

    def test_quiet_rest_keeps_missing_outputs_in_vernier_denominator(self):
        def row(level=.1, motion=.05, polar=.09, error=.25):
            return Window("break", 0., 0, level, motion, .3, polar, error)

        one = {name: [row(), row(level=.5), row(motion=.11)] for name in COLUMNS}
        two = {name: [row(level=.25, motion=.10, polar=.1, error=.75),
                      row(polar=.11, error=.50), row(polar=np.nan, error=np.nan)]
               for name in COLUMNS}
        for groups in (one, two):
            groups[COLUMNS[-1]] = [
                Window(r.block, r.start_s, r.first, r.belt_level, r.belt_motion,
                       np.nan, np.nan, np.nan) for r in groups[COLUMNS[-1]]
            ]
        scores = quiet_rest_scores([one, two])
        self.assertEqual(scores["possible_windows"], 6)
        self.assertEqual(scores["pilot_reference_windows"], {"1": 1, "2": 3})
        self.assertEqual(scores["reference_windows"], 4)
        self.assertEqual(scores["methods"][COLUMNS[0]], {"covered": 3, "steady": 2, "median_level_mae": .5})
        self.assertEqual(scores["methods"][COLUMNS[-1]], {"covered": 0, "steady": 0, "median_level_mae": None})

    def test_scored_rest_uses_only_previous_posture_fits_and_completed_packets(self):
        file = min((ROOT / "data/xdf-csv").glob("*/metadata.json"))
        streams = read_recording(file.parent)
        t, _ = prepare_baselines(streams)
        _, start, end, _ = rest_breaks(*streams["markers"][:2], t.windows, streams["stim"][0])[0]
        stamps, raw, rate = streams["Accelerometer"]
        end_prefix = start + 40

        def replay(windows, stop):
            n = t.packet.searchsorted(stop, side="right")
            native = n * PACKET_SAMPLES
            return control_values(
                t.packet[:n], t.xyz[:n], {30: t.range_setup}, windows, t.clock[t.clock <= stop],
                file.parent, (stamps[:native], raw[:native], rate), rest_end=stop,
            )

        # Retain two more original posture updates, then remove them, their packets,
        # and the second half of the same rest. All earlier emitted values must agree.
        self.assertLess(end_prefix, end)
        later = replay(t.windows[:11], t.windows[10][-1])
        prefix = replay(t.windows[:9], end_prefix)
        ix = np.flatnonzero((t.clock >= start) & (t.clock < end_prefix))
        self.assertTrue(np.isfinite(prefix[ix]).all())
        np.testing.assert_allclose(prefix[ix], later[ix], rtol=0, atol=1e-10)

    def test_two_breath_traces_match_polar_alone_after_removing_future_input(self):
        replay = ROOT / "docs/replay"
        trials = load_trials(replay, include_setup=True)
        published, labels = released_estimates(replay, trials)
        columns = [labels.index(key) for key in (
            "control_repeat_setup", "control_repeat_setup_gain", "control_projection_matched",
            *MOTION_COLUMNS, "control_repeated_axis", "control_stage_range", "control_stage_cue", "control_stage_pause",
            "control_stage_normal_center", "control_hold_stable",
        )]
        recipes = (PRIMARY, "repeat setup 0.03 cue anchors", MATCHED_TIMING,
                   *MOTION_COLUMNS.values(), "repeated axis", "stage range", "stage cue", HOLD, "normal center", "limited timing")

        def altered_references(folder):
            streams = read_recording(folder)
            for kind in ("Respiration", "stim"):
                time, data, rate = streams[kind]
                streams[kind] = (time, np.full_like(data, -1234.0), rate)
            return streams

        with patch("benchmark_volitional_feedback.read_recording", side_effect=altered_references):
            for inputs, scored in pilot_inputs(ROOT / "data", trials, with_raw=True):
                packet, xyz, setup, windows, clock, folder, (_, raw, rate) = inputs
                paced_start = windows[0][-2]
                rest = pre_baseline_period(folder)
                with patch.object(RepeatSetupTracker, "fit", wraps=RepeatSetupTracker.fit) as fit:
                    all_waves, _ = repeat_setup_inputs(packet, xyz, setup[30], clock, paced_start, raw, motion_rate=rate)
                self.assertEqual(fit.call_count, 1)
                cutoff = windows[24][-2] + 10.37
                cut_packets = np.searchsorted(packet, cutoff, side="right")
                prior = clock <= cutoff
                prefix, _ = repeat_setup_inputs(
                    packet[:cut_packets], xyz[:cut_packets], setup[30], clock[prior],
                    paced_start, raw[:cut_packets * PACKET_SAMPLES], motion_rate=rate,
                )
                for bank, times, points, ticks in (
                    (all_waves, packet, xyz, clock),
                    (prefix, packet[:cut_packets], xyz[:cut_packets], clock[prior]),
                ):
                    alternative, _ = repeat_setup_inputs(
                        times, points, setup[30], ticks, paced_start, None,
                        projection_matched=True, cycle_axis=True,
                    )
                    bank["repeated axis"] = alternative[MATCHED_TIMING]
                    bank["stage range"], bank["stage cue"] = stage_center_readouts(
                        times, points, setup[30], ticks, rest, paced_start,
                    )
                    bank[HOLD] = tempo_readouts(times, points, setup[30], ticks, rest, paced_start)[HOLD]
                    bank["normal center"] = expected_normal_center(bank[HOLD], windows, ticks)
                    bank["limited timing"] = hold_stable_readout(
                        (times, points, setup[30], ticks, rest, paced_start), bank[HOLD], bank["normal center"],
                    )
                for recipe in recipes:
                    if recipe in (*MOTION_COLUMNS.values(), "stage range", "stage cue", HOLD, "normal center", "limited timing"):
                        # Matrix reductions for the last, shorter block can change the last bit.
                        np.testing.assert_allclose(prefix[recipe], all_waves[recipe][prior], rtol=0, atol=1e-10)
                    else:
                        np.testing.assert_array_equal(prefix[recipe], all_waves[recipe][prior])
                for trial, _ in scored:
                    begin = windows[trial.number - 1][-2]
                    ticks = np.rint((begin + trial.elapsed_ms / 1000 - clock[0]) * 10).astype(int)
                    expected = np.column_stack([all_waves[key][ticks] for key in recipes]).round(6)
                    if trial.number == 1:
                        expected[:] = np.nan
                    np.testing.assert_array_equal(
                        published[trial.pilot, trial.number][:, columns], expected,
                    )

    def test_in_memory_control_projection_can_be_scored_before_an_old_file_exists(self):
        trial = SimpleNamespace(
            condition="normal",
            repeat=5,
            pilot=1,
            number=12,
            elapsed_ms=np.array([50, 150]),
            references=np.array([[0.4, 0.01], [0.5, 0.02]]),
        )

        def projection(key, levels):
            return {
                "columns": [key],
                "trials": [
                    {
                        "condition": "normal",
                        "repeat": 5,
                        "tracks": [[[50, levels[0]], [150, levels[1]]]],
                    }
                ],
            }

        with tempfile.TemporaryDirectory() as temp:
            replay = Path(temp)
            (replay / "pilot-winners-harmonic.json").write_text(
                json.dumps(projection("harmonic_guarded", [0.6, 0.7]))
            )
            estimates, methods = released_estimates(
                replay, [trial], control_projection=projection("fresh", [0.2, 0.3])
            )
        self.assertEqual(methods, ["fresh", "harmonic_guarded", "recorded_cue"])
        np.testing.assert_array_equal(
            estimates[1, 12], [[0.2, 0.6, 0.4], [0.3, 0.7, 0.5]]
        )

    def test_scored_waveforms_use_the_original_clock_and_match_the_display_table(self):
        replay = ROOT / "docs/replay"
        projection = json.loads((replay / "pilot-winners-control.json").read_bytes())
        metadata = json.loads((replay / "pilot-control-scores.json").read_bytes())
        catalog = subprocess.check_output(
            [
                "node",
                "--input-type=module",
                "-e",
                (
                    "import {CONTROL_CHANNELS} from './docs/replay/comparison.js';"
                    "console.log(JSON.stringify(CONTROL_CHANNELS.map(channel=>channel.id)));"
                ),
            ],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(list(COLUMNS), projection["columns"])
        self.assertEqual(json.loads(catalog), projection["columns"])
        quiet = metadata["quiet_rest"]
        self.assertEqual((quiet["window_seconds"], quiet["possible_windows"], quiet["reference_windows"]),
                         (4, 222, 18))
        self.assertEqual(quiet["pilot_reference_windows"], {"1": 8, "2": 10})
        self.assertEqual(list(quiet["methods"]), list(COLUMNS))
        self.assertTrue(all(m["covered"] == 18 for m in quiet["methods"].values()))
        changes = metadata["rest_changes"]
        self.assertEqual((changes["window_seconds"], changes["endpoint_ticks"], changes["reference_windows"]),
                         (4, 5, 178))
        self.assertEqual(changes["thresholds"], {"small": .05, "large": .20})
        self.assertEqual(changes["opportunities"], {"small": 55, "large": 93})
        self.assertEqual(list(changes["methods"]), list(COLUMNS))
        rest_anchored = (COUPLING_COLUMN, *PACKET_MEAN_COLUMNS, *POSTURE_COLUMNS, *RECALIBRATION_COLUMNS, POSE_STEP_COLUMN, POSE_MIDPOINT_COLUMN)
        self.assertTrue(all(results[size]["covered"] == count for method, results in changes["methods"].items()
                            if method not in rest_anchored for size, count in changes["opportunities"].items()))
        for name in rest_anchored:
            self.assertEqual(
                {size: row["covered"] for size, row in changes["methods"][name].items()},
                {"small": 51, "large": 80},
            )
        matched_changes = changes["methods"]["control_projection_matched"]
        self.assertEqual((matched_changes["small"]["correct"], matched_changes["large"]["correct"]), (23, 72))
        # Independently reproduced by benchmark_curved_setup on the same marked rest intervals.
        self.assertAlmostEqual(matched_changes["small"]["median_gain"], -1.118087546358598)
        self.assertAlmostEqual(matched_changes["large"]["median_gain"], .9128393566682722)
        # Independent continuous-stream quiet-level audit (all six breaks and both final rests).
        self.assertEqual(quiet["methods"]["control_projection_matched"]["steady"], 0)
        self.assertAlmostEqual(quiet["methods"]["control_projection_matched"]["median_level_mae"],
                               0.2939067885236464)
        slots = {
            (row["condition"], row["repeat"]): row["tracks"]
            for row in projection["trials"]
        }
        self.assertEqual(len(slots), 36)
        reserved, scores = [], []
        for trial in load_trials(replay, include_setup=True):
            rows = slots[trial.condition, trial.repeat][trial.pilot - 1]
            self.assertEqual([row[0] for row in rows], trial.elapsed_ms.tolist())
            values = np.asarray([row[1:] for row in rows], dtype=float)
            if trial.number == 1:
                self.assertTrue(np.isnan(values).all())
                continue
            if trial.repeat >= 5:
                reserved.append(trial)
                region = trial.score_span
                scores.append(
                    vernier_scores(trial.references[region, 1], values[region])
                )
        self.assertEqual(len(reserved), metadata["reserved_trials"])
        aggregates = balanced(np.asarray(scores), reserved, range(len(reserved)))
        cue_rows = np.asarray([
            vernier_scores(t.references[t.score_span, 1], t.references[t.score_span, :1])
            for t in reserved
        ])
        cue = balanced(cue_rows, reserved, range(len(reserved)))[0]
        detail = metadata["trial_scores"]
        self.assertEqual(detail["columns"], list(TRIAL_METRICS))
        trials_by_id = {(row["pilot"], row["number"]): row for row in detail["trials"]}
        self.assertEqual(len(detail["trials"]), 24)
        self.assertEqual(set(trials_by_id), {(t.pilot, t.number) for t in reserved})
        indices = [OUTCOMES.index(key) for key in TRIAL_METRICS]
        for t, polar, cue_row in zip(reserved, scores, cue_rows, strict=True):
            entry = trials_by_id[t.pilot, t.number]
            self.assertEqual((entry["condition"], entry["repeat"]), (t.condition, t.repeat))
            self.assertEqual(list(entry["scores"]), [*COLUMNS, "recorded_cue"])
            expected = np.vstack((polar, cue_row))[:, indices]
            actual = np.asarray(list(entry["scores"].values()))
            # Published waveform samples are rounded; cutoff classifications must still agree.
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
            np.testing.assert_array_equal(actual[:, 0] >= 0.90, expected[:, 0] >= 0.90)
        np.testing.assert_allclose([metadata["cue_scores"][k] for k in OUTCOMES], cue)
        # The browser traces are rounded to six decimal places after scoring.
        score_keys = (
            "r",
            "plv",
            "depth_ratio_at_vernier_turns",
            "return_ratio_at_vernier_turns",
            "level_rmse",
        )
        for label, results in zip(COLUMNS, aggregates, strict=True):
            for name in score_keys:
                self.assertAlmostEqual(
                    results[OUTCOMES.index(name)],
                    metadata["scores"][label][name],
                    places=5,
                )
        estimates, names = released_estimates(replay, reserved)
        paired = evaluate(reserved, estimates, names)["balanced"]
        display = metadata["repeat_differences"]
        self.assertEqual(set(display), {"pairs", "scored_ticks", "scores"})
        self.assertEqual(display["pairs"], paired["pairs"])
        self.assertEqual(display["scored_ticks"], paired["scored_ticks"])
        self.assertEqual(
            list(display["scores"]), [*COLUMNS, "harmonic_guarded", "recorded_cue"]
        )
        for key in names:
            self.assertEqual(
                display["scores"][key],
                {
                    measure: paired["methods"][key][measure]
                    for measure in ("delta_r", "delta_slope")
                },
            )
