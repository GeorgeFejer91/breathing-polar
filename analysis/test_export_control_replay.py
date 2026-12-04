import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from benchmark_paired_deviations import evaluate, released_estimates
from benchmark_polar_correlation import ROOT, balanced, load_trials
from benchmark_repeat_setup import PRIMARY, repeat_setup_inputs
from benchmark_volitional_feedback import OUTCOMES, pilot_inputs, vernier_scores
from export_control_replay import COLUMNS, MOTION_COLUMNS, TRIAL_METRICS
from polar_repeat_setup import MATCHED_TIMING, RepeatSetupTracker
from polar_stage_centers import pre_baseline_period, stage_center_readouts
from reconstruct_pilot_feedback import PACKET_SAMPLES, read_recording


class ControlReplayTest(unittest.TestCase):
    def test_two_breath_traces_match_polar_alone_after_removing_future_input(self):
        replay = ROOT / "docs/replay"
        trials = load_trials(replay, include_setup=True)
        published, labels = released_estimates(replay, trials)
        columns = [labels.index(key) for key in (
            "control_repeat_setup", "control_repeat_setup_gain", "control_projection_matched",
            *MOTION_COLUMNS, "control_repeated_axis", "control_stage_range", "control_stage_cue",
        )]
        recipes = (PRIMARY, "repeat setup 0.03 cue anchors", MATCHED_TIMING,
                   *MOTION_COLUMNS.values(), "repeated axis", "stage range", "stage cue")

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
                for recipe in recipes:
                    if recipe in (*MOTION_COLUMNS.values(), "stage range", "stage cue"):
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
