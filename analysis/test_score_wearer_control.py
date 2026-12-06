import copy
import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from polar_control_display import DisplayScale
from polar_voluntary_tracker import PACKET_HOLD_LEVELS
from score_wearer_control import cycle_score, observed_at, score, transition, waveform


def stream(time, signal, clipped=None):
    flags = np.zeros(len(time)) if clipped is None else clipped
    return np.column_stack((time, signal, flags))


def changing_pace_samples():
    def breathing(time, troughs):
        cycle = np.interp(time, troughs, np.arange(len(troughs)))
        return 0.5 - 0.4 * np.cos(2 * np.pi * cycle)

    troughs = [0, 6, 12, 16, 24, 30, 36, 42, 48]
    reference, polar, display = (np.arange(48 * hz + 1) / hz for hz in (50, 25, 20))
    return {
        "vernier": stream(reference, breathing(reference, troughs)),
        "polar": stream(polar + 0.12, breathing(polar, troughs)),
        "display": stream(display, breathing(display, np.arange(0, 49, 6))),
    }


def paired_box_samples():
    time = np.arange(410) / 10
    blocks, reference = [], np.full(len(time), 0.5)
    for cue, request, low, high in (
        (2, "larger", -0.3, 1.4),
        (23, "smaller", 0.15, 0.85),
    ):
        cycle = (time >= cue) & (time <= cue + 16)
        reference[cycle] = np.interp(
            time[cycle] - cue, [0, 4, 8, 12, 16], [low, high, high, low, low]
        )
        blocks.append(
            {
                "name": f"Box {request}",
                "condition": "seated-first-fit",
                "start_s": cue - 1,
                "end_s": cue + 17,
                "box_depth": {"pair_id": "A", "requested_depth": request, "cue_s": cue},
                "events": [
                    {
                        "kind": "hold",
                        "label": label,
                        "start_s": cue + offset,
                        "end_s": cue + offset + 4,
                        "airflow_verified": True,
                    }
                    for label, offset in (("high", 4), ("low", 12))
                ],
            }
        )
    display = np.clip(reference, 0, 1)
    samples = {
        "vernier": stream(time, reference),
        "polar": stream(time, reference),
        "display": stream(time, display, reference != display),
    }
    return samples, blocks


class WearerControlTest(unittest.TestCase):
    def test_waveform_agreement_and_complete_turns_detect_a_height_offset(self):
        time = np.arange(401) / 10
        reference = 0.5 - 0.4 * np.cos(2 * np.pi * time / 5)
        samples = {
            "vernier": stream(time, reference),
            "polar": stream(time, reference + 0.25),
            "display": stream(time, reference),
        }
        block = {
            "name": "cycles",
            "condition": "synthetic",
            "start_s": 0,
            "end_s": 40,
            "score_cycles": True,
        }
        report = score(samples, [block], settle=0.5, max_age=0.2, min_excursion=0.1)[
            "blocks"
        ][0]["waveforms"]
        polar, display = report["polar"], report["display"]
        self.assertAlmostEqual(polar["signed_r"], 1)
        self.assertAlmostEqual(polar["cycle_scoring"]["phase_locking"], 1)
        self.assertAlmostEqual(polar["level_bias"], 0.25)
        self.assertLess(polar["ccc"], 0.75)
        self.assertAlmostEqual(display["ccc"], 1)
        depth = polar["cycle_depth"]
        self.assertAlmostEqual(depth["median_rise_gain"], 1)
        self.assertAlmostEqual(depth["median_fall_gain"], 1)
        for key in ("peak_levels", "trough_levels"):
            self.assertAlmostEqual(depth[key]["mean_signed_error"], 0.25)
            self.assertAlmostEqual(depth[key]["mean_absolute_error"], 0.25)
        self.assertEqual(
            depth["peak_levels"]["matched_turns"], depth["complete_cycles"]
        )
        self.assertEqual(
            depth["trough_levels"]["matched_turns"], depth["complete_cycles"] + 1
        )

    def test_sensor_calibration_uses_shared_vernier_ticks_and_complete_breaths(self):
        samples = changing_pace_samples()
        for label in PACKET_HOLD_LEVELS:
            samples[label] = samples["polar"].copy()
        raw_name = "rotor_without_sensor_calibration"
        raw = samples["polar"].copy()
        raw[:, 1] = 0.5 + 0.5 * (raw[:, 1] - 0.5)
        raw[(raw[:, 0] > 15) & (raw[:, 0] < 17), 1] = np.nan
        samples[raw_name] = raw
        block = {
            "name": "free",
            "condition": "seated",
            "start_s": 0,
            "end_s": 48,
            "score_cycles": True,
        }
        result = score(samples, [block], settle=0.25, max_age=0.25, min_excursion=0.1)[
            "blocks"
        ][0]
        matched = result["common_rotor_waveforms"]
        calibrated, uncorrected = matched["polar"], matched[raw_name]
        self.assertEqual(calibrated["matched_samples"], uncorrected["matched_samples"])
        self.assertLess(
            calibrated["matched_samples"],
            result["waveforms"]["polar"]["matched_samples"],
        )
        self.assertGreater(calibrated["cycle_depth"]["complete_cycles"], 0)
        self.assertEqual(
            calibrated["cycle_depth"]["complete_cycles"],
            uncorrected["cycle_depth"]["complete_cycles"],
        )
        self.assertAlmostEqual(
            uncorrected["cycle_depth"]["median_rise_gain"],
            0.5 * calibrated["cycle_depth"]["median_rise_gain"],
        )

    def test_native_pace_changes_distinguish_same_median_bpm(self):
        samples = changing_pace_samples()
        block = {
            "name": "free",
            "condition": "seated",
            "start_s": 0,
            "end_s": 48,
            "score_cycles": True,
        }
        scores = score(samples, [block], settle=0.25, max_age=0.25, min_excursion=0.1)[
            "blocks"
        ][0]["waveforms"]
        polar = scores["polar"]["cycle_scoring"]
        display = scores["display"]["cycle_scoring"]
        self.assertAlmostEqual(polar["reference_median_bpm"], 10)
        self.assertAlmostEqual(display["estimated_median_bpm"], 10)
        confirmed = polar["pace_changes"]
        fixed = display["pace_changes"]
        self.assertEqual((confirmed["eligible"], confirmed["recovered"]), (3, 3))
        self.assertEqual((fixed["eligible"], fixed["recovered"]), (3, 0))
        self.assertEqual(
            [row["direction"] for row in confirmed["changes"]],
            ["faster", "slower", "faster"],
        )
        np.testing.assert_allclose(
            [row["output_period_change_s"] for row in confirmed["changes"]], [-2, 4, -2]
        )
        np.testing.assert_allclose(
            [row["change_turn_delay_s"] for row in confirmed["changes"]], 0.12
        )

    def test_native_pace_change_reports_false_changes_when_reference_pace_is_steady(
        self,
    ):
        samples = changing_pace_samples()
        time = samples["vernier"][:, 0]
        samples["vernier"][:, 1] = 0.5 - 0.4 * np.cos(2 * np.pi * time / 6)
        phase = np.interp(
            samples["polar"][:, 0] - 0.12,
            [0, 6, 11.3, 18.7, 24, 30, 36, 42, 48],
            np.arange(9),
        )
        samples["polar"][:, 1] = 0.5 - 0.4 * np.cos(2 * np.pi * phase)
        block = {
            "name": "free",
            "condition": "seated",
            "start_s": 0,
            "end_s": 48,
            "score_cycles": True,
        }
        scored = score(samples, [block], settle=0.25, max_age=0.25, min_excursion=0.1)[
            "blocks"
        ][0]
        pace = scored["waveforms"]["polar"]["cycle_scoring"]["pace_changes"]
        self.assertEqual(pace["eligible"], 0)
        self.assertGreaterEqual(pace["unchanged_measurable"], 4)
        self.assertEqual(pace["false_changes"], 2)

    def test_missing_native_frame_keeps_reference_pace_opportunities_in_denominator(
        self,
    ):
        samples = changing_pace_samples()
        logged = samples["polar"]
        index = np.searchsorted(logged[:, 0], 17.311)
        samples["polar"] = np.insert(logged, index, [17.311, np.nan, 0], axis=0)
        block = {
            "name": "free",
            "condition": "seated",
            "start_s": 0,
            "end_s": 48,
            "score_cycles": True,
        }
        score_block = score(
            samples, [block], settle=0.25, max_age=0.25, min_excursion=0.1
        )["blocks"][0]
        pace = score_block["waveforms"]["polar"]["cycle_scoring"]["pace_changes"]
        self.assertEqual((pace["eligible"], pace["recovered"]), (3, 1))
        self.assertEqual(
            [row["outcome"] for row in pace["changes"]],
            ["recovered", "output_unavailable", "output_unavailable"],
        )
        self.assertIsNone(pace["changes"][1]["output_period_change_s"])

    def test_paired_box_depth_compares_the_counterbalanced_attempts_at_the_cue(self):
        samples, blocks = paired_box_samples()
        result = score(samples, blocks, settle=0.25, max_age=0.2, min_excursion=0.1)
        (pair,) = result["paired_box_depth"]
        self.assertEqual(pair["pair_id"], "A")
        self.assertEqual(pair["first_requested_depth"], "larger")
        self.assertEqual(pair["status"], "scored")
        self.assertEqual(pair["matched_waveforms"]["polar"]["matched_samples"], 160)
        self.assertAlmostEqual(pair["matched_waveforms"]["polar"]["signed_r"], 1)
        self.assertAlmostEqual(pair["held_depth"]["vernier"]["extra_excursion"], 1)
        self.assertAlmostEqual(pair["held_depth"]["vernier"]["high_change"], 0.55)
        self.assertAlmostEqual(pair["held_depth"]["vernier"]["low_change"], -0.45)
        self.assertAlmostEqual(pair["held_depth"]["polar"]["signed_gain"], 1)
        self.assertAlmostEqual(pair["held_depth"]["display"]["signed_gain"], 0.3)
        self.assertAlmostEqual(
            pair["held_depth"]["display"]["high_signed_gain"], 0.15 / 0.55
        )
        self.assertAlmostEqual(
            pair["held_depth"]["display"]["low_signed_gain"], 0.15 / 0.45
        )

    def test_paired_waveform_does_not_count_delayed_exhale_cue_as_extra_depth(self):
        time = np.arange(441) / 10
        belt, dot = np.full(len(time), 0.2), np.full(len(time), 0.2)
        blocks = []
        names = ("inhale", "high", "exhale", "low", "rest")
        for cue, request, depth, offsets in (
            (2, "larger", 1.0, [0, 4, 9, 13, 17]),
            (23, "smaller", 0.6, [0, 4, 8, 12, 16]),
        ):
            stamps = cue + np.array(offsets)
            active = (time >= cue) & (time < stamps[-1])
            breath = np.interp(time[active], stamps, [0, 1, 1, 0, 0])
            belt[active] = 0.2 + depth * breath
            dot[active] = (
                0.2 + 0.6 * breath
            )  # The display reaches the same levels in both attempts.
            blocks.append(
                {
                    "name": f"Box {request}",
                    "condition": "synthetic",
                    "start_s": cue,
                    "end_s": stamps[-1] + 1,
                    "box_depth": {
                        "pair_id": "A",
                        "requested_depth": request,
                        "cue_s": cue,
                        "phase_times_s": dict(zip(names, stamps, strict=True)),
                    },
                }
            )
        samples = {
            "vernier": stream(time, belt),
            "polar": stream(time, belt),
            "display": stream(time, dot),
        }

        def result(blocks):
            return score(samples, blocks, settle=0.25, max_age=0.2, min_excursion=0.1)[
                "paired_box_depth"
            ][0]

        measured = result(blocks)
        self.assertEqual(measured["cue_alignment"], "observed_phase_cues")
        self.assertEqual(measured["comparison_ticks"], 160)
        self.assertEqual(
            measured["common_phase_seconds"], dict.fromkeys(names[:-1], 4.0)
        )
        self.assertAlmostEqual(measured["matched_waveforms"]["polar"]["signed_r"], 1)
        self.assertIsNone(measured["matched_waveforms"]["display"]["signed_r"])
        legacy = copy.deepcopy(blocks)
        legacy[0]["box_depth"].pop("phase_times_s")
        self.assertEqual(
            result(legacy)["status"], "phase_cues_missing_from_one_attempt"
        )
        legacy[1]["box_depth"].pop("phase_times_s")
        elapsed_only = result(legacy)
        self.assertEqual(elapsed_only["cue_alignment"], "elapsed_from_first_cue")
        self.assertGreater(
            elapsed_only["matched_waveforms"]["display"]["signed_r"], 0.4
        )

    def test_paired_box_reports_missing_attempts_reference_and_output(self):
        samples, blocks = paired_box_samples()

        def result(blocks):
            return score(samples, blocks, settle=0.25, max_age=0.2, min_excursion=0.1)[
                "paired_box_depth"
            ][0]

        self.assertEqual(result(blocks[:1])["status"], "attempt_missing")
        mismatch = copy.deepcopy(blocks)
        mismatch[1]["condition"] = "seated-refit"
        self.assertEqual(result(mismatch)["status"], "condition_changed")
        mismatch[1]["condition"] = blocks[0]["condition"]
        mismatch[1]["end_s"] = 38.1
        mismatch[1]["events"] = []
        self.assertEqual(result(mismatch)["status"], "incomplete_box_window")

        reversed_requests = copy.deepcopy(blocks)
        for block, request in zip(
            reversed_requests, ("smaller", "larger"), strict=True
        ):
            block["box_depth"]["requested_depth"] = request
        reverse = result(reversed_requests)["held_depth"]
        self.assertEqual(reverse["vernier"]["status"], "larger_request_reversed")
        self.assertIsNone(reverse["display"]["signed_gain"])

        unverified = copy.deepcopy(blocks)
        unverified[0]["events"][0]["airflow_verified"] = False
        no_reference = result(unverified)["held_depth"]
        self.assertEqual(
            no_reference["vernier"]["status"], "reference_holds_unavailable"
        )
        self.assertEqual(no_reference["polar"]["status"], "reference_holds_unavailable")
        self.assertIsNone(no_reference["polar"]["signed_gain"])

        samples["display"][72, 1] = np.nan
        missing_display = result(blocks)
        self.assertEqual(
            missing_display["held_depth"]["display"]["status"],
            "output_holds_unavailable",
        )
        self.assertIsNone(missing_display["held_depth"]["display"]["signed_gain"])
        self.assertLess(missing_display["matched_waveforms"]["display"]["coverage"], 1)

    def test_scoring_uses_actual_emissions_and_drops_stale_or_blank_levels(self):
        samples = stream([0.11, 0.21, 0.3, 0.5], [0.2, 0.6, np.nan, 0.9])
        time = np.array([0.0, 0.10, 0.20, 0.29, 0.31, 0.45, 0.5, 0.7])
        observed = observed_at(samples, time, 0.10)
        np.testing.assert_equal(
            observed, [np.nan, np.nan, 0.2, 0.6, np.nan, np.nan, 0.9, np.nan]
        )

    def test_perfect_correlation_can_coexist_with_half_the_control(self):
        time = np.arange(41) / 10
        reference = 0.15 + 0.2 * time
        scaled = 0.5 + 0.5 * (reference - 0.5)
        self.assertAlmostEqual(waveform(reference, scaled)["signed_r"], 1)
        measured = transition(time, reference, scaled, 0.1)
        self.assertAlmostEqual(measured["control_gain"], 0.5)
        self.assertAlmostEqual(measured["arrival_delay_s"], 1)
        self.assertEqual(
            transition(time, reference, -scaled, 0.1)["outcome"], "reversed"
        )
        self.assertEqual(
            transition(time, reference, np.zeros(len(time)), 0.1)["outcome"], "missed"
        )

    def test_release_timing_uses_native_frames_and_rejects_an_invisible_output_gap(
        self,
    ):
        def breath(time):
            return 1 - np.clip((time - 4.0) / 2, 0, 1)

        time = np.arange(81) / 10
        frame_time = np.arange(401) / 50
        frames = breath(frame_time - 0.06)
        samples = {
            "vernier": stream(time, breath(time)),
            "polar": stream(frame_time, breath(frame_time - 0.02)),
            "display": stream(frame_time, frames),
        }
        hold = {
            "kind": "hold",
            "label": "high",
            "start_s": 0,
            "end_s": 4,
            "airflow_verified": True,
        }
        release = {
            "kind": "transition",
            "label": "exhale",
            "start_s": 4,
            "end_s": 6,
            "after_hold": True,
        }
        block = {
            "name": "hold and release",
            "condition": "synthetic",
            "start_s": 0,
            "end_s": 8,
            "events": [release, hold],
        }

        def release_result():
            result = score(
                samples, [block], settle=0.25, max_age=0.20, min_excursion=0.1
            )
            return result["blocks"][0]["events"][0]

        confirmed = release_result()
        self.assertEqual(confirmed["hold_release"]["status"], "after_verified_hold")
        self.assertEqual(confirmed["hold_release"]["gap_s"], 0)
        display = confirmed["outputs"]["display"]
        self.assertEqual(display["arrival_status"], "measured")
        self.assertAlmostEqual(display["reference_arrival_s"], 4.5)
        self.assertAlmostEqual(display["output_arrival_s"], 4.56)
        self.assertAlmostEqual(display["arrival_delay_s"], 0.06)
        self.assertAlmostEqual(confirmed["outputs"]["polar"]["arrival_delay_s"], 0.02)

        frames[227] = np.nan  # 4.54 s, before the crossing and between Vernier ticks.
        samples["display"] = stream(frame_time, frames)
        blank = release_result()["outputs"]["display"]
        self.assertEqual(blank["matched_samples"], display["matched_samples"])
        self.assertEqual(blank["control_gain"], display["control_gain"])
        self.assertEqual(blank["outcome"], "same_direction")
        self.assertEqual(blank["arrival_status"], "output_discontinuous")
        self.assertIsNone(blank["arrival_delay_s"])
        self.assertAlmostEqual(blank["reference_arrival_s"], 4.5)

        missing_frames = samples["display"].copy()
        missing_frames[300, 1] = np.nan
        samples["display"] = missing_frames
        missing = release_result()["outputs"]["display"]
        self.assertEqual(missing["arrival_status"], "output_unavailable")
        self.assertAlmostEqual(missing["reference_arrival_s"], 4.5)

        hold["airflow_verified"] = False
        self.assertEqual(
            release_result()["hold_release"]["status"], "preceding_hold_unverified"
        )
        hold["airflow_verified"] = True
        hold["end_s"] = 3.5
        block["rejected_opportunities"] = [{"start_mark_s": 3.75}]
        self.assertEqual(
            release_result()["hold_release"]["status"],
            "intervening_rejected_opportunity",
        )

    def test_beyond_setup_distinguishes_a_cap_from_reduced_visual_motion(self):
        time = np.arange(121) / 10
        reference = np.interp(
            time, [0, 2, 4, 8, 10, 12], [0.4, 1.2, 1.6, 0.6, -0.2, -0.6]
        )
        linear = DisplayScale(-0.2, 1.2, 0.2, mapping="clip")
        soft = DisplayScale(
            -0.2, 1.2, 0.2, mapping="compressed", outer_margin_spans=1.5
        )
        block = {
            "name": "outer attempts",
            "condition": "synthetic",
            "start_s": 0.0,
            "end_s": 12.0,
            "events": [
                {"kind": "transition", "label": "rise", "start_s": 2, "end_s": 4},
                {"kind": "transition", "label": "fall", "start_s": 10, "end_s": 12},
            ],
        }

        def result(scale):
            frames = [
                scale.frame(value, tick, tick)
                for value, tick in zip(reference, time, strict=True)
            ]
            samples = {
                "vernier": stream(time, reference),
                "polar": stream(time, reference),
                "display": stream(
                    time,
                    [frame.level for frame in frames],
                    [frame.clipped for frame in frames],
                ),
            }
            return score(samples, [block], settle=0.5, max_age=0.2, min_excursion=0.10)[
                "blocks"
            ][0]

        capped = result(linear)
        compressed = result(soft)
        self.assertGreater(capped["waveforms"]["display"]["signed_r"], 0.9)
        for i, side in enumerate(("high", "low")):
            phase = capped["events"][i]["beyond_setup"]
            self.assertTrue(phase["reference_complete"])
            (change,) = phase["changes"]
            self.assertEqual(change["side"], side)
            self.assertAlmostEqual(change["outputs"]["polar"]["signed_gain"], 1)
            self.assertAlmostEqual(change["outputs"]["display"]["signed_gain"], 0)
            self.assertTrue(
                change["outputs"]["display"]["crossed_anchor_at_reference_extreme"]
            )
            self.assertGreater(change["outputs"]["display"]["logged_clipped_frames"], 0)
            outer_display = compressed["events"][i]["beyond_setup"]["changes"][0][
                "outputs"
            ]["display"]
            self.assertAlmostEqual(outer_display["signed_gain"], 1 / (1 + 0.4 / 1.5))
            self.assertTrue(outer_display["crossed_anchor_at_reference_extreme"])
            self.assertEqual(outer_display["logged_clipped_frames"], 0)

    def test_phase_and_depth_use_native_continuity_even_between_reference_ticks(self):
        def breath(time):
            return 0.5 - 0.4 * np.cos(2 * np.pi * time / 5)

        time = np.arange(401) / 10
        native_time = np.arange(2001) / 50
        reference = breath(time)
        polar = breath(native_time)
        display = polar.copy()
        display[603] = np.nan  # 12.06 s, between the Vernier observations
        samples = {
            "vernier": stream(time, reference),
            "polar": stream(native_time, polar),
            "display": stream(native_time, display),
        }
        block = {
            "name": "cycles",
            "condition": "synthetic",
            "start_s": 0,
            "end_s": 40,
            "score_cycles": True,
        }
        report = score(samples, [block], settle=0.5, max_age=0.2, min_excursion=0.1)[
            "blocks"
        ][0]["waveforms"]
        continuous, with_blank = report["polar"], report["display"]
        self.assertEqual(continuous["matched_samples"], with_blank["matched_samples"])
        self.assertEqual(
            continuous["cycle_scoring"]["reference_cycles"],
            with_blank["cycle_scoring"]["reference_cycles"],
        )
        self.assertLess(
            with_blank["cycle_scoring"]["phase_coverage"],
            continuous["cycle_scoring"]["phase_coverage"],
        )
        self.assertEqual(
            continuous["cycle_depth"]["complete_cycles"]
            - with_blank["cycle_depth"]["complete_cycles"],
            1,
        )
        self.assertAlmostEqual(with_blank["cycle_depth"]["median_rise_gain"], 1)
        self.assertEqual(
            with_blank["cycle_depth"]["peak_levels"]["matched_turns"],
            continuous["cycle_depth"]["peak_levels"]["matched_turns"] - 1,
        )

    def test_release_sample_at_four_seconds_does_not_invalidate_the_hold(self):
        time = np.arange(151) / 10
        values = np.where(time < 5, 1.0, 0.0)
        scored = values.copy()
        scored[50] = np.nan
        samples = {
            "vernier": stream(time, values),
            "polar": stream(time, scored),
            "display": stream(time, scored),
        }
        events = [
            {
                "kind": "hold",
                "label": state,
                "start_s": start,
                "end_s": start + 4,
                "airflow_verified": True,
            }
            for state, start in (("high", 1), ("low", 6))
        ]
        block = {
            "name": "deliberate holds",
            "condition": "synthetic",
            "start_s": 0,
            "end_s": 15,
            "events": events,
        }
        result = score(samples, [block], settle=0.5, max_age=0.2, min_excursion=0.10)[
            "blocks"
        ][0]
        self.assertEqual(
            result["signed_plateau_contrast"]["sources"]["display"]["signed_gain"], 1
        )
        self.assertTrue(
            result["events"][0]["four_second_windows"]["last_second"]["outputs"][
                "display"
            ]["complete"]
        )

    def test_phase_and_pace_cover_only_observed_cycles_and_keep_reference_support(self):
        time = np.arange(700) / 10
        turns = np.interp(time, [0, 35, 70], [0, 4, 12])
        reference = 0.5 + 0.35 * np.cos(2 * np.pi * turns)
        complete = cycle_score(time, reference, reference, 0.1)
        self.assertAlmostEqual(complete["phase_locking"], 1)
        self.assertAlmostEqual(complete["phase_coverage"], 1)
        estimate = reference.copy()
        estimate[270:520] = np.nan
        missing = cycle_score(time, reference, estimate, 0.1)
        self.assertEqual(complete["reference_cycles"], missing["reference_cycles"])
        self.assertLess(missing["phase_coverage"], 0.8)
        self.assertLess(missing["estimated_cycles"], complete["reference_cycles"])
        slow = cycle_score(time[:350], reference[:350], reference[:350], 0.1)
        fast = cycle_score(time[350:], reference[350:], reference[350:], 0.1)
        self.assertGreater(
            fast["estimated_median_bpm"], 1.8 * slow["estimated_median_bpm"]
        )

    def test_cli_measures_overshoot_clipping_and_four_second_plateaus(self):
        time = np.arange(321) / 10
        reference = np.interp(
            time,
            [0, 4, 8, 12, 16, 20, 24, 28, 32],
            [0, 1.2, 1.2, -0.2, -0.2, 0.5, 0.5, 0.5, 0.5],
        )
        displayed = np.clip(reference, 0, 1)
        clipped = reference != displayed
        events = [
            {"kind": "transition", "label": "large", "start_s": 0, "end_s": 4},
            {
                "kind": "hold",
                "label": "high",
                "start_s": 4,
                "end_s": 8,
                "airflow_verified": True,
            },
            {
                "kind": "transition",
                "label": "large",
                "start_s": 8,
                "end_s": 12,
                "after_hold": True,
            },
            {
                "kind": "hold",
                "label": "low",
                "start_s": 12,
                "end_s": 16,
                "airflow_verified": True,
            },
            {"kind": "transition", "label": "small", "start_s": 16, "end_s": 20},
            {
                "kind": "hold",
                "label": "middle",
                "start_s": 20,
                "end_s": 24,
                "airflow_verified": False,
            },
        ]
        blocks = [
            {
                "name": "box",
                "condition": "synthetic",
                "start_s": 0,
                "end_s": 32,
                "events": events,
            }
        ]
        with TemporaryDirectory() as directory:
            log = Path(directory) / "samples.csv"
            annotations = Path(directory) / "annotations.json"
            annotations.write_text(json.dumps({"blocks": blocks}))
            with log.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("time_s", "source", "level", "clipped"))
                for t, r, d, cap in zip(
                    time, reference, displayed, clipped, strict=True
                ):
                    writer.writerows(
                        (
                            (t, "vernier", r, ""),
                            (t, "polar", r, ""),
                            (t, "display", d, int(cap)),
                            (t, "polar_direct", "" if t == 5 else r, ""),
                            (t, "polar_packet_lead", -r, ""),
                        )
                    )
            command = [
                sys.executable,
                str(Path(__file__).with_name("score_wearer_control.py")),
                str(log),
                str(annotations),
            ]
            report = subprocess.run(
                [
                    *command,
                    "--settle-s",
                    "0.5",
                    "--max-age-s",
                    "0.2",
                    "--min-excursion",
                    "0.1",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        block = json.loads(report.stdout)["blocks"][0]
        self.assertEqual(
            block["waveforms"]["display"]["logged_clipped_frames"], int(clipped.sum())
        )
        self.assertGreater(block["waveforms"]["polar"]["logged_samples_above_setup"], 0)
        self.assertGreater(block["waveforms"]["polar"]["logged_samples_below_setup"], 0)
        self.assertAlmostEqual(
            block["events"][0]["outputs"]["polar"]["control_gain"], 1
        )
        self.assertLess(block["events"][0]["outputs"]["display"]["control_gain"], 1)
        self.assertAlmostEqual(
            block["events"][1]["outputs"]["display"]["level_mae"], 0.2
        )
        self.assertAlmostEqual(
            block["events"][3]["outputs"]["polar"]["signed_drift"], 0
        )
        self.assertFalse(block["events"][5]["airflow_verified"])
        self.assertEqual(
            block["waveforms"]["polar"]["depth_order"]["rise"]["ordered_pairs"], 1
        )
        contrast = block["signed_plateau_contrast"]["sources"]
        self.assertAlmostEqual(contrast["vernier"]["high_minus_low"], 1.4)
        self.assertEqual(contrast["polar"]["signed_gain"], 1)
        self.assertAlmostEqual(contrast["display"]["signed_gain"], 1 / 1.4)
        self.assertEqual(contrast["polar_packet_lead"]["signed_gain"], -1)
        self.assertEqual(
            contrast["polar_direct"]["unavailable_reason"], "output_coverage_incomplete"
        )
        self.assertIsNone(contrast["polar_direct"]["signed_gain"])
        self.assertEqual(contrast["polar_direct"]["states"]["high"]["eligible"], 1)
        self.assertEqual(contrast["polar_direct"]["states"]["high"]["complete"], 0)
        self.assertEqual(len(block["signed_plateau_contrast"]["holds"]), 2)

    def test_signed_contrast_weights_each_verified_bout_equally(self):
        time = np.arange(600) / 10
        reference = np.zeros(len(time))
        events = []
        for label, start, duration, level, verified in [
            ("high-3", 40.12, 4.9, 1.3, True),
            ("low-2", 28.83, 5.5, 0.1, True),
            ("high-1", 1.04, 12, 0.5, True),
            ("low-1", 15.18, 8, -0.3, True),
            ("high-2", 23.45, 4.3, 0.9, True),
            ("high-4", 49.12, 4.3, 6, False),
            ("low-3", 54.21, 3.9, -6, True),
        ]:
            reference[(time >= start) & (time <= start + duration)] = level
            reference[(time > start + 4) & (time <= start + duration)] = 9
            events.append(
                {
                    "kind": "hold",
                    "label": label,
                    "start_s": start,
                    "end_s": start + duration,
                    "airflow_verified": verified,
                }
            )
        samples = {s: stream(time, reference) for s in ("vernier", "polar", "display")}
        block = {
            "name": "mixed",
            "condition": "synthetic",
            "start_s": 0,
            "end_s": 59,
            "events": events,
        }
        result = score(samples, [block], settle=0.6, max_age=0.2, min_excursion=0.1)[
            "blocks"
        ][0]["signed_plateau_contrast"]
        ref = result["sources"]["vernier"]
        self.assertAlmostEqual(ref["high_minus_low"], 1)
        self.assertEqual(ref["states"]["high"]["annotated"], 4)
        self.assertEqual(ref["states"]["high"]["eligible"], 3)
        self.assertEqual(ref["states"]["low"]["eligible"], 2)
        self.assertEqual(ref["states"]["low"]["median_motion_range"], 0)
        self.assertAlmostEqual(result["holds"][0]["window_start_s"], 40.72)
        self.assertAlmostEqual(result["holds"][0]["window_end_s"], 44.12)
        self.assertEqual(
            [x["status"] for x in result["holds"][-2:]],
            ["airflow_unverified", "shorter_than_four_seconds"],
        )

    def test_signed_contrast_retains_failure_reasons_and_measured_reversals(self):
        time = np.arange(151) / 10
        values = np.where(time < 7, 1.0, 0.0)
        events = [
            {
                "kind": "hold",
                "label": s,
                "start_s": a,
                "end_s": a + 4,
                "airflow_verified": True,
            }
            for s, a in (("high", 1), ("low", 9))
        ]
        block = {
            "name": "box",
            "condition": "synthetic",
            "start_s": 0,
            "end_s": 15,
            "events": events,
        }

        def result(ref, polar=None, settle=0.5, exc=0.1):
            samples = {
                "vernier": ref,
                "display": stream(time, values),
                "polar": stream(time, values) if polar is None else polar,
            }
            return score(
                samples, [block], settle=settle, max_age=0.2, min_excursion=exc
            )["blocks"][0]["signed_plateau_contrast"]["sources"]

        for reference, reason in (
            (-values, "reference_separation_reversed"),
            (0.02 * values, "reference_separation_below_minimum"),
            (values * 0, "reference_separation_below_minimum"),
        ):
            outcome = result(
                stream(time, reference), exc=1e-12 if not np.any(reference) else 0.1
            )
            self.assertEqual(outcome["polar"]["unavailable_reason"], reason)
            self.assertIsNone(outcome["polar"]["signed_gain"])
            self.assertEqual(outcome["polar"]["high_minus_low"], 1)
        ref = stream(time, values)
        gap = result(ref[(time < 2) | (time > 2.7)])
        self.assertEqual(
            gap["polar"]["unavailable_reason"], "reference_coverage_incomplete"
        )
        # A blank emission and recovery between two consecutive Vernier ticks.
        between = np.vstack((ref, stream([2.02, 2.06], [np.nan, 1.0])))
        between = between[np.argsort(between[:, 0])]
        no_bridge = result(ref, between)
        self.assertEqual(
            no_bridge["polar"]["unavailable_reason"], "output_coverage_incomplete"
        )
        self.assertEqual(no_bridge["display"]["signed_gain"], 1)
        self.assertEqual(
            result(ref, settle=4)["polar"]["unavailable_reason"],
            "settling_consumes_four_seconds",
        )
        events[1].update(start_s=4, end_s=8)
        self.assertEqual(
            result(ref)["polar"]["unavailable_reason"], "overlapping_hold_windows"
        )
        events[1]["airflow_verified"] = False
        self.assertEqual(
            result(ref)["polar"]["unavailable_reason"], "missing_eligible_state"
        )

    def test_missing_output_during_hold_reduces_coverage(self):
        time = np.arange(41) / 10
        signal = np.full(len(time), 0.8)
        samples = {
            "vernier": stream(time, signal),
            "polar": stream(time[:10], signal[:10]),
            "display": np.empty((0, 3)),
        }
        blocks = [
            {
                "name": "hold",
                "condition": "test",
                "start_s": 0,
                "end_s": 4,
                "events": [
                    {
                        "kind": "hold",
                        "label": "high",
                        "start_s": 0,
                        "end_s": 4,
                        "airflow_verified": False,
                    }
                ],
            }
        ]
        event = score(samples, blocks, settle=0.5, max_age=0.2, min_excursion=0.1)[
            "blocks"
        ][0]["events"][0]
        self.assertLess(event["outputs"]["polar"]["coverage"], 0.25)
        self.assertNotIn("signed_drift", event["outputs"]["polar"])
        self.assertEqual(event["outputs"]["display"]["coverage"], 0)

    def test_four_second_hold_reports_entry_and_retention_on_the_original_clock(self):
        time = np.arange(71) / 10
        reference = np.where((time >= 1) & (time < 5), 1.2, 0)
        polar = np.where((time >= 1) & (time < 2), 0.8, reference)
        displayed = np.clip(polar, -1, 1)
        display = stream(time, displayed, displayed != polar)
        # A dropped frame and recovery both fall between Vernier observations.
        display = np.concatenate((display, stream([4.02, 4.06], [np.nan, 1], [0, 1])))
        display = display[np.argsort(display[:, 0])]
        samples = {
            "vernier": stream(time, reference),
            "polar": stream(time, polar),
            "display": display,
        }
        block = {
            "name": "box",
            "condition": "synthetic",
            "start_s": 0,
            "end_s": 7,
            "events": [
                {
                    "kind": "hold",
                    "label": "high",
                    "start_s": 1,
                    "end_s": 5,
                    "airflow_verified": True,
                }
            ],
        }
        event = score(samples, [block], settle=0.8, max_age=0.25, min_excursion=0.1)[
            "blocks"
        ][0]["events"][0]
        first = event["four_second_windows"]["first_second"]
        last = event["four_second_windows"]["last_second"]
        self.assertEqual((first["start_s"], first["end_s"]), (1, 2))
        self.assertEqual((last["start_s"], last["end_s"]), (4, 5))
        self.assertAlmostEqual(first["outputs"]["polar"]["absolute_error_p95"], 0.4)
        self.assertAlmostEqual(last["outputs"]["polar"]["absolute_error_p95"], 0)
        self.assertTrue(last["reference_complete"])
        self.assertEqual(last["reference_samples"], 10)
        self.assertEqual(last["outputs"]["display"]["coverage"], 1)
        self.assertFalse(last["outputs"]["display"]["complete"])
        self.assertIsNone(last["outputs"]["display"]["absolute_error_p95"])
        self.assertEqual(last["outputs"]["display"]["logged_clipped_frames"], 11)
