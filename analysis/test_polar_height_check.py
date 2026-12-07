import json
import unittest

import numpy as np
from polar_height_check import ANCHOR_LABELS, HeightCheck, audit_height_check
from wearer_control_markers import MarkerProtocol


def scenario(check=(0.45, 0.95, 0.45), *, latest_missing=False):
    protocol = MarkerProtocol()
    commands = [(0.01, "block height-check B1")]
    time = np.arange(245) / 10
    levels = np.full(len(time), 1.4)
    for i, (label, level) in enumerate(
        zip(ANCHOR_LABELS, (0.25, 0.75, 0.25, *check), strict=True)
    ):
        start = 1.04 + 3 * i
        end = start + 2
        commands.extend(((start, f"hold {label}"), (end, "end")))
        levels[(time >= start - 0.1) & (time < end + 0.1)] = level
    commands.extend(((22.05, "end"), (23.0, "complete")))
    if latest_missing:
        levels[(time >= 17.4) & (time < 17.7)] = np.nan
    markers = [(t, json.dumps(protocol.accept(t, command))) for t, command in commands]
    return time, levels, markers


def run(method, time, values, marks, *, delivery_delay=0.0):
    state = HeightCheck(method)
    status = []
    current = 0
    for stamp, value in zip(time, values, strict=True):
        while current < len(marks) and marks[current][0] + delivery_delay <= stamp:
            moment, payload = marks[current]
            state.accept(moment, payload, stamp)
            current += 1
        status.append((state.offset, state.sequence))
        state.observe(stamp, value)
    return np.asarray(status)


class HeightCheckTests(unittest.TestCase):
    def test_corrected_output_starts_at_completed_mark_and_remains_unbounded(self):
        time, levels, marks = scenario()
        trace = run("agreeing-cycle", time, levels, marks, delivery_delay=0.06)
        change = marks[-3][0]
        self.assertTrue(np.all(trace[time < change + 0.06, 0] == 0))
        selected = (time > 19) & (time < 22)
        np.testing.assert_allclose(trace[selected, 0], -0.2)
        self.assertAlmostEqual(np.ptp(levels[selected] + trace[selected, 0]), 0.0)
        self.assertGreater(float(np.min(levels[selected] + trace[selected, 0])), 1.0)
        self.assertTrue(np.all(trace[time > 22.3, 0] == 0))
        scored = audit_height_check(
            "agreeing-cycle", time, levels, levels + trace[:, 0], marks, trace
        )
        self.assertGreater(scored["corrected_ticks"], 0)
        altered = trace.copy()
        altered[time == 20.0, 0] = 0
        with self.assertRaisesRegex(ValueError, "recorded height check"):
            audit_height_check(
                "agreeing-cycle", time, levels, levels + altered[:, 0], marks, altered
            )

    def test_change_in_depth_or_missing_input_cannot_commit_the_guarded_offset(self):
        time, levels, marks = scenario(check=(0.45, 1.13, 0.45))
        self.assertTrue(np.all(run("agreeing-cycle", time, levels, marks)[:, 0] == 0))
        self.assertAlmostEqual(run("whole-cycle", time, levels, marks)[200, 0], -0.29)
        time, levels, marks = scenario(latest_missing=True)
        self.assertTrue(np.all(run("whole-cycle", time, levels, marks)[:, 0] == 0))

    def test_out_of_order_or_future_marks_rejected(self):
        _, _, marks = scenario()
        state = HeightCheck("whole-cycle")
        with self.assertRaisesRegex(ValueError, "marker sequence"):
            state.accept(*marks[1], marks[1][0])
        with self.assertRaisesRegex(ValueError, "future mark"):
            state.accept(*marks[0], 0.0)


if __name__ == "__main__":
    unittest.main()
