"""Apply a Polar-only height offset after a complete marked check."""

import json
from collections import deque

import numpy as np
from polar_rest_adjustment import cycle_height_adjustment

HEIGHT_CHECK_CONDITION = "height-check"
ANCHOR_LABELS = tuple(
    f"{level}-{stage}"
    for stage in ("setup", "check")
    for level in ("low-first", "high", "low-last")
)
HEIGHT_CHECK_METHODS = ("whole-cycle", "agreeing-cycle")
HEIGHT_TRACE_TYPE = "PolarHeightCheck"
HEIGHT_TRACE_LABELS = ("height_offset", "marker_sequence")
CAPTURE_S = 1.0
MAX_CAPTURE_GAP_S = 0.15
AGREEMENT_SPANS = 0.10
CLOCK_EPS = 1e-9


def capture_level(rows, end, max_gap=MAX_CAPTURE_GAP_S):
    """Score only native Polar samples in the final second of an operator mark."""
    data = np.asarray(rows, dtype=float).reshape(-1, 2)
    if not len(data):
        return None
    start = end - CAPTURE_S
    stamps = data[:, 0]
    left = np.searchsorted(stamps, start)
    right = np.searchsorted(stamps, end)
    previous = np.searchsorted(stamps, start, side="right") - 1
    if previous < 0 or right - left < 2:
        return None
    coverage = data[previous:right]
    if (
        not np.isfinite(coverage).all()
        or np.max(np.diff(np.r_[coverage[:, 0], end])) > max_gap + CLOCK_EPS
    ):
        return None
    return float(np.median(data[left:right, 1]))


class HeightCheck:
    """Consume only received operator marks and keep a fixed offset until the block closes."""

    def __init__(self, method):
        # The marker CLI also imports the tracker. Use the same marker semantics
        # here without introducing a module import cycle.
        from wearer_control_markers import MarkerProtocol

        if method not in HEIGHT_CHECK_METHODS:
            raise ValueError(f"Unknown Polar height check {method}")
        self.method = method
        self.protocol = MarkerProtocol()
        self.recent = deque()
        self.captures = []
        self.finished = False
        self.offset = 0.0

    @property
    def sequence(self):
        return self.protocol.sequence

    def observe(self, stamp, base):
        self.recent.append((stamp, np.nan if base is None else base))
        while self.recent[0][0] < stamp - 5.0:
            self.recent.popleft()

    def accept(self, stamp, payload, available_at):
        event = json.loads(payload)
        if event["sequence"] != self.sequence + 1:
            raise ValueError("Unexpected height check marker sequence")
        if stamp > available_at + CLOCK_EPS:
            raise ValueError("A future mark cannot change Polar feedback")
        old_block, old_opportunity = self.protocol.block, self.protocol.opportunity
        self.protocol.accept(stamp, event["command"])
        if self.protocol.block is not old_block:
            self.captures.clear()
            self.finished = False
            self.offset = 0.0
        elif (
            old_block is not None
            and old_block["condition"] == HEIGHT_CHECK_CONDITION
            and old_opportunity is not None
            and self.protocol.opportunity is None
            and not self.finished
        ):
            expected = ANCHOR_LABELS[len(self.captures)]
            value = capture_level(self.recent, stamp)
            if (
                old_opportunity["kind"] != "hold"
                or old_opportunity["label"] != expected
                or old_opportunity["start_mark_s"] > stamp - CAPTURE_S
                or value is None
            ):
                self.finished = True
                return
            self.captures.append(value)
            if len(self.captures) == len(ANCHOR_LABELS):
                self.finished = True
                midpoint, agrees = cycle_height_adjustment(
                    self.captures[:3], self.captures[3:], AGREEMENT_SPANS
                )
                if self.method == "whole-cycle" or agrees:
                    self.offset = midpoint


def audit_height_check(method, times, base, emitted, markers, trace):
    """Reconstruct each emitted offset from the native marks available at that tick."""
    state = HeightCheck(method)
    current = 0
    for stamp, raw, shown, (offset, marker_count) in zip(
        times, base, emitted, trace, strict=True
    ):
        if (
            not np.isfinite(marker_count)
            or not current <= marker_count <= len(markers)
            or marker_count % 1
        ):
            raise ValueError("Invalid recorded height check marker count")
        for marker_stamp, payload in markers[current : int(marker_count)]:
            state.accept(marker_stamp, payload, stamp)
        current = int(marker_count)
        expected = raw + state.offset
        if offset != state.offset or not (
            shown == expected or np.isnan([shown, expected]).all()
        ):
            raise ValueError(
                "The recorded height check disagrees with the verified mark replay"
            )
        state.observe(stamp, raw)
    return {
        "method": method,
        "verified_ticks": len(times),
        "corrected_ticks": int(
            np.count_nonzero((trace[:, 0] != 0) & np.isfinite(emitted))
        ),
        "last_marker_sequence": current,
    }
