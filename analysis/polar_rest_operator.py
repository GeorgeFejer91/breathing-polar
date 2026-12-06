"""Operator-initiated ten-second Polar rest captures during continuous live tracking."""

import json
import os
import sys
import threading
from queue import Empty, SimpleQueue

import numpy as np
from polar_rest_adjustment import REST_SECONDS


def listen_for_rests(clock):
    """Read newline-terminated 'rest' commands without blocking the inference clock."""
    commands = SimpleQueue()
    # A private, unbuffered descriptor lets an operator leave stdin open when a
    # duration-limited session ends, without locking Python's buffered stdin.
    source = os.fdopen(os.dup(sys.stdin.fileno()), "rb", buffering=0)

    def listen():
        with source:
            for line in source:
                if line.strip().lower() == b"rest":
                    commands.put(clock())

    threading.Thread(target=listen, name="polar-rest-commands", daemon=True).start()
    return commands


class OperatorRests:
    """Apply and flush explicit mark transitions at the recorded inference tick."""

    def __init__(self, adjustment, commands, log, *, pose=None):
        self.adjustment = adjustment
        self.commands = commands
        self.log = log
        self.start = None
        self.ticks = []
        self.levels = []
        self.requested = None
        self.pose = pose
        self.sideways = []
        self.tracking_started = False

    def _record(self, event, now, **fields):
        row = {"event": event, "inference_lsl_s": now, "start_s": self.start, **fields}
        self.log.write(json.dumps(row, allow_nan=False) + "\n")
        self.log.flush()

    def step(self, parent, now, *, sideways=None):
        if self.pose is not None and not self.tracking_started:
            self._record("pose_tracking_started", now)
            self.tracking_started = True
        # A command arriving between clock sampling and this poll belongs to
        # the next tick. Multiple presses during one capture do not queue resets.
        if self.requested is None:
            try:
                self.requested = self.commands.get_nowait()
            except Empty:
                pass
        while self.requested is not None and self.requested <= now:
            if self.start is None:
                self.adjustment.begin_rest(now)
                self.start = now
                self._record("started", now, requested_lsl_s=self.requested)
                print(
                    "Rest mark started. Breathe comfortably for ten seconds.",
                    flush=True,
                )
            else:
                print("A rest mark is already in progress.", flush=True)
            try:
                self.requested = self.commands.get_nowait()
            except Empty:
                self.requested = None
        if self.start is not None:
            if now < self.start + REST_SECONDS:
                self.ticks.append(now)
                if self.pose is not None:
                    self.sideways.append(sideways)
                missing_sideways = self.pose is not None and (
                    sideways is None or not np.isfinite(sideways)
                )
                self.levels.append(np.nan if missing_sideways else parent)
            else:
                try:
                    self.adjustment.finish_rest(self.ticks, self.levels, now)
                except ValueError as exc:
                    self._record("rejected", now, reason=str(exc))
                    print(
                        f"Rest mark rejected. {exc}. Type rest and press Enter to retry.",
                        flush=True,
                    )
                else:
                    recent = self.adjustment.parameters()["recent_rest"]
                    details = {}
                    if self.pose is not None:
                        anchor = float(np.median(self.sideways))
                        self.pose.reset(anchor)
                        details["sideways_median"] = anchor
                    self._record("applied", now, rest=recent, **details)
                    print(
                        f"Rest adjustment applied. Recent level {recent['median']:.3f}.",
                        flush=True,
                    )
                self.start = None
                self.ticks.clear()
                self.levels.clear()
                self.sideways.clear()
        return self.adjustment.levels(parent, now)
