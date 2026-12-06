"""Causal sideways-step confirmation shared by H10 replay and streaming."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from polar_repeat_setup import HZ, unit

POSE_STEP_MODE = "pose_step"
POSE_MIDPOINT_MODE = "pose_step_midpoint"
POSE_STEP_MODES = (POSE_STEP_MODE, POSE_MIDPOINT_MODE)
POSE_STEP_LEVEL = "polar_pose_step_half"
POSE_STEP_SIDE = "polar_pose_step_sideways"
POSE_MIDPOINT_LEVEL = "polar_pose_step_midpoint"
POSE_MIDPOINT_COLUMN = "control_pose_step_midpoint"
POSE_STEP_MODEL = "confirmed-sideways-half-v1"
WINDOW = 8
TRANSITION = 3
REFRACTORY = 2 * WINDOW
HISTORY_LENGTH = 2 * WINDOW + TRANSITION
PATH_NOISE_FLOOR = 0.06
HALF_STEP_THRESHOLD = 0.90
MAX_TICK_GAP_S = 1.5 / HZ
TIME_TOLERANCE_S = 1e-8


def pose_midpoint_setup(parent, first_rest, gain):
    """Freeze a height-only shift from the completed two-breath Polar gain setup."""
    data = np.asarray(parent, dtype=float)
    if (
        data.shape != (20 * HZ,)
        or not np.isfinite(data).all()
        or not np.isfinite([first_rest, gain]).all()
        or gain <= 0
    ):
        raise ValueError("Expected complete Polar midpoint setup and positive gain")
    values = first_rest + gain * (data - first_rest)
    edges = np.quantile(values, (0.10, 0.90))
    return {"p10_p90": edges.tolist(), "shift": float(0.5 - edges.mean())}


def fit_sideways_coupling(height, side):
    """Learn a bounded height-per-sideways coefficient from completed Polar rest."""
    data = np.column_stack((height, side))
    count = len(data) // (30 * HZ)
    if not count:
        raise ValueError("A full 30-second Polar rest group is required")
    grouped = data[: count * 30 * HZ].reshape(count, 30, HZ, 2)
    centered = []
    for group in grouped:
        seconds = group[np.isfinite(group).all(axis=(1, 2))].mean(axis=1)
        if len(seconds) >= 5:
            centered.append((seconds - seconds.mean(axis=0)) / np.sqrt(len(seconds)))
    if not centered:
        raise ValueError(
            "Polar rest has too few complete seconds to fit sideways coupling"
        )
    design = np.concatenate(centered)
    signal, aux = design[:, 0], design[:, 1:]
    scatter = aux.T @ aux
    regularizer = 0.1 * np.mean(np.diag(scatter))
    weight = np.linalg.lstsq(
        scatter + regularizer * np.eye(1), aux.T @ signal, rcond=1e-8
    )[0]
    return float((weight / max(1.0, np.linalg.norm(weight) / 3.0))[0])


def step_candidates(history, minimum, primary=None, coupling=None, path_fraction=None):
    pre, post = history[:, :WINDOW], history[:, -WINDOW:]
    valid = np.isfinite(history).all(axis=1)
    older, newer = np.median(pre, axis=1), np.median(post, axis=1)
    jump = np.abs(newer - older)
    spread = np.maximum(np.ptp(pre, axis=1), np.ptp(post, axis=1))
    eligible = valid & (jump >= minimum) & (spread <= 0.45 * jump)
    if primary is not None:
        height_before = np.median(primary[:, :WINDOW], axis=1)
        height_jump = np.median(primary[:, -WINDOW:], axis=1) - height_before
        predicted = coupling * (newer - older)
        ratio = np.divide(
            height_jump,
            predicted,
            out=np.zeros_like(predicted),
            where=np.abs(predicted) > 1e-8,
        )
        eligible &= np.isfinite(primary).all(axis=1) & (ratio >= 0.5) & (ratio <= 1.5)
        if path_fraction is not None:
            path_gain = np.divide(
                height_jump,
                newer - older,
                out=np.zeros_like(height_jump),
                where=jump > 1e-8,
            )
            predicted_path = path_gain[:, None] * (history - older[:, None])
            residual = np.max(
                abs(primary - height_before[:, None] - predicted_path), axis=1
            )
            eligible &= residual <= np.maximum(
                PATH_NOISE_FLOOR, path_fraction * abs(height_jump)
            )
    return eligible, newer


def pose_steps(
    side, original, minimum, *, height=None, coupling=None, path_fraction=None
):
    """Track a piecewise constant lateral pose using two completed stable windows."""
    hold = original
    change_ticks = []
    estimates = np.full(len(side), original, dtype=float)
    if len(side) < HISTORY_LENGTH:
        return estimates, change_ticks
    windows = np.lib.stride_tricks.sliding_window_view
    primary = windows(height, HISTORY_LENGTH) if height is not None else None
    eligible, newer = step_candidates(
        windows(side, HISTORY_LENGTH), minimum, primary, coupling, path_fraction
    )
    last = -REFRACTORY
    for local in np.flatnonzero(eligible):
        tick = int(HISTORY_LENGTH - 1 + local)
        if tick - last < REFRACTORY or abs(newer[local] - hold) < minimum:
            continue
        hold = newer[local]
        estimates[tick:] = hold
        change_ticks.append(tick)
        last = tick
    return estimates, change_ticks


class ConfirmedPoseStep:
    """Apply the replay's half correction with bounded memory on a 10 Hz clock."""

    def __init__(self, *, coupling):
        if not np.isfinite(coupling):
            raise ValueError("A finite Polar sideways coupling is required")
        self.coupling = coupling
        self.history = deque(maxlen=HISTORY_LENGTH)
        self.anchor = self.pose = None
        self.last_stamp = self.last_step = -np.inf

    def reset(self, anchor):
        """Use the side median from a completed Polar rest mark."""
        if not np.isfinite(anchor):
            raise ValueError("A finite marked-rest sideways anchor is required")
        self.anchor = self.pose = anchor
        self.history.clear()
        self.last_stamp = self.last_step = -np.inf

    def step(self, stamp, side, height):
        if not np.isfinite(stamp) or stamp <= self.last_stamp:
            raise ValueError("Polar pose timestamps must be finite and increasing")
        observed = np.isfinite(side) and np.isfinite(height)
        if not observed or stamp - self.last_stamp > MAX_TICK_GAP_S + TIME_TOLERANCE_S:
            self.history.clear()
        self.last_stamp = stamp
        if self.anchor is None:
            return np.nan
        if observed:
            self.history.append((side, height))
        if (
            len(self.history) == HISTORY_LENGTH
            and stamp - self.last_step >= REFRACTORY / HZ - TIME_TOLERANCE_S
        ):
            sideways, primary = np.asarray(self.history).T
            accept, candidate = step_candidates(
                sideways[None, :], HALF_STEP_THRESHOLD, primary[None, :], self.coupling
            )
            if accept[0] and abs(candidate[0] - self.pose) >= HALF_STEP_THRESHOLD:
                self.pose, self.last_step = candidate[0], stamp
        bias = (self.pose - self.anchor) * self.coupling
        return height - 0.5 * bias if np.isfinite(height) else np.nan


@dataclass(frozen=True)
class PoseStepCalibration:
    side_axis: np.ndarray
    side_span: float
    detector: ConfirmedPoseStep

    @classmethod
    def fit(cls, tracker, rest_height, rest_xyz, gain_xyz, first_xyz, gain):
        direction = unit(tracker.direction)
        axis = tracker.tangent @ np.array([-direction[1], direction[0]])
        if (
            len(gain_xyz) < 30
            or not np.isfinite(axis).all()
            or np.linalg.norm(axis) < 1e-8
        ):
            raise ValueError("Sideways correction needs two completed Polar gain breaths")
        for rows in (rest_xyz, gain_xyz, first_xyz):
            if not np.isfinite(rows).all() or np.any(np.linalg.norm(rows, axis=1) < 1e-8):
                raise ValueError("Sideways correction needs complete Polar setup orientations")
        setup = unit(gain_xyz) @ axis
        span = float(max(0.001, np.ptp(np.percentile(setup, [5, 95]))))
        rest_side = (unit(rest_xyz) @ axis) / span
        detector = ConfirmedPoseStep(coupling=fit_sideways_coupling(gain * rest_height, rest_side))
        calibration = cls(axis, span, detector)
        detector.reset(float(np.median((unit(first_xyz) @ axis) / span)))
        return calibration

    def sideways(self, xyz):
        if xyz is None or not np.isfinite(xyz).all() or np.linalg.norm(xyz) < 1e-8:
            return np.nan
        return float((unit(xyz) @ self.side_axis) / self.side_span)

    def parameters(self):
        return {
            "model": POSE_STEP_MODEL,
            "training_window": "uncued_rest",
            "coupling": self.detector.coupling,
            "side_axis": self.side_axis.tolist(),
            "side_span": self.side_span,
            "first_rest_side": self.detector.anchor,
        }
