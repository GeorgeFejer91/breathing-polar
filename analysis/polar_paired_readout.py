"""Use arrived rotor and support samples on one time axis for live feedback."""

from collections import deque
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from polar_packet_readout import MAX_AGE_S, SHORT_AVERAGE_S, PacketCadence
from polar_paired_rotor import MIN_IN_PLANE_MG, PairedRotorCalibration
from polar_voluntary_tracker import ThreeLevelCalibration

NS = 1_000_000_000
ROTOR_DRIFT_BOUND = 0.0005
PAIRED_ROLES = ("rotor", "support")
PAIRED_WINDOW_MS = (5, 15, 30, 60, 120)
ROTOR_COMPARISON_SOURCES = ("rotor_at_shared_time", "rotor_latest")
SUPPORT_TREND_S = 0.06


def paired_packet_logs(parent, source_id):
    return {role: parent / f"{source_id}.{role}.packets.csv" for role in PAIRED_ROLES}


@dataclass(frozen=True)
class PairedClock:
    rotor_reference_ns: int
    support_reference_ns: int
    rotor_offset_s: float
    rotor_seconds_per_support_second: float
    rotor_reference_recorder_lower_s: float
    relative_skew_allowance_s: float = 0.0

    def __post_init__(self):
        if (
            min(self.rotor_reference_ns, self.support_reference_ns) <= 0
            or not np.isfinite(
                (
                    self.rotor_offset_s,
                    self.rotor_seconds_per_support_second,
                    self.rotor_reference_recorder_lower_s,
                    self.relative_skew_allowance_s,
                )
            ).all()
            or self.rotor_seconds_per_support_second <= 0
            or self.relative_skew_allowance_s < 0
        ):
            raise ValueError("Expected a finite qualified relative clock")

    def capture_lower_s(self, rotor_s):
        return (
            self.rotor_reference_recorder_lower_s
            + rotor_s
            - abs(rotor_s) * ROTOR_DRIFT_BOUND
            - self.relative_skew_allowance_s
        )


class Reading(NamedTuple):
    level: float
    sample_time_s: float
    receipt_time_s: float


class SharedWindow(NamedTuple):
    rotor_mg: np.ndarray
    support_mg: np.ndarray
    sample_time_s: float
    receipt_time_s: float


class SupportPredictions(NamedTuple):
    lag_s: float
    held: Reading | None
    linear: Reading | None
    held_error: float
    linear_error: float


def project_line(time, values, target):
    center = time.mean()
    elapsed = time - center
    velocity = elapsed @ values / (elapsed @ elapsed)
    return values.mean(axis=0) + (target - center)[:, None] * velocity


class _History:
    def __init__(self, rate, reference, offset, scale, retained_s):
        self.cadence = PacketCadence(rate)
        self.reference = reference
        self.offset = offset
        self.scale = scale
        self.period_s = scale / rate
        self.retained_s = retained_s
        self.packets = deque()

    def observe(self, packet):
        status = self.cadence.check(packet)
        if status != "confirmed":
            self.packets.clear()
            return status
        endpoint = self.offset + self.scale * (packet.sensor_ns - self.reference) / NS
        time = endpoint + self.period_s * np.arange(1 - len(packet.xyz_mg), 1)
        if self.packets and time[0] <= self.packets[-1][0][-1]:
            self.packets.clear()
        self.packets.append((time, packet.xyz_mg, packet.received_s))
        while self.packets[0][0][-1] < endpoint - self.retained_s:
            self.packets.popleft()
        return status

    def samples(self, inference_s):
        arrived = [(t, x, r) for t, x, r in self.packets if r <= inference_s]
        if not arrived:
            return None
        time, xyz, receipts = zip(*arrived, strict=True)
        return (
            np.concatenate(time),
            np.concatenate(xyz),
            np.concatenate(
                [np.full(len(t), r) for t, r in zip(time, receipts, strict=True)]
            ),
        )


class PairedPacketReadout:
    def __init__(
        self, calibration, clock, rotor_rate, support_rate, *, window_s=SHORT_AVERAGE_S
    ):
        if rotor_rate not in (100, 200) or support_rate not in (100, 200):
            raise ValueError("Use the native 100 or 200 Hz Polar profile")
        if not np.isfinite(window_s) or window_s < 1 / rotor_rate:
            raise ValueError("The paired window needs at least one rotor sample")
        self.calibration = calibration
        self.clock = clock
        self.count = round(window_s * rotor_rate)
        self.window_s = self.count / rotor_rate
        retained_s = MAX_AGE_S + self.window_s
        self.rotor = _History(
            rotor_rate, clock.rotor_reference_ns, 0.0, 1.0, retained_s
        )
        self.support = _History(
            support_rate,
            clock.support_reference_ns,
            clock.rotor_offset_s,
            clock.rotor_seconds_per_support_second,
            retained_s,
        )
        self.clock_reset = False

    @classmethod
    def from_measurements(
        cls,
        rotor_calibration,
        poses,
        timing,
        rotor_rate,
        support_rate,
        *,
        window_s=SHORT_AVERAGE_S,
        rotor_anchors_mg=None,
    ):
        if not timing.get("qualified"):
            raise ValueError("Paired feedback needs a qualified clock fit")
        clock = PairedClock(
            **timing["mapping"],
            rotor_reference_recorder_lower_s=timing["rotor_reference_recorder_lower_s"],
            relative_skew_allowance_s=timing["max_skew_s"],
        )
        support, rotor = poses["support_locked_mg"], poses["rotor_locked_mg"]
        calibration = (
            PairedRotorCalibration.fit(
                ThreeLevelCalibration(**rotor_calibration), support, rotor
            )
            if rotor_anchors_mg is None
            else PairedRotorCalibration.fit_sensor_offsets(
                rotor_anchors_mg, support, rotor
            )
        )
        return cls(calibration, clock, rotor_rate, support_rate, window_s=window_s)

    def observe(self, packet, *, support):
        if not self.clock_reset:
            history = self.support if support else self.rotor
            offsets = self.calibration.sensor_offsets_mg
            if offsets is not None:
                packet = replace(packet, xyz_mg=packet.xyz_mg - offsets[int(support)])
            self.clock_reset = history.observe(packet) == "out_of_order"

    def step(self, inference_s):
        """Average a common trailing window with no input received after this tick."""
        if self.clock_reset:
            return None
        return self._reading(
            self._shared_window(self.rotor.samples(inference_s), inference_s)
        )

    def with_rotor_comparisons(self, inference_s):
        """Replay the same tick with the shared and newest rotor-only windows."""
        if self.clock_reset:
            return None, (np.nan, np.nan)
        rotor = self.rotor.samples(inference_s)
        common = self._shared_window(rotor, inference_s)
        paired = self._reading(common)
        at_shared = self._rotor_level(common.rotor_mg) if paired is not None else np.nan
        return paired, (at_shared, self._latest_rotor(rotor, inference_s))

    def support_predictions(self, inference_s, *, max_lag_s):
        """Test advancing only the support estimate to the newest received rotor window."""
        if self.clock_reset:
            return None
        rotor = self.rotor.samples(inference_s)
        support = self.support.samples(inference_s)
        if rotor is None or support is None:
            return None
        rt, rv, rr = rotor
        st, sv, sr = support
        gap = rt[-1] - st[-1]
        r_time = rt[-self.count :]
        count = round(SUPPORT_TREND_S / self.support.period_s)
        if (
            not 0 < gap <= max_lag_s
            or len(r_time) < self.count
            or len(st) < count
            or r_time[0] < st[0]
            or st[-1] < 0
            or np.any(np.diff(r_time) > 1.5 * self.rotor.period_s)
        ):
            return None
        first = np.searchsorted(st, r_time[0], side="right") - 1
        if np.any(
            np.diff(st[min(first, len(st) - count) :]) > 1.5 * self.support.period_s
        ):
            return None
        support_time = self.clock.capture_lower_s(st[-1])
        rotor_time = self.clock.capture_lower_s(rt[-1])
        if not (
            inference_s - MAX_AGE_S <= support_time <= sr[-1]
            and inference_s - MAX_AGE_S <= rotor_time <= rr[-1]
        ):
            return None

        used = np.array([np.interp(r_time, st, axis) for axis in sv.T]).T
        future = r_time > st[-1]
        end_count = max(1, round(0.01 / self.support.period_s))
        latest = sv[-end_count:].mean(axis=0)
        raw_mean = rv[-self.count :].mean(axis=0)
        receipt = float(max(rr[-1], sr[-1]))
        used[future] = latest
        held = self._reading(
            SharedWindow(raw_mean, used.mean(axis=0), rotor_time, receipt)
        )
        used[future] = project_line(st[-count:], sv[-count:], r_time[future])
        linear = self._reading(
            SharedWindow(raw_mean, used.mean(axis=0), rotor_time, receipt)
        )
        held_error, linear_error = self._support_prediction_errors(
            st, sv, count, end_count
        )
        return SupportPredictions(float(gap), held, linear, held_error, linear_error)

    def _support_prediction_errors(self, stamps, support, count, end_count):
        """Test the latest support window against predictions made 60 ms earlier."""
        split = len(stamps) - count
        first = split - count
        if first < 0 or np.any(np.diff(stamps[first:]) > 1.5 * self.support.period_s):
            return np.inf, np.inf
        measured = support[-end_count:].mean(axis=0) @ self.calibration.support_to_rotor
        held = support[split - end_count : split].mean(axis=0)
        projected = project_line(
            stamps[first:split], support[first:split], stamps[-end_count:]
        ).mean(axis=0)
        errors = abs(
            self.calibration.levels(np.tile(measured, (2, 1)), [held, projected]) - 0.5
        )
        return tuple(np.where(np.isfinite(errors), errors, np.inf))

    def _shared_window(self, rotor, inference_s, *, lookbehind=0):
        support = self.support.samples(inference_s)
        if rotor is None or support is None:
            return None
        rt, rv, rr = rotor
        st, sv, sr = support
        end = np.searchsorted(rt, st[-1], side="right") - lookbehind
        if end < self.count:
            return None
        window = slice(end - self.count, end)
        r_time = rt[window]
        first = np.searchsorted(st, r_time[0], side="right") - 1
        last = np.searchsorted(st, r_time[-1], side="left")
        if first < 0 or r_time[-1] < 0:
            return None
        s_time = st[first : last + 1]
        if np.any(np.diff(r_time) > 1.5 * self.rotor.period_s) or np.any(
            np.diff(s_time) > 1.5 * self.support.period_s
        ):
            return None
        sample = self.clock.capture_lower_s(r_time[-1])
        receipt = max(rr[end - 1], sr[last])
        if not inference_s - MAX_AGE_S <= sample <= receipt:
            return None
        matched = np.array(
            [np.interp(r_time, s_time, axis) for axis in sv[first : last + 1].T]
        )
        return SharedWindow(
            rv[window].mean(axis=0), matched.mean(axis=1), float(sample), float(receipt)
        )

    def _reading(self, window):
        if window is None:
            return None
        level = float(self.calibration.levels(window.rotor_mg, window.support_mg))
        return (
            Reading(level, window.sample_time_s, window.receipt_time_s)
            if np.isfinite(level)
            else None
        )

    def _latest_rotor(self, rotor, inference_s):
        if rotor is None:
            return np.nan
        time, xyz, receipts = rotor
        tail = time[-self.count :]
        if (
            len(tail) < self.count
            or tail[-1] < 0
            or np.any(np.diff(tail) > 1.5 * self.rotor.period_s)
        ):
            return np.nan
        captured = self.clock.capture_lower_s(tail[-1])
        if not inference_s - MAX_AGE_S <= captured <= receipts[-1]:
            return np.nan
        return self._rotor_level(xyz[-self.count :].mean(axis=0))

    def _rotor_level(self, xyz):
        rotor = self.calibration.rotor
        return (
            rotor.level(xyz)
            if np.hypot(xyz @ rotor.center, xyz @ rotor.tangent) >= MIN_IN_PLANE_MG
            else np.nan
        )
