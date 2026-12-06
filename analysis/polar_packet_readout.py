"""Receive Polar Stream Mini's raw ACC notifications and track marked levels."""

import socket
import struct
import threading
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

AVERAGE_S = 0.12
SMOOTHING_S = 0.12
SHORT_AVERAGE_S = 0.03
TERMINAL_AVERAGE_S = 0.06
HOLD_AVERAGE_S = 0.12
DIRECT_PACKET_MODES = ("packet_averages", "packet_hold")
LOWER_SITE_MODE = "lower_site_packets"
LOWER_SITE_WINDOWS_MS = (60, 120)
LOWER_SITE_LEVELS = tuple(
    f"polar_lower_{width}ms_{'lead' if lead else 'direct'}"
    for width in LOWER_SITE_WINDOWS_MS
    for lead in (False, True)
)
UNCORRECTED_SENSOR_SOURCE = "rotor_without_sensor_calibration"
SHORT_BLOCKS = 3
MAX_AGE_S = 0.75
ADVANCE_S = 0.2
LIMIT = 0.25
HISTORY = 3
CLOCK_DRIFT_ALLOWANCE = 0.002
PACKET_LOG_COLUMNS = ("receipt_lsl_s", "device_endpoint_ns", "sample_count")
PACKET_TICK_COLUMNS = (*PACKET_LOG_COLUMNS, "inference_time_s")


@dataclass(frozen=True)
class Packet:
    sensor_ns: int
    received_s: float
    xyz_mg: np.ndarray


@dataclass(frozen=True)
class SensorCalibration:
    bias_mg: np.ndarray
    inverse_response: np.ndarray

    @classmethod
    def from_report(cls, report):
        bias = np.asarray(report["bias_mg"], dtype=float)
        inverse = np.asarray(report["inverse_response"], dtype=float)
        if (
            bias.shape != (3,)
            or inverse.shape != (3, 3)
            or not np.isfinite(bias).all()
            or not np.isfinite(inverse).all()
            or np.linalg.slogdet(inverse)[0] <= 0
            or np.linalg.matrix_rank(inverse) < 3
        ):
            raise ValueError(
                "Expected a finite XYZ bias and invertible positive sensor response"
            )
        return cls(bias, inverse)

    def as_report(self):
        return {
            "bias_mg": self.bias_mg.tolist(),
            "inverse_response": self.inverse_response.tolist(),
        }

    def apply(self, xyz):
        return (np.asarray(xyz) - self.bias_mg) @ self.inverse_response

    def correct_packet(self, packet):
        return replace(packet, xyz_mg=self.apply(packet.xyz_mg))


class PacketCadence:
    """Check elapsed device and receipt intervals without equating their epochs."""

    def __init__(self, sample_rate):
        self.rate = sample_rate
        self.previous = None
        self.excess_delay = 0.0

    def check(self, packet):
        last = self.previous
        if last is None:
            self.previous = packet
            return "unconfirmed"
        if packet.received_s < last.received_s or packet.sensor_ns <= last.sensor_ns:
            # A device-clock restart requires a new capture and marked setup.
            return "out_of_order"
        self.previous = packet
        device_dt = (packet.sensor_ns - last.sensor_ns) / 1e9
        local_dt = packet.received_s - last.received_s
        expected = len(packet.xyz_mg) / self.rate
        # Track added delay relative to earlier deliveries while allowing slow
        # relative clock drift. The first packet's absolute latency is unknown.
        self.excess_delay = max(
            0.0, self.excess_delay + local_dt - device_dt * (1 + CLOCK_DRIFT_ALLOWANCE)
        )
        if (
            self.excess_delay > MAX_AGE_S
            or local_dt > MAX_AGE_S
            or device_dt > MAX_AGE_S
            or abs(device_dt - expected) > max(2 / self.rate, expected * 0.1)
        ):
            return "unconfirmed"
        return "confirmed"


def osc_address_field(address):
    if not address.startswith("/") or "\0" in address:
        raise ValueError("Provide the exact OSC address of the raw ACC outlet")
    encoded = address.encode()
    return encoded.ljust((len(encoded) + 4) & ~3, b"\0")


def decode_packet(data, address_field, received_s):
    """Decode one complete Mini OSC datagram, preserving its PMD time and rows."""
    if not data.startswith(address_field):
        return None
    start = len(address_field)
    if data[start : start + 2] != b",h":
        return None
    stop = data.find(b"\0", start + 2)
    if stop < 0:
        return None
    count = stop - start - 2
    payload = (stop + 4) & ~3
    if (
        not count
        or count % 3
        or data.count(b"f", start + 2, stop) != count
        or any(data[stop:payload])
        or len(data) != payload + 8 + count * 4
    ):
        return None
    sensor_ns = struct.unpack_from(">q", data, payload)[0]
    xyz = np.frombuffer(data, dtype=">f4", count=count, offset=payload + 8)
    if sensor_ns <= 0 or not np.isfinite(xyz).all():
        return None
    return Packet(sensor_ns, received_s, xyz.reshape(-1, 3))


class PolarOscInlet:
    """Timestamp complete loopback datagrams on a receiver independent of display ticks."""

    def __init__(self, address, sample_rate, clock, *, port=9000, capture=None):
        if not np.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError("The configured ACC sample rate must be positive")
        self.address_field = osc_address_field(address)
        self.capture = capture
        self.sample_rate = sample_rate
        self.clock = clock
        self.queue = deque(maxlen=256)
        self.condition = threading.Condition()
        self.closed = threading.Event()
        self.error = None
        self.setup_rows = deque()
        self.setup_cadence = PacketCadence(sample_rate)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.socket.bind(("127.0.0.1", port))
            self.socket.settimeout(0.1)
            self.port = self.socket.getsockname()[1]
            self.thread = threading.Thread(target=self._receive, daemon=True)
            self.thread.start()
        except BaseException:
            self.socket.close()
            raise

    def _receive(self):
        while not self.closed.is_set():
            try:
                data = self.socket.recv(65535)
                received = self.clock()
            except TimeoutError:
                continue
            except OSError as exc:
                with self.condition:
                    self.error = exc
                    self.condition.notify_all()
                break
            packet = decode_packet(data, self.address_field, received)
            if packet is not None:
                with self.condition:
                    self.queue.append(packet)
                    self.condition.notify_all()
                if self.capture is not None:
                    try:
                        self.capture(packet, data)
                    except (OSError, RuntimeError) as exc:
                        with self.condition:
                            self.error = RuntimeError(
                                f"Polar raw capture failed: {exc}"
                            )
                            self.condition.notify_all()
                        break

    def pull_packets(self, timeout=0):
        with self.condition:
            self.condition.wait_for(
                lambda: self.queue or self.error or self.closed.is_set(), timeout
            )
            if self.error is not None and not self.closed.is_set():
                raise self.error
            packets = list(self.queue)
            self.queue.clear()
        return packets

    def flush(self):
        self.setup_rows.clear()
        # Keep the cadence context while dropping the samples before a setup mark.
        for packet in self.pull_packets():
            self.setup_cadence.check(packet)

    def pull_chunk(self, *, timeout, max_samples):
        """Setup only. Backdate each row from local receipt at the declared rate."""
        if not self.setup_rows:
            for packet in self.pull_packets(timeout=timeout):
                if self.setup_cadence.check(packet) != "confirmed":
                    continue
                last = len(packet.xyz_mg) - 1
                self.setup_rows.extend(
                    (row, packet.received_s - (last - i) / self.sample_rate)
                    for i, row in enumerate(packet.xyz_mg)
                )
        batch, times = [], []
        for _ in range(min(max_samples, len(self.setup_rows))):
            row, stamp = self.setup_rows.popleft()
            batch.append(row)
            times.append(stamp)
        return batch, times

    def close_stream(self):
        self.closed.set()
        self.socket.close()
        with self.condition:
            self.condition.notify_all()
        self.thread.join()


class PacketReadout:
    """Track a fixed level from complete packets with optional slope correction."""

    def __init__(
        self,
        calibration,
        sample_rate,
        *,
        lead,
        short=False,
        terminal_average_s=None,
        whole_packet=False,
        smoothed_tail_s=None,
    ):
        if not np.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError("The configured ACC sample rate must be positive")
        if terminal_average_s is not None and (
            lead
            or short
            or whole_packet
            or not np.isfinite(terminal_average_s)
            or terminal_average_s <= 0
        ):
            raise ValueError(
                "A terminal packet average needs a positive window and direct mode"
            )
        if whole_packet and (lead or short):
            raise ValueError("A whole-packet average needs direct mode")
        if smoothed_tail_s is not None and (
            terminal_average_s is not None
            or whole_packet
            or short
            or not np.isfinite(smoothed_tail_s)
            or smoothed_tail_s <= 0
        ):
            raise ValueError("Choose one positive smoothed packet tail window")
        self.calibration = calibration
        self.sample_rate = sample_rate
        self.lead = lead
        self.short = short
        self.whole_packet = whole_packet
        self.terminal_count = (
            max(1, round(terminal_average_s * sample_rate))
            if terminal_average_s is not None
            else 0
        )
        self.short_count = max(1, round(SHORT_AVERAGE_S * sample_rate))
        self.short_block_s = self.short_count / sample_rate
        self.window = max(1, round((smoothed_tail_s or AVERAGE_S) * sample_rate))
        self.single_packet = smoothed_tail_s is not None
        if short:
            self.window = max(self.window, SHORT_BLOCKS * self.short_count)
        self.history = deque(maxlen=HISTORY)
        self.received = None
        self.cadence = PacketCadence(sample_rate)
        self.last_step = None
        self._reset()

    @property
    def sample_time(self):
        # A local-clock availability proxy. PMD time belongs to the device.
        return self.received

    def _reset(self):
        self.history.clear()
        self.recent = np.empty((0, 3))
        self.average = None
        self.smoothed = None
        self.slope = 0.0

    def observe_packet(self, packet):
        status = self.cadence.check(packet)
        if status == "out_of_order":
            return
        if status == "unconfirmed":
            self._reset()
            return
        self.received = packet.received_s
        if self.terminal_count or self.whole_packet:
            count = self.terminal_count or len(packet.xyz_mg)
            tail = packet.xyz_mg[-count:]
            self.average = (
                tail.mean(axis=0, dtype=float) if len(tail) == count else None
            )
            return
        if self.single_packet:
            self.recent = packet.xyz_mg[-self.window :]
            if len(self.recent) < self.window:
                self._reset()
        else:
            self.recent = np.concatenate((self.recent, packet.xyz_mg))[-self.window :]
        if len(self.recent) < self.window:
            return
        if self.short:
            blocks = (
                self.recent[-SHORT_BLOCKS * self.short_count :]
                .reshape(SHORT_BLOCKS, self.short_count, 3)
                .mean(axis=1)
            )
            if np.any(np.linalg.norm(blocks, axis=1) <= 1e-8):
                self._reset()
                return
            self.average = blocks[-1]
            if self.lead:
                first, second = np.diff(self.calibration.levels(blocks))
                self.slope = (
                    np.copysign(min(abs(first), abs(second)), second)
                    / self.short_block_s
                    if first * second > 0
                    else 0.0
                )
            return
        average = self.recent.mean(axis=0, dtype=float) if self.single_packet else self.recent.mean(axis=0)
        if np.linalg.norm(average) <= 1e-8:
            self._reset()
            return
        self.average = average
        if not self.lead:
            return
        level = self.calibration.level(average)
        self.history.append((packet.sensor_ns, level))
        if len(self.history) > 1:
            ages = np.array([(t - packet.sensor_ns) / 1e9 for t, _ in self.history])
            levels = np.array([v - level for _, v in self.history])
            centered = ages - ages.mean()
            slope = (centered @ levels) / max(centered @ centered, 1e-12)
            recent = levels[-2] / ages[-2]
            self.slope = float(
                np.sign(slope) * np.clip(recent * np.sign(slope), 0.0, abs(slope))
            )

    def step(self, now):
        if self.last_step is not None and now <= self.last_step:
            raise ValueError("Inference times must increase")
        previous, self.last_step = self.last_step, now
        if self.received is None or now < self.received:
            return None
        age = now - self.received
        if age + self.cadence.excess_delay > MAX_AGE_S:
            self._reset()
            return None
        if self.average is None:
            return None
        if self.terminal_count or self.whole_packet:
            if np.linalg.norm(self.average) <= 1e-8:
                return None
            return float(self.calibration.level(self.average))
        if self.short:
            level = self.calibration.level(self.average)
            adjustment = np.clip(
                (age + self.short_block_s / 2) * self.slope, -LIMIT, LIMIT
            )
            return float(level + adjustment)
        if self.smoothed is None:
            self.smoothed = self.average.copy()
        else:
            alpha = -np.expm1(-(now - previous) / SMOOTHING_S)
            self.smoothed += alpha * (self.average - self.smoothed)
        if np.linalg.norm(self.smoothed) <= 1e-8:
            return None
        level = self.calibration.level(self.smoothed)
        adjustment = np.clip((age + ADVANCE_S) * self.slope, -LIMIT, LIMIT)
        return float(level + adjustment)


def packet_readouts(calibration, sample_rate, mode):
    if mode == LOWER_SITE_MODE:
        return tuple(
            PacketReadout(
                calibration[str(width)],
                sample_rate,
                lead=lead,
                smoothed_tail_s=width / 1000,
            )
            for width in LOWER_SITE_WINDOWS_MS
            for lead in (False, True)
        )
    if mode in DIRECT_PACKET_MODES:
        averages = (
            PacketReadout(calibration, sample_rate, lead=False, short=True),
            PacketReadout(
                calibration,
                sample_rate,
                lead=False,
                terminal_average_s=TERMINAL_AVERAGE_S,
            ),
        )
        if mode == "packet_hold":
            averages += (
                PacketReadout(
                    calibration,
                    sample_rate,
                    lead=False,
                    terminal_average_s=HOLD_AVERAGE_S,
                ),
            )
        return averages
    return tuple(
        PacketReadout(calibration, sample_rate, lead=lead, short=short)
        for short in ((False, True) if mode == "packet_short" else (False,))
        for lead in (False, True)
    )
