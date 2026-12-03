"""10 Hz reference implementation of the six-breath/min Polar H10 pilot candidate."""

from collections import deque

import numpy as np
from scipy.signal import lfilter

HZ = 10
RATE_HZ = 0.1
MEMORY_S = 20.0
LIMIT = 0.2
PENALTY = 0.003


def paced_setup_cue(elapsed_s):
    """Display this unitless cue during setup; its only input is elapsed time."""
    return 0.5 + 0.25 * np.sin(2 * np.pi * RATE_HZ * np.asarray(elapsed_s))


def harmonic_parameters(frequency, memory):
    decay = np.exp(-1 / (HZ * memory))
    angle = 2 * np.pi * frequency / HZ
    pole = decay * np.exp(1j * angle)
    z1 = (1 - decay) / (1 - pole)
    z2 = (1 - decay) / (1 - decay * np.exp(2j * angle))
    gram = np.array(
        [
            [1, z1.real, z1.imag],
            [z1.real, (1 + z2.real) / 2, z2.imag / 2],
            [z1.imag, z2.imag / 2, (1 - z2.real) / 2],
        ]
    )
    return decay, pole, z1, np.linalg.inv(gram)


def harmonic_state(x, frequency, memory):
    """Fit intercept, cosine and sine on exponentially weighted past samples."""
    decay, pole, z1, inverse = harmonic_parameters(frequency, memory)
    dc = lfilter([1 - decay], [1, -decay], x, axis=0)
    mixed = lfilter([1 - decay], [1, -pole], x, axis=0)
    rhs = np.stack((dc, mixed.real, mixed.imag), axis=-1)
    coeff = rhs @ inverse.T
    c, s = coeff[..., 1], coeff[..., 2]
    explained = np.maximum(0.0, c * (mixed.real - z1.real * dc) + s * (mixed.imag - z1.imag * dc))
    return c, s, explained


def setup_fit(matrix, cue, end, penalty):
    use = np.isfinite(matrix[:end]).all(axis=1) & np.isfinite(cue[:end])
    if use.sum() < 7 * HZ:
        return None
    design = matrix[:end][use]
    design = design - design.mean(axis=0)
    c, s = np.hsplit(design, 2)
    rms = np.maximum(0.01, np.sqrt(np.mean(c * c + s * s, axis=0)))
    scale = np.tile(rms, 2)
    design /= scale
    y = cue[:end][use]
    gram = design.T @ design
    return (
        np.linalg.solve(
            gram + max(1e-8, penalty * np.trace(gram)) * np.eye(len(scale)), design.T @ (y - y.mean())
        )
        / scale
    )


class HarmonicReadout:
    """Consumes [fixed X tilt, scaled tangent PCA] at 10 Hz. Reset at trial starts."""

    def __init__(self, *, motion_guard=True, rate_fallback=False):
        self.decay, self.pole, _, self.inverse = harmonic_parameters(RATE_HZ, MEMORY_S)
        self.weights = None
        self.motion_guard = motion_guard
        self.rate_fallback = rate_fallback
        if rate_fallback:
            frequencies = np.array([4, 6, 8, 10, 12, 14, 18, 22]) / 60
            self.bank_decay = np.exp(-1 / (8 * HZ))
            self.bank_poles = self.bank_decay * np.exp(2j * np.pi * frequencies / HZ)
        self.motion_threshold = None
        self.reset()

    def reset(self):
        self.first = None
        self.dc = np.zeros(2)
        self.mixed = np.zeros(2, dtype=complex)
        self.recent = deque(maxlen=2 * HZ + 1)
        if self.rate_fallback:
            self.bank = np.zeros((len(self.bank_poles), 2), dtype=complex)
            self.baseline = None
            self.fresh_ticks = 0

    def _motion_range(self, levels):
        x = LIMIT * np.tanh((np.asarray(levels) - 0.5) / LIMIT)
        if self.recent:
            x = self.recent[-1] + (-np.expm1(-1 / (0.35 * HZ))) * (x - self.recent[-1])
        self.recent.append(x)
        return np.linalg.norm(np.ptp(self.recent, axis=0))

    def features(self, levels):
        if not np.isfinite(levels).all():
            self.reset()
            return np.full(4, np.nan)
        x = LIMIT * np.tanh((np.asarray(levels) - 0.5) / LIMIT)
        if self.first is None:
            self.first = x
        delta = (1 - self.decay) * (x - self.first)
        self.dc = self.decay * self.dc + delta
        self.mixed = self.pole * self.mixed + delta
        coeff = np.column_stack((self.dc, self.mixed.real, self.mixed.imag)) @ self.inverse.T
        return np.r_[coeff[:, 1], coeff[:, 2]]

    def fit_paced(self, levels, *, first_tick_s=0.0):
        """Fit from Polar alone while the wearer follows the clock-generated setup cue."""
        if np.shape(levels) != (20 * HZ, 2) or not 0 <= first_tick_s <= 1 / HZ:
            raise ValueError("Use 200 Polar level pairs at 10 Hz, starting within 0.1 s of cue onset")
        target = paced_setup_cue(first_tick_s + np.arange(20 * HZ) / HZ)
        self.reset()
        matrix = np.asarray([self.features(row) for row in levels])
        weights = setup_fit(matrix, target, len(matrix), PENALTY)
        if weights is None or np.linalg.norm(weights) < 1e-9:
            raise ValueError("Insufficient simultaneous varying setup cue and Polar motion")
        if self.rate_fallback:
            x = LIMIT * np.tanh((np.asarray(levels) - 0.5) / LIMIT)
            valid = np.isfinite(x).all(axis=1) & np.isfinite(target)
            self.direct_center = x[valid].mean(axis=0)
            centered = x[valid] - self.direct_center
            gram = centered.T @ centered
            self.direct_weights = np.linalg.solve(
                gram + max(1e-8, 0.03 * np.trace(gram)) * np.eye(2),
                centered.T @ (target[valid] - target[valid].mean()),
            )
        if self.motion_guard:
            ranges = []
            for row in levels:
                if not np.isfinite(row).all():
                    self.recent.clear()
                    continue
                span = self._motion_range(row)
                if len(self.recent) == self.recent.maxlen:
                    ranges.append(span)
            if not ranges:
                raise ValueError("Motion guard needs two contiguous seconds of paced Polar data")
            self.motion_threshold = max(1e-4, 0.25 * np.median(ranges))
        self.weights = weights
        self.reset()

    def _blend_direct(self, levels, wave):
        x = LIMIT * np.tanh((np.asarray(levels) - 0.5) / LIMIT)
        if self.baseline is None:
            self.baseline = x
        delta = x - self.baseline
        self.baseline = self.baseline + (1 - self.bank_decay) * delta
        self.bank = self.bank_poles[:, None] * self.bank + (1 - self.bank_decay) * delta
        self.fresh_ticks += 1
        if self.fresh_ticks < 8 * HZ:
            return wave
        power = np.sum(np.abs(self.bank) ** 2, axis=1)
        ratio = power.max() / max(power[1], 1e-12)
        blend = np.clip((ratio - 1.5) / 1.5, 0.0, 1.0)
        direct = 0.2 * np.tanh(((x - self.direct_center) @ self.direct_weights) / 0.2)
        return (1 - blend) * wave + blend * direct

    def step(self, levels):
        if self.weights is None:
            raise ValueError("Complete the paced setup before tracking")
        features = self.features(levels)
        if not np.isfinite(features).all():
            return np.nan
        wave = features @ self.weights
        c, s = features[:2], features[2:]
        quadrature = s @ self.weights[:2] - c @ self.weights[2:]
        displacement = 0.20 * wave / max(0.10, np.hypot(wave, quadrature))
        if self.rate_fallback:
            displacement = self._blend_direct(levels, displacement)
        gain = min(1.0, self._motion_range(levels) / self.motion_threshold) if self.motion_guard else 1.0
        return 0.5 + gain * displacement


class PolarTiltViews:
    """Streaming upstream projections. Feed the latest available XYZ at each 10 Hz tick."""

    def __init__(self):
        self.alpha = -np.expm1(-1 / (HZ * np.array([0.2, 4.0, 8.0])))
        self.span = None
        self.reset()

    def reset(self):
        self.count = 0
        self.x_history = deque(maxlen=6 * HZ)

    def _motion(self, xyz):
        smooth, gravity, covariance = self.alpha
        if self.count == 0:
            self.xyz = np.array(xyz, dtype=float)
        else:
            self.xyz += smooth * (xyz - self.xyz)
        unit = self.xyz / max(1e-12, np.linalg.norm(self.xyz))
        if self.count == 0:
            self.gravity = unit.copy()
        else:
            self.gravity += gravity * (unit - self.gravity)
        g = self.gravity / max(1e-12, np.linalg.norm(self.gravity))
        tangent = unit - (unit @ g) * g
        outer = np.outer(tangent, tangent)
        if self.count == 0:
            self.cov = outer
        else:
            self.cov += covariance * (outer - self.cov)
        if self.count % HZ == 0:
            values, vectors = np.linalg.eigh(self.cov)
            principal = vectors[:, -1]
            weight = -principal[0] * (values[-1] - values[-2]) / max(values[-1], 1e-12)
            self.axis = np.array([-1.0, 0.0, 0.0]) + weight * principal
            self.axis /= np.linalg.norm(self.axis)
        self.count += 1
        self.x_history.append(unit[0])
        return (np.mean(self.x_history) - unit[0]) / 0.04, tangent @ self.axis

    def fit_uncued(self, xyz_g):
        """Use 300 fresh packet-derived XYZ grid rows for the uncued 30 s setup."""
        xyz_g = np.asarray(xyz_g)
        if xyz_g.shape != (30 * HZ, 3) or not np.isfinite(xyz_g).all():
            raise ValueError("Expected 30 s of fresh three-axis acceleration at 10 Hz")
        self.reset()
        tangent = [self._motion(x)[1] for x in xyz_g]
        self.span = max(0.005, 1.4 * np.ptp(np.quantile(tangent, [0.05, 0.95])))
        self.reset()

    def step(self, packet_mg, age_s):
        """Latest received 36×3 100 Hz packet and age in seconds; hold until stale."""
        if self.span is None:
            raise ValueError("Complete the uncued setup before producing tilt levels")
        if age_s < 0:
            raise ValueError("A future packet cannot be used")
        if packet_mg is None or not np.isfinite(age_s) or age_s > 0.75:
            self.reset()
            return np.full(2, np.nan)
        packet = np.asarray(packet_mg)
        if packet.shape != (36, 3) or not np.isfinite(packet).all():
            raise ValueError("Expected a complete finite 36-sample H10 packet in mg")
        x, tangent = self._motion(packet[-12:].mean(axis=0) / 1000)
        return np.array([0.5 + x, 0.5 + tangent / self.span])
