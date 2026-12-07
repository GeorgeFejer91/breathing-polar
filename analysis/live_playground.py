"""Adapt browser receipt times and guided setup to the published Polar estimators."""

from types import SimpleNamespace

import numpy as np

from feedback_scores import MIN_SECONDS, TARGET_BPM, score_block
from polar_gravity_correction import nuisance_direction, remove_direction
from polar_paced_tracker import HarmonicReadout, PolarTiltViews
from polar_pose_step import PoseStepCalibration, pose_midpoint_setup
from polar_posture_correction import PostureCorrection
from polar_repeat_setup import (
    DELAYS, HZ, MAX_AGE, RepeatSetupTracker, corrections, lag_deltas, posture_weight,
    setup_tangent, two_cycle_scale, unit,
)
from polar_rest_adjustment import RestGainAdjustment
from polar_setup_motion_screen import fit_motion_kernel, motion_kernel, native_history
from polar_setup_profiles import METHODS as PROFILE_NAMES
from polar_setup_profiles import fit_profile, select_profiles, update_levels
from polar_setup_tempo import normal_center_shift
from polar_signal_processing import band, ema, recursive_tangent_projection, rolling_projection, taps, trailing_mean
from polar_stage_centers import (
    NormalCenterTracker, PauseSetupTracker, StageCenterTracker, packet_static_level,
    components, limit_timing_to_packet,
)
from polar_vibration import VibrationCorrection


FIXED = {'winner_180', 'winner_183', 'winner_184', 'benchmark-179', 'benchmark-181', 'benchmark-182'}
PACED = {'winner_176': 10, 'winner_177': 20, 'benchmark-178': 30}
HARMONIC = {'harmonic_unguarded', 'harmonic_guarded', 'harmonic_off_rate'}
GRAVITY = {
    'control_tilt': (0.12, False, 0.8), 'control_tilt_high': (0.12, False, 1.4),
    'control_gravity_base': (0.65, False, 0.8),
    'control_gravity': (0.65, True, 0.8), 'control_gravity_high': (0.65, True, 1.4),
    'control_gravity_fast': (0.12, True, 0.8),
}
REPEAT = {
    'control_repeat_setup', 'control_repeat_setup_gain', 'control_projection_matched',
    'control_repeated_axis',
}
STAGED = {'control_stage_range', 'control_stage_cue', 'control_stage_pause'}
NORMAL = {'control_stage_normal_center', 'control_hold_stable'}
PACKET_MEANS = {'control_packet_mean_30ms': 3, 'control_packet_mean_60ms': 6,
                'control_packet_mean_120ms': 12}
POSTURE = {'control_posture_half': 0.5, 'control_posture_full': 1.0}
SIDEWAYS = {'control_pose_step_half', 'control_pose_step_midpoint'}
PROFILES = {'control_setup_median_span': 'median_span', 'control_setup_consensus_direction': 'consensus_direction'}
MOTION = {'control_packet_history', 'control_local_motion'}
VIBRATION = {'control_packet_coupling', *POSTURE, *SIDEWAYS, *PROFILES}
REST_GAIN = {'polar_rest_gain', *VIBRATION, *PACKET_MEANS}
SUPPORTED = FIXED | PACED.keys() | HARMONIC | GRAVITY.keys() | REPEAT | STAGED | NORMAL | REST_GAIN | MOTION
MOUNT = np.array([-1., 0., 0.])


def target(seconds):
    """Same normalized target amplitude and ten-second cycle as the participant display."""
    return 0.5 + (2 / 7) * np.sin(2 * np.pi * 0.1 * seconds)


def trial_scores(levels):
    """Score only the longest uninterrupted displayed span, as in the leaderboard."""
    data = np.asarray(levels, dtype=float)
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(data), False]))
    start, stop = max(zip(edges[::2], edges[1::2], strict=True),
                      key=lambda pair: pair[1] - pair[0], default=(0, 0))
    if stop - start < MIN_SECONDS * HZ:
        return []
    shown = np.clip(data[start:stop], 0, 1)
    if np.ptp(shown) <= 1e-10:
        return []
    cue = target(np.arange(start, stop) / HZ)
    scores = score_block(np.column_stack((cue, shown)), TARGET_BPM, vernier=False)
    return [float(score[0]) for score in scores] + [(stop - start) / HZ]


def setup_plan(method):
    if method not in SUPPORTED:
        raise ValueError('This candidate is unavailable for live Polar trials')
    if method in PACED:
        return [('pace', PACED[method])]
    if method in HARMONIC:
        return [('range', 30), ('pace', 20)]
    if method == 'winner_184':
        return [('range', 30)]
    if method in FIXED:
        return []
    prefix = [('range', 30)]
    if method in STAGED | NORMAL | REST_GAIN:
        prefix.append(('rest', 180))
    prefix.append(('pace', 20))
    if method in NORMAL | REST_GAIN:
        prefix.append(('normal', 40))
    if method in REST_GAIN:
        prefix.extend((('reference', 10), ('gain', 20)))
        if method in PROFILES:
            prefix.extend((('profile_rest', 10), ('profile', 20)) * 2)
        prefix.append(('mark', 10))
    return prefix


class Tracker:
    def __init__(self, method):
        setup_plan(method)
        self.method = method
        self.phase = None
        self.clock = 0
        self.packet_stamps = []
        self.packet_means = []
        self.native_packets = []
        self.history = []
        self.calibration = None
        self.tilt = PolarTiltViews() if method in HARMONIC else None
        self.vibration = VibrationCorrection() if method in VIBRATION else None
        self.posture = PostureCorrection() if method in POSTURE else None
        self.adjust = RestGainAdjustment() if method in REST_GAIN else None
        self.profiles = []
        self.profile_orientation = None

    def begin(self, name):
        self.phase = name
        self.start_tick = self.clock
        self.capture = []
        self.features = []
        self.orientations = []
        self.profile_directions = []
        if name == 'trial' and self.method in HARMONIC:
            self.calibration.reset()
        if name in {'reference', 'mark'}:
            self.adjust.begin_rest(self.clock / HZ)

    def finish(self, name):
        method = self.method
        capture = np.asarray(self.capture, dtype=float)
        if name != 'trial':
            duration = dict(setup_plan(method))[name]
            if len(capture) != duration * HZ or not np.isfinite(capture).all():
                raise ValueError('Setup lost Polar coverage. Check the strap connection and restart.')
        if name == 'range':
            self.range = capture
            if self.tilt is not None:
                # The recursive tangent scale is from completed, uncued setup only.
                self.tilt.fit_uncued(self.range)
            if method == 'winner_184':
                self.span = max(0.005, 1.4 * np.ptp(np.quantile(self.recursive(self.range), [0.05, 0.95])))
        elif name == 'rest':
            self.rest_period = (self.start_tick / HZ, self.clock / HZ)
            self.rest_rows = capture
        elif name == 'pace':
            if np.ptp(capture, axis=0).max() < 0.001:
                raise ValueError('Polar setup needs visible chest motion. Check the strap and retry.')
            self.fit_pace(capture)
            if method not in MOTION:
                self.packet_stamps.clear()
                self.packet_means.clear()
        elif name == 'normal':
            self.calibration.normal_shift = normal_center_shift(self.features[:200], self.cue(200) - 0.5)
        elif name in {'reference', 'mark'}:
            start = self.start_tick / HZ
            marked = self.adjust.finish_rest(
                start + np.arange(len(self.features)) / HZ, self.features, self.clock / HZ)
            if name == 'reference':
                self.first_rest = marked
                self.reference_rows = capture
            elif method in SIDEWAYS:
                self.pose.detector.reset(float(np.median([self.pose.sideways(row) for row in capture])))
            elif method in PROFILES:
                self.profile_rest = np.asarray(self.profile_directions)
        elif name == 'profile_rest':
            self.before_profile = np.asarray(self.profile_directions)
        elif name == 'profile':
            self.add_profile(self.before_profile, self.features)
        elif name == 'gain':
            self.finish_gain()

    @staticmethod
    def cue(count):
        return 0.5 + 0.25 * np.sin(0.2 * np.pi * np.arange(count) / HZ)

    @staticmethod
    def recursive(rows):
        return recursive_tangent_projection(unit(ema(rows, 0.2)), MOUNT, 4, 8)

    @staticmethod
    def fir_features(rows):
        tilt = unit(ema(rows, 0.2))
        return taps(tilt - trailing_mean(tilt, 12 * HZ), (0, 3, 6))

    def fit_pace(self, capture):
        method = self.method
        if method in PACED:
            features = self.fir_features(capture)
            design = features - features.mean(axis=0)
            gram = design.T @ design
            weights = np.linalg.solve(gram + max(0.01 * np.trace(gram), 1e-10) * np.eye(9),
                                      design.T @ target(np.arange(len(design)) / HZ))
            self.weights = unit(weights)
            self.span = 2 * max(0.005, 1.4 * np.ptp(np.quantile(features @ self.weights, [0.05, 0.95])))
            self.history = list(capture)
            return
        if method in HARMONIC:
            self.calibration = HarmonicReadout(motion_guard=method != 'harmonic_unguarded',
                                                rate_fallback=method == 'harmonic_off_rate')
            self.calibration.fit_paced(np.asarray(self.features))
            return
        start = self.start_tick / HZ
        clock = np.arange(self.clock) / HZ
        args = (np.array(self.packet_stamps), np.array(self.packet_means), self.range, clock)
        if method in GRAVITY:
            self.fit_gravity(capture)
        elif method in REPEAT | MOTION:
            self.calibration = RepeatSetupTracker.fit(
                *args, start, projection_matched=method != 'control_repeat_setup' and method != 'control_repeat_setup_gain',
                cycle_axis=method == 'control_repeated_axis')
            if method in MOTION:
                self.fit_motion(start, clock)
        else:
            mode = (StageCenterTracker if method in {'control_stage_range', 'control_stage_cue'}
                    else PauseSetupTracker if method in STAGED else NormalCenterTracker)
            self.calibration = mode.fit(*args, self.rest_period, start)

    def fit_gravity(self, capture):
        seconds, corrected, _ = GRAVITY[self.method]
        self.axis = None
        anchors = self.range
        if corrected:
            stamps = np.array(self.packet_stamps)
            packets = np.array(self.packet_means)[stamps >= self.start_tick / HZ]
            if len(packets) < 12:
                raise ValueError('Setup needs more completed Polar packets')
            self.radius = np.median(np.linalg.norm(packets, axis=1))
            self.axis = nuisance_direction(np.diff(packets, axis=0), unit(np.median(packets, axis=0)))
            anchors = remove_direction(anchors, self.axis, self.radius, 1)
            capture = remove_direction(capture, self.axis, self.radius, 1)
        geometry_seconds = 0.65 if self.method == 'control_gravity_fast' else seconds
        anchors = unit(ema(anchors, geometry_seconds))
        source = unit(ema(capture, geometry_seconds))
        self.basis = setup_tangent(anchors, source, self.cue(len(source)) - 0.5)
        anchors = anchors @ self.basis
        low, high = np.quantile(anchors[:, 0], [0.05, 0.95])
        self.center = np.median(anchors, axis=0)
        self.scale = max(0.002, 1.4 * (high - low))
        points = unit(ema(capture, seconds)) @ self.basis
        raw_level = 0.5 + (points[:, 0] - (low + high) / 2) / self.scale
        self.beta = corrections(lag_deltas(points) / self.scale, self.cue(len(points)), raw_level, 0.03)
        self.stance = posture_weight(np.array([np.median(anchors[-50:], axis=0)]),
                                     None if seconds == 0.12 and not corrected else 0.03)
        self.history = list(capture)

    def finish_gain(self):
        method = self.method
        self.gain_levels = np.asarray(self.features)
        self.gain_rows = np.asarray(self.capture)
        self.gain = self.adjust.fit_gain(
            (self.start_tick + np.arange(len(self.features))) / HZ, self.features, self.start_tick / HZ)
        if self.vibration is not None:
            self.vibration.fit(np.asarray(self.orientations), self.gain_levels)
        if self.posture is not None:
            self.posture.fit(self.gain_rows, self.gain * self.gain_levels,
                             self.calibration.tangent @ self.calibration.direction)
        if method in SIDEWAYS:
            rest_points = packet_static_level(self.calibration, self.rest_rows)
            self.pose = PoseStepCalibration.fit(
                self.calibration, rest_points, self.rest_rows, self.gain_rows, self.reference_rows, self.gain)
            self.midpoint = pose_midpoint_setup(self.gain_levels, self.first_rest, self.gain)['shift']
        if method in PROFILES:
            self.add_profile(unit(ema(self.reference_rows, 0.12)), self.gain * self.gain_levels)

    def add_profile(self, rest, levels):
        profile = fit_profile(len(self.profiles), self.clock / HZ, rest,
                              np.asarray(self.profile_directions), np.asarray(levels), np.arange(200) / HZ)
        if profile is None:
            raise ValueError('Polar setup needs two complete breaths with a measurable tilt change.')
        self.profiles.append(profile)

    def motion_features(self, clock):
        packet = np.array(self.packet_stamps)
        if self.method == 'control_packet_history':
            return native_history(packet, np.concatenate(self.native_packets), 100, clock, self.calibration)
        return components(self.calibration, packet, np.array(self.packet_means), clock)

    def fit_motion(self, start, clock):
        mapping = self.calibration.projection_matched_parameters()
        self.motion_direction = np.array([1.0, mapping['sideways_weight']])
        points, history = self.motion_features(clock)
        setup = clock >= start
        train = np.flatnonzero(setup)[max(DELAYS):]
        cue = self.cue(200) - 0.5
        static = points @ self.motion_direction
        if self.method == 'control_packet_history':
            self.motion_coef = corrections(history[train], cue[max(DELAYS):], static[train], 0.03)
        else:
            self.motion_coef = np.array(mapping['coefficients'])
            baseline = static + history @ self.motion_coef
            self.kernel = fit_motion_kernel(history, train, cue[max(DELAYS):] - baseline[train], 1, 0.03)
        self.motion_gain, self.motion_center = two_cycle_scale(
            self.motion_values(points[setup], history[setup]), cue)
        if self.motion_gain is None:
            raise ValueError('Paced setup did not give a usable motion scale.')

    def motion_values(self, points, history):
        baseline = points @ self.motion_direction + history @ self.motion_coef
        if self.method != 'control_local_motion' or self.kernel is None:
            return baseline
        scale, centers, weights = self.kernel
        return baseline + motion_kernel(history / scale, centers, 1) @ weights

    def step(self, flat_packet, age):
        stamp = self.clock / HZ
        self.clock += 1
        packet = None
        row = None
        if flat_packet is not None and 0 <= age <= MAX_AGE:
            packet = np.asarray(flat_packet).reshape((-1, 3))
            row = packet[-12:].mean(axis=0) / 1000
            receipt = round(stamp - age, 6)
            new_packet = receipt > getattr(self, 'last_receipt', -np.inf)
            if new_packet:
                self.last_receipt = receipt
                if self.method == 'control_packet_history':
                    if len(packet) != 36:
                        raise ValueError('Completed-packet history needs 36-sample H10 notifications.')
                    self.native_packets.append(packet)
                if (self.phase in {'range', 'rest', 'pace'} or self.method in MOTION) and self.method not in FIXED | PACED.keys() | HARMONIC:
                    self.packet_stamps.append(receipt)
                    self.packet_means.append(row)
                if self.vibration is not None:
                    self.vibration.observe(SimpleNamespace(received_s=receipt, xyz_mg=packet))
        if self.phase != 'trial':
            self.capture.append(row if row is not None else np.full(3, np.nan))
        level = self.read_level(row, packet, stamp)
        return float(level) if level is not None and np.isfinite(level) else None

    def read_level(self, row, packet, stamp):
        method = self.method
        if method in HARMONIC:
            if row is None:
                self.tilt.reset()
                levels = np.full(2, np.nan)
            elif self.phase == 'range':
                return None
            else:
                x, tangent = self.tilt._motion(row)
                levels = np.array([0.5 + x, 0.5 + tangent / self.tilt.span])
            if self.phase == 'pace':
                self.features.append(levels)
                return None
            return self.calibration.step(levels)
        if method in FIXED | PACED.keys() | GRAVITY.keys():
            return self.simple_level(row, packet)
        if self.calibration is None:
            return None
        if method in MOTION:
            if row is None:
                return None
            clock = np.array([stamp]) if method == 'control_packet_history' else np.arange(self.clock) / HZ
            points, history = self.motion_features(clock)
            return 0.5 + self.motion_gain * (self.motion_values(points[-1:], history[-1:])[0] - self.motion_center)
        if method in REPEAT:
            base, anchored = self.calibration.step(row)
            if method in {'control_projection_matched', 'control_repeated_axis'}:
                return self.calibration.projection_matched_level()
            return anchored if method == 'control_repeat_setup_gain' else base
        if method in STAGED:
            levels = self.calibration.step(row)
            return levels[0 if method == 'control_stage_range' else 1]
        pause, parent = self.calibration.step(row)
        if self.phase == 'normal':
            self.features.append(pause)
        if self.phase == 'gain':
            self.features.append(parent)
            if self.vibration is not None:
                self.orientations.append(self.vibration.snapshot())
        if method in PROFILES:
            self.update_profile_orientation(row, parent)
        if method in NORMAL:
            if method == 'control_hold_stable':
                return limit_timing_to_packet(parent, packet_static_level(self.calibration, row))
            return parent
        if self.phase in {'reference', 'mark'}:
            self.features.append(parent)
        if self.phase != 'trial':
            return None
        raw = self.native_level(parent, row, packet)
        adjusted = self.adjust.levels(raw, stamp)[1]
        if method in PROFILES:
            pose = unit(np.median(self.profile_rest, axis=0))
            fit = select_profiles(self.profiles, pose, stamp)
            values = update_levels(np.array([adjusted]), unit(self.profile_orientation)[None] if row is not None
                                   else np.full((1, 3), np.nan), self.profile_rest, self.first_rest,
                                   self.profiles[0], fit, pose)
            return values[0, PROFILE_NAMES.index(PROFILES[method])]
        if self.posture is not None:
            return adjusted - POSTURE[method] * self.posture.step(row, self.gain * raw)
        if method in SIDEWAYS:
            stepped = self.pose.detector.step(stamp, self.pose.sideways(row), adjusted)
            return stepped + (self.midpoint if method == 'control_pose_step_midpoint' else 0)
        return adjusted

    def update_profile_orientation(self, row, parent):
        if row is None:
            self.profile_orientation = None
            direction = np.full(3, np.nan)
        else:
            if self.profile_orientation is None:
                self.profile_orientation = row.copy()
            self.profile_orientation += (-np.expm1(-1 / (0.12 * HZ))) * (row - self.profile_orientation)
            direction = unit(self.profile_orientation)
        if self.phase != 'trial':
            self.profile_directions.append(direction)
        if self.phase == 'profile':
            self.features.append(self.gain * self.native_level(parent, row, None))

    def native_level(self, parent, row, packet):
        if row is None:
            return np.nan
        if self.vibration is not None and self.vibration.coefficient is not None:
            return parent + self.vibration.correction()
        if self.method in PACKET_MEANS:
            length = PACKET_MEANS[self.method]
            if len(packet) >= length:
                return packet_static_level(self.calibration, packet[-length:].mean(axis=0) / 1000)
            return np.nan
        return parent

    def simple_level(self, row, packet):
        if self.phase != 'trial':
            return None
        if row is None:
            self.history.clear()
            return None
        method = self.method
        if method in {'winner_180', 'benchmark-179'}:
            latest = packet[-1] / 1000
            self.history.append((unit(latest) if method == 'winner_180' else latest) @ MOUNT)
            self.history = self.history[-6 * HZ:]
            return 0.5 + (self.history[-1] - np.mean(self.history)) / 0.04
        self.history.append(row)
        rows = np.array(self.history)
        if method == 'winner_183':
            x = unit(ema(rows, 0.2)) @ MOUNT
            return 0.5 + (x[-1] - x[-6 * HZ:].mean()) / 0.04
        if method == 'winner_184':
            return 0.5 + self.recursive(rows)[-1] / self.span
        if method == 'benchmark-181':
            return 0.5 + self.recursive(rows)[-1] / 0.04
        if method == 'benchmark-182':
            orientation = unit(ema(rows, 0.2))
            return 0.5 + rolling_projection(band(orientation, 0.04, 0.45), MOUNT, 16 * HZ)[-1] / 0.04
        if method in PACED:
            return 0.5 + self.fir_features(rows)[-1] @ self.weights / self.span
        seconds, _, gain = GRAVITY[method]
        if self.axis is not None:
            rows = remove_direction(rows, self.axis, self.radius, 1)
        points = (unit(ema(rows, seconds)) @ self.basis - self.center) / self.scale
        return 0.5 + gain * (points[-1] @ self.stance + lag_deltas(points)[-1] @ self.beta)
