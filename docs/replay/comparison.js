import {CONDITIONS, DURATION, MAX_FRAME_AGE_MS, atOrBefore} from './data.js?v=trial-gain';
import {createQuietReplay} from './quiet-windows.js?v=pose-midpoint-v1';

// The released v1 download also contains exploratory methods and detector diagnostics.
const COLUMNS = [
  'vernier_calibrated', 'wave_chest_pca', 'wave_chest_dt_200s', 'wave_chest_dt_20s',
  'wave_bandpass_pca', 'wave_signed_tilt_bandpass', 'wave_rolling_pca',
  'wave_recursive_tangent_pca', 'wave_calibration_fir', 'adr_pca_waveform_scaled',
  'adr_pca_relative_amplitude_scaled', 'adr_axis_mean_difference_scaled',
  'adr_moving_average_difference_scaled', 'adr_axis_difference_magnitude_scaled',
  'phan_score_g', 'phan_threshold_g', 'phan_abs_dx_g', 'phan_abs_dy_g', 'phan_abs_dz_g',
  'phan_bpm', 'phan_breath_events_since_previous_plot',
];
export const CHANNELS = [
  {id: 'vernier_calibrated', group: 'vernier-waveforms', label: 'Vernier belt', controlLabel: 'Measured waveform',
    color: '#247da6', shape: 'M1.5 1.5H10.5V10.5H1.5Z', initial: true},
  {id: 'wave_calibration_fir', group: 'polar-waveforms', label: 'Short-calibration FIR',
    color: '#bb6020', shape: 'M6 .5L7.6 4.4 11.5 6 7.6 7.6 6 11.5 4.4 7.6 .5 6 4.4 4.4Z'},
];
const WINNER_STYLES = [
  ['#aa3e25', 'M2 1L11 6 2 11Z'], ['#927000', 'M6 .5L11.5 6 6 11.5 .5 6Z'],
  ['#a14b68', 'M6 .5L11.5 11H.5Z'], ['#956e32', 'M2 1H10V11H2Z'],
  ['#bc3f3d', 'M6 1A5 5 0 1 1 6 11A5 5 0 1 1 6 1Z'],
  ['#ae5420', 'M4.5 1H7.5V4.5H11V7.5H7.5V11H4.5V7.5H1V4.5H4.5Z'],
];
const WINNER_GROUPS = ['overall', 'other'];
export const HARMONIC_CHANNELS = [
  {id: 'harmonic_guarded', controlLabel: 'With motion guard', color: '#b34377', shape: WINNER_STYLES[5][1]},
  {id: 'harmonic_unguarded', controlLabel: 'Unguarded', color: '#ba5426', shape: WINNER_STYLES[4][1]},
  {id: 'harmonic_off_rate', controlLabel: 'Motion guard and off-rate fallback', color: '#a5790c', shape: WINNER_STYLES[1][1]},
];
export const CONTROL_CHANNELS = [
  {id: 'control_gravity_base', label: 'Tilt without magnitude correction', controlLabel: 'Uncorrected tilt',
    method: 'control-gravity-base', color: '#a76b21', shape: WINNER_STYLES[4][1], initial: true},
  {id: 'control_gravity', label: 'Magnitude correction', method: 'control-gravity',
    color: '#8656aa', shape: WINNER_STYLES[2][1], initial: true},
  {id: 'control_gravity_high', label: 'Magnitude correction · higher gain', controlLabel: 'Correction · higher gain',
    method: 'control-gravity-high', color: '#af3e69', shape: WINNER_STYLES[5][1]},
  {id: 'control_tilt', label: 'Direct tilt', method: 'control-direct-tilt',
    color: '#287f78', shape: WINNER_STYLES[0][1]},
  {id: 'control_tilt_high', label: 'Direct tilt · higher gain', method: 'control-direct-tilt-high',
    color: '#b34f17', shape: WINNER_STYLES[1][1]},
  {id: 'control_gravity_fast', label: 'Magnitude correction · fast smoothing', controlLabel: 'Correction · fast smoothing',
    method: 'control-gravity-fast', color: '#397436', shape: 'M.5 .5H11.5V11.5H.5ZM3.5 3.5V8.5H8.5V3.5Z', initial: true},
  {id: 'control_repeat_setup', label: 'Two-breath setup', method: 'control-repeat-setup',
    color: '#006778', shape: WINNER_STYLES[1][1]},
  {id: 'control_repeat_setup_gain', label: 'Two-breath setup · calibrated gain', method: 'control-repeat-setup-gain',
    color: '#aa394c', shape: WINNER_STYLES[0][1]},
  {id: 'control_projection_matched', label: 'Two-breath setup · matched timing', method: 'control-projection-matched',
    color: '#603a91', shape: WINNER_STYLES[5][1]},
  {id: 'control_packet_history', label: 'Completed-packet history', method: 'control-packet-history',
    color: '#344e85', shape: 'M3.3 1H8.7L11.5 6 8.7 11H3.3L.5 6Z'},
  {id: 'control_local_motion', label: 'Localized motion correction', method: 'control-local-motion',
    color: '#814629', shape: 'M1 3L3 1 6 4 9 1 11 3 8 6 11 9 9 11 6 8 3 11 1 9 4 6Z'},
  {id: 'control_repeated_axis', label: 'Repeated tilt direction', method: 'control-repeated-axis',
    color: '#14665b', shape: 'M1 1L11 6 1 11ZM3.5 4.5V7.5L6.5 6Z'},
  {id: 'control_stage_range', label: 'Rest-adjusted tilt · range midpoint', method: 'control-stage-range',
    color: '#805214', shape: 'M.5 6L4 1H8L11.5 6 8 11H4Z M3 6L5 9H7L9 6 7 3H5Z'},
  {id: 'control_stage_cue', label: 'Rest-adjusted tilt · paced midpoint', method: 'control-stage-cue',
    color: '#684485', shape: 'M1 1H11V4H7.5V11H4.5V4H1Z'},
  {id: 'control_stage_pause', label: 'Rest-adjusted tilt · pause-trained timing', method: 'control-stage-pause',
    color: '#92374b', shape: 'M1 1H4.5V11H1Z M7.5 1H11V11H7.5Z'},
  {id: 'control_stage_normal_center', label: 'Pause-trained tilt · normal-breath midpoint', method: 'control-stage-normal-center',
    color: '#27667b', shape: 'M1 1H4V5H8V1H11V11H8V7H4V11H1Z'},
  {id: 'control_hold_stable', label: 'Tilt with limited timing adjustment', method: 'control-hold-stable',
    color: '#863e21', shape: 'M1 3H4V5H8V3H11V9H8V7H4V9H1Z'},
  {id: 'control_packet_coupling', label: 'Vibration-corrected tilt', method: 'control-packet-coupling',
    color: '#812e75', shape: 'M1 7L4 2L8 7L11 2V5L8 10L4 5L1 10Z'},
  {id: 'control_packet_mean_30ms', label: 'Polar packet mean · 30 ms', method: 'control-packet-mean-30ms',
    color: '#17675b', shape: WINNER_STYLES[1][1]},
  {id: 'control_packet_mean_60ms', label: 'Polar packet mean · 60 ms', method: 'control-packet-mean-60ms',
    color: '#a44128', shape: WINNER_STYLES[5][1]},
  {id: 'control_packet_mean_120ms', label: 'Polar packet mean · 120 ms', method: 'control-packet-mean-120ms',
    color: '#684485', shape: 'M6 0L12 12H0Z M6 4L3 10H9Z'},
  {id: 'control_posture_half', label: 'Posture correction · half', method: 'control-posture-half',
    color: '#15624c', shape: 'M1 1H11V11H1Z M3 3V9H9V3Z'},
  {id: 'control_posture_full', label: 'Posture correction · full', method: 'control-posture-full',
    color: '#9b4635', shape: 'M6 0L12 6L6 12L0 6Z M6 3L3 6L6 9L9 6Z'},
  {id: 'control_setup_median_span', label: 'Multiple Polar setups · median gain', method: 'control-setup-median-span',
    color: '#a44128', shape: WINNER_STYLES[5][1]},
  {id: 'control_setup_consensus_direction', label: 'Multiple Polar setups · shared direction', method: 'control-setup-consensus-direction',
    color: '#15624c', shape: WINNER_STYLES[1][1]},
  {id: 'control_pose_step_half', label: 'Detected sideways step · half correction', method: 'control-pose-step-half',
    color: '#785016', shape: WINNER_STYLES[3][1]},
  {id: 'control_pose_step_midpoint', label: 'Sideways step · fixed midpoint shift', method: 'control-pose-step-midpoint',
    color: '#584a88', shape: 'M6 0L12 6L6 12L0 6Z M6 2.8L2.8 6L6 9.2L9.2 6Z'},
];
const CONTROL_FORMAT = 'respyra-control-traces-v2';
const CONTROL_VERSION = 'pose-midpoint-v1';
const PACKET_MEANS = ['control_packet_mean_30ms', 'control_packet_mean_60ms', 'control_packet_mean_120ms'];
const POSTURE_CORRECTIONS = ['control_posture_half', 'control_posture_full'];
const SETUP_CORRECTIONS = ['control_setup_median_span', 'control_setup_consensus_direction', 'control_pose_step_half', 'control_pose_step_midpoint'];
const CONTROL_SCORES = ['r', 'plv', 'depth_ratio_at_vernier_turns', 'return_ratio_at_vernier_turns', 'level_rmse'];
const TURN_HEIGHT_ERRORS = ['upper_mae_at_vernier_peak', 'lower_mae_at_vernier_trough'];
const REST_GAIN_PARENT = 'control_stage_normal_center';
const REST_GAIN = {id: 'polar_rest_gain', label: 'Live rest + gain', method: 'control-rest-gain',
  color: '#943c19', shape: 'M1 1H4V8H7V5H10V11H1Z'};
const CONTROL_READOUTS = [...CONTROL_CHANNELS, REST_GAIN];
export const ADDITIONAL_RANKED_TRACKERS = [
  ...HARMONIC_CHANNELS.map(channel => ({
    ...channel, method: ['Paced harmonic', channel.controlLabel],
    label: `Paced harmonic · ${channel.controlLabel}`, controlLabel: undefined,
  })),
  ...CONTROL_READOUTS.map(channel => ({...channel, method: ['Fixed-scale Polar', channel.id]})),
];
const REPEAT_SCORES = ['delta_r', 'delta_slope'];
const CUE_CONTROL = {id: 'recorded_cue', label: 'Recorded cue alone', method: 'control-cue-only'};
const REPEAT_CHANNELS = [...CONTROL_CHANNELS,
  {id: 'harmonic_guarded', label: 'Paced harmonic with motion guard', method: 'control-harmonic-guard'},
  CUE_CONTROL,
];
const VISIBLE_WINNERS = 6;
const DEFAULT_WINNERS = 3;
const TARGET = {id: 'target', label: 'Target', color: '#595f63', shape: 'M6 1A5 5 0 1 1 6 11A5 5 0 1 1 6 1Z',
  maxAge: MAX_FRAME_AGE_MS};
const BELT_COLUMN = COLUMNS.indexOf('vernier_calibrated') + 1;
const RECORDINGS = ['Pilot 1', 'Pilot 2', 'Average'];
export const DASH = [[], [8, 5], [2, 5]];
const WIDTH = 800;
const HEIGHT = 170;
const DURATION_MS = DURATION * 1000;
export const MAX_AGE_MS = 250;

function html(tag, className = '', content = '') {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (content) element.textContent = content;
  return element;
}

function svg(tag, attributes) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  return element;
}

function signalSymbol(shape, color) {
  const icon = svg('svg', {viewBox: '0 0 12 12', class: 'comparison-symbol',
    'aria-hidden': 'true', focusable: 'false'});
  icon.append(svg('path', {d: shape, fill: color, 'fill-rule': 'evenodd'}));
  return icon;
}

function readTrialScores(data, total) {
  if (!Array.isArray(data?.columns) || data.columns.length !== CONTROL_SCORES.length
      || CONTROL_SCORES.some((name, i) => data.columns[i] !== name)
      || !Array.isArray(data.trials) || data.trials.length !== total) return null;
  const rows = new Map();
  for (const trial of data.trials) {
    if (!trial || ![1, 2].includes(trial.pilot) || ![5, 6].includes(trial.repeat)
        || !Number.isInteger(trial.number) || trial.number < 1 || trial.number > 36
        || !CONDITIONS.some(([id]) => id === trial.condition)) return null;
    const key = `${trial.pilot}:${trial.condition}:${trial.repeat}`;
    if (rows.has(key) || [...CONTROL_CHANNELS, CUE_CONTROL].some(({id}) => {
      const values = trial.scores?.[id];
      return !Array.isArray(values) || values.length !== CONTROL_SCORES.length
        || values.some(value => value !== null && !Number.isFinite(value));
    })) return null;
    rows.set(key, trial);
  }
  return rows;
}

function readRestGain(data) {
  const keys = [...CONTROL_SCORES, ...TURN_HEIGHT_ERRORS];
  const validScores = scores => keys.every(key => Number.isFinite(scores?.[key]));
  const {pilots, quiet_rest: quiet} = data ?? {};
  if (data?.format !== 'respyra-rest-gain-v1' || data.method !== REST_GAIN.id || data.parent !== REST_GAIN_PARENT
      || !validScores(data.scores) || !Array.isArray(data.trials) || data.trials.length !== 72
      || ![1, 2].every(p => Number.isFinite(pilots?.[p]?.first_rest) && Number.isFinite(pilots[p].gain)
        && pilots[p].gain > 0 && Number.isInteger(pilots[p].gain_setup_trial)
        && pilots[p].gain_setup_trial >= 1 && pilots[p].gain_setup_trial < 36)
      || !Number.isInteger(quiet?.reference_windows) || quiet.reference_windows < 1
      || !Number.isInteger(quiet.covered) || quiet.covered < 0 || quiet.covered > quiet.reference_windows
      || !Number.isInteger(quiet.steady) || quiet.steady < 0 || quiet.steady > quiet.covered
      || (quiet.covered ? !Number.isFinite(quiet.median_level_mae) || quiet.median_level_mae < 0 : quiet.median_level_mae !== null)) {
    throw new Error('Invalid live rest and gain data');
  }
  const trials = new Map(), numbers = new Set();
  for (const trial of data.trials) {
    const {pilot, number, condition, repeat, recent_rest: recent, scores} = trial;
    const key = `${pilot}:${condition}:${repeat}`;
    const order = `${pilot}:${number}`;
    if (![1, 2].includes(pilot) || !Number.isInteger(number) || number < 1 || number > 36
        || !CONDITIONS.some(([id]) => id === condition) || !Number.isInteger(repeat) || repeat < 1 || repeat > 6
        || trials.has(key) || numbers.has(order) || (recent !== null && !Number.isFinite(recent))
        || (number <= pilots[pilot].gain_setup_trial && recent !== null)
        || (repeat >= 5 ? !validScores(scores) || recent === null : scores !== null)) {
      throw new Error('Invalid live rest and gain trial');
    }
    trials.set(key, trial); numbers.add(order);
  }
  return {...data, trials};
}

function adjustedTracks(tracks, key, restGain) {
  const parent = 1 + CONTROL_CHANNELS.findIndex(channel => channel.id === REST_GAIN_PARENT);
  return tracks.map((track, i) => {
    const recent = restGain.trials.get(`${i + 1}:${key}`).recent_rest;
    const {first_rest: fixed, gain} = restGain.pilots[i + 1];
    return track.map(frame => [frame[0], recent === null || frame[parent] === null
      ? null : fixed + gain * (frame[parent] - recent)]);
  });
}

function readProjection(payload, format, columns) {
  if (payload?.format !== format || !Array.isArray(payload.trials) || payload.trials.length !== 36
      || !Array.isArray(payload.columns) || payload.columns.length !== columns.length
      || columns.some((id, index) => payload.columns[index] !== id)) {
    throw new Error('Invalid comparison data');
  }
  const slots = new Map();
  for (const {condition, repeat, tracks} of payload.trials) {
    const key = condition + ':' + repeat;
    if (!CONDITIONS.some(([id]) => id === condition) || !Number.isInteger(repeat) || repeat < 1 || repeat > 6
        || slots.has(key) || !Array.isArray(tracks) || tracks.length !== 2) {
      throw new Error('Invalid comparison trial');
    }
    for (const track of tracks) {
      if (!Array.isArray(track) || !track.length) throw new Error('Empty comparison track');
      let last = -1;
      for (const frame of track) {
        if (!Array.isArray(frame) || frame.length !== columns.length + 1
            || !Number.isInteger(frame[0]) || frame[0] <= last || frame[0] > DURATION_MS
            || frame.slice(1).some(value => value !== null && !Number.isFinite(value))) {
          throw new Error('Invalid comparison sample');
        }
        last = frame[0];
      }
    }
    slots.set(key, tracks);
  }
  return slots;
}

export function readWaveforms(payload) {
  return readProjection(payload, 'respyra-waveforms-v1', COLUMNS);
}

export function readWinnerCatalog(payload) {
  if (payload?.format !== 'respyra-winner-catalog-v1' || !Array.isArray(payload.entries)) {
    throw new Error('Invalid winner catalog');
  }
  const ids = new Set();
  const ranks = new Set();
  for (const {id, group, label, method, legacy, wins, rank} of payload.entries) {
    if (typeof id !== 'string' || ids.has(id) || group !== (rank <= VISIBLE_WINNERS ? 'overall' : 'other')
        || !Number.isInteger(rank) || rank < 1 || rank > payload.entries.length || ranks.has(rank)
        || typeof label !== 'string' || !Array.isArray(method) || method.length !== 2
        || method.some(part => typeof part !== 'string') || typeof legacy !== 'boolean'
        || (legacy ? !COLUMNS.includes(id) : !/^winner_\d+$/.test(id))
        || !Array.isArray(wins) || !wins.length || wins.some(reason => typeof reason !== 'string')) {
      throw new Error('Invalid winner entry');
    }
    ids.add(id);
    ranks.add(rank);
  }
  return payload.entries;
}

let winnerCatalog;
export function loadWinnerCatalog() {
  winnerCatalog ??= fetch(new URL('pilot-winners.json?v=polar-modes', import.meta.url)).then(response => {
    if (!response.ok) throw new Error('Winner catalog unavailable');
    return response.json();
  }).then(readWinnerCatalog).catch(error => {
    winnerCatalog = null;
    throw error;
  });
  return winnerCatalog;
}

function valueAt(track, time, column, maxAge = MAX_AGE_MS) {
  const frame = track[atOrBefore(track, time, row => row[0])];
  return frame && time - frame[0] <= maxAge ? frame[column] : null;
}

function displayLevel(value, gain) {
  return value === null || gain === null ? value : Math.min(1, Math.max(0, 0.5 + gain * (value - 0.5)));
}

function averageAt(tracks, time, column, maxAge, gain = null) {
  const left = displayLevel(valueAt(tracks[0], time, column, maxAge), gain);
  const right = displayLevel(valueAt(tracks[1], time, column, maxAge), gain);
  return left === null || right === null ? null : (left + right) / 2;
}

function seriesFor(tracks, recording, column, maxAge = MAX_AGE_MS, gain = null) {
  if (recording < 2) return tracks[recording].map(frame => [frame[0], displayLevel(frame[column], gain)]);
  // The paired average changes when either pilot contributes a sample or its last sample expires.
  const times = new Set();
  for (const track of tracks) {
    track.forEach(([time], index) => {
      times.add(time);
      const expiry = time + maxAge + 1;
      if (expiry <= DURATION_MS && expiry < (track[index + 1]?.[0] ?? Infinity)) times.add(expiry);
    });
  }
  return [...times].sort((a, b) => a - b).map(time => [time, averageAt(tracks, time, column, maxAge, gain)]);
}

function xAt(time, duration = DURATION) { return time / (duration * 1000) * WIDTH; }

function pathFor(points, yAt, maxAge = MAX_AGE_MS, duration = DURATION) {
  let previous = -Infinity;
  const path = [];
  for (const [time, value] of points) {
    if (value === null) {
      previous = -Infinity;
      continue;
    }
    const x = xAt(time, duration).toFixed(2);
    const y = yAt(value).toFixed(2);
    path.push((time - previous > maxAge ? 'M' : 'L') + x + ' ' + y);
    previous = time;
  }
  return path.join('');
}

function drawPanel(series, gain, controlScale, {duration = DURATION, playback = true, scaleLabel = 'Fixed level scale', allowedBand} = {}) {
  const panel = html('div', 'comparison-panel');
  let [low, high] = controlScale ?? [0, 1];
  for (const {points} of controlScale ? [] : series) {
    for (const [, value] of points) {
      if (value === null) continue;
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  const yAt = value => 5 + (high - value) / (high - low) * (HEIGHT - 10);
  const scale = controlScale ? scaleLabel : gain === null
    ? 'Calibration-scaled level' : 'Participant display level (' + gain + '× gain)';
  const unitLine = html('p', 'comparison-unit', scale + ' · ' + Number(low.toPrecision(3)) + ' to ' + Number(high.toPrecision(3)));
  const label = series.some(trace => trace.id === TARGET.id) ? 'Target, belt, and Polar waveforms' : 'Belt and Polar waveforms';
  const graph = svg('svg', {viewBox: '0 0 ' + WIDTH + ' ' + HEIGHT, preserveAspectRatio: 'none',
    role: 'img', 'aria-label': label + ' over ' + duration + ' seconds. ' + unitLine.textContent});
  graph.classList.add('comparison-graph');
  if (allowedBand) {
    const vertex = (time, value) => xAt(time, duration).toFixed(2) + ',' + yAt(value).toFixed(2);
    const upper = allowedBand.map(([time, , high]) => vertex(time, high));
    const lower = allowedBand.map(([time, low]) => vertex(time, low)).reverse();
    graph.append(svg('polygon', {class: 'quiet-packet-band', points: upper.concat(lower).join(' '), 'aria-hidden': 'true'}));
  }
  const axisSeconds = [0, 1, 2, 3, 4].map(quarter => quarter * duration / 4);
  for (const time of axisSeconds) {
    const x = xAt(time * 1000, duration);
    graph.append(svg('line', {x1: x, x2: x, y1: 0, y2: HEIGHT, class: 'comparison-gridline'}));
  }
  if (controlScale) {
    for (const level of [0, 1]) {
      if (level < low || level > high) continue;
      const y = yAt(level);
      graph.append(svg('line', {x1: 0, x2: WIDTH, y1: y, y2: y, class: 'comparison-setup-line', 'data-level': level}));
    }
  }
  for (const {points, color, recording, id, maxAge, dashOffset = 0} of series) {
    graph.append(svg('path', {d: pathFor(points, yAt, maxAge, duration), stroke: color,
      'stroke-dasharray': DASH[recording].join(' '), 'stroke-dashoffset': dashOffset,
      'data-signal': id, 'data-recording': recording}));
  }
  const cursor = svg('line', {x1: 0, x2: 0, y1: 0, y2: HEIGHT, class: 'comparison-cursor'});
  if (playback) graph.append(cursor);
  const plot = html('div', 'comparison-plot');
  plot.append(graph);
  for (const trace of playback ? series : []) {
    const {id, shape, color} = trace;
    const marker = signalSymbol(shape, color);
    marker.classList.add('comparison-marker');
    marker.dataset.signal = id;
    plot.append(marker);
    trace.marker = marker;
  }
  const axis = html('div', 'comparison-axis');
  axis.setAttribute('aria-hidden', 'true');
  for (const time of axisSeconds) axis.append(html('span', '', time + ' s'));
  panel.append(unitLine, plot, axis);
  return {panel, cursor, series, yAt, low, high};
}

export function createComparison(onChange) {
  const quietReplay = createQuietReplay(CONTROL_CHANNELS, CHANNELS[0], drawPanel);
  const controls = document.getElementById('comparison-fields');
  const charts = document.getElementById('comparison-charts');
  const controlKey = document.getElementById('control-chart-key');
  const recordingKey = document.getElementById('control-chart-recordings');
  const keyItems = [CHANNELS[0], ...CONTROL_READOUTS].map(channel => {
    const item = html('li');
    item.append(signalSymbol(channel.shape, channel.color), html('span', 'comparison-label', channel.label));
    controlKey.querySelector('ul').append(item);
    return [channel.id, item];
  });
  const message = document.getElementById('comparison-status');
  const readout = document.getElementById('comparison-values');
  const details = document.getElementById('comparison-details');
  const winnerStatus = document.getElementById('winner-status');
  const topWinners = document.getElementById('polar-waveforms');
  const otherWinners = document.getElementById('other-winners');
  const otherFields = document.getElementById('other-polar-waveforms');
  const otherSummary = otherWinners.querySelector('summary');
  const controlToggle = document.getElementById('control-view');
  const controlRows = document.getElementById('control-scores-rows');
  const controlStatus = document.getElementById('control-scores-status');
  if (location.hash === '#uncued-change-scores') document.getElementById('uncued-change-scores').open = true;
  const trialScore = document.getElementById('control-trial-score');
  let controlScale = null;
  let trialScores = null;
  let scoreLoad = null;
  let restGain = null, restGainLoad = null, restGainFailed = false;
  let updateRestGainRow = null;
  details.addEventListener('toggle', onChange);
  const fields = [];
  const winnerColumns = new Map();
  const winnerTracks = new Map();
  const pending = new Set();
  const failures = new Set();
  let winnerCount = ADDITIONAL_RANKED_TRACKERS.length;
  let winnerRanks = new Map();
  let filtered = false;

  function showOtherSummary() {
    if (otherWinners.hidden) return;
    const selected = otherWinners.querySelectorAll('label:not([hidden]) input:checked').length;
    const title = filtered || winnerRanks.size === winnerCount
      ? `Ranks ${VISIBLE_WINNERS + 1}–${winnerRanks.size}` : 'More Polar waveforms';
    otherSummary.textContent = title + (selected ? ` · ${selected} selected` : '');
  }

  function addField(channel, bio = false) {
    const {id, group, label: name, controlLabel = name, color, shape, initial, wins} = channel;
    const label = html('label');
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.checked = Boolean(initial);
    box.value = id;
    if (wins) {
      label.title = wins.join(' · ');
      box.setAttribute('aria-description', label.title);
    }
    box.addEventListener('change', () => { showOtherSummary(); loadSelectedWinners(); onChange(); });
    const position = html('span', 'winner-position');
    position.hidden = true;
    label.append(box, signalSymbol(shape, color), position, html('span', 'comparison-label', controlLabel));
    document.getElementById(group).append(label);
    fields.push({channel, box, label, position, bio});
  }
  for (const channel of CHANNELS) addField(channel);
  winnerColumns.set('harmonic', HARMONIC_CHANNELS.map(channel => channel.id));
  winnerColumns.set('control', CONTROL_CHANNELS.map(channel => channel.id));
  for (const [source, channels] of [['harmonic', HARMONIC_CHANNELS], ['control', CONTROL_READOUTS]]) {
    channels.forEach((channel, index) => {
      const ranked = ADDITIONAL_RANKED_TRACKERS.find(candidate => candidate.id === channel.id);
      const trace = {source, column: index + 1, dashOffset: index * 2};
      addField({...ranked, ...trace, group: topWinners.id, initial: source === 'harmonic'});
      if (source === 'control') addField({...channel, ...trace, group: 'control-waveforms'}, true);
    });
  }
  const inView = ({channel, bio}) => channel.id === CHANNELS[0].id || bio === controlToggle.checked;

  function setWinners(entries) {
    winnerCount = entries.length + ADDITIONAL_RANKED_TRACKERS.length;
    const fallback = fields.findIndex(({channel}) => channel.id === 'wave_calibration_fir');
    if (fallback >= 0 && !entries.some(entry => entry.id === fields[fallback].channel.id)) {
      fields[fallback].label.remove();
      fields.splice(fallback, 1);
    }
    for (const group of WINNER_GROUPS) {
      winnerColumns.set(group, entries.filter(entry => entry.group === group && !entry.legacy).map(entry => entry.id));
    }
    for (const [index, {id, group, label, legacy, wins}] of entries.entries()) {
      const existing = fields.find(field => field.channel.id === id);
      if (existing) {
        existing.label.title = wins.join(' · ');
        existing.box.setAttribute('aria-description', existing.label.title);
      } else {
        const style = index % WINNER_STYLES.length;
        const [, shape] = WINNER_STYLES[style];
        const [color] = WINNER_STYLES[(style + Math.floor(index / WINNER_STYLES.length)) % WINNER_STYLES.length];
        const source = legacy ? null : group;
        const column = (legacy ? COLUMNS : winnerColumns.get(group)).indexOf(id) + 1;
        addField({id, group: topWinners.id, label, color, shape, source, column, wins});
      }
    }
  }

  function setWinnerRanks(ranks, visibleOnly = false) {
    if (!winnerCount || (visibleOnly === filtered && ranks.size === winnerRanks.size &&
        [...ranks].every(([id, rank]) => winnerRanks.get(id) === rank))) return;
    filtered = visibleOnly;
    winnerRanks = ranks;
    const rankFor = ({channel}) => channel.group === 'vernier-waveforms' ? 0 : ranks.get(channel.id) ?? winnerCount + 1;
    fields.sort((a, b) => rankFor(a) - rankFor(b));
    for (const {channel, label, position, bio} of fields.slice(1)) {
      if (bio) continue;
      const rank = ranks.get(channel.id);
      position.textContent = rank ? `${rank}.` : '';
      position.hidden = !rank;
      label.hidden = filtered && !rank;
      (rank && rank <= VISIBLE_WINNERS ? topWinners : otherFields).append(label);
    }
    otherWinners.hidden = !otherFields.querySelector('label:not([hidden])');
    showOtherSummary();
    onChange();
  }

  function showWinnerStatus() {
    winnerStatus.textContent = pending.size ? 'Loading the selected waveforms…'
      : failures.size ? 'Some waveforms could not load. Select a waveform again to retry.' : '';
    winnerStatus.hidden = !winnerStatus.textContent;
  }

  function waveformRow({label, method}) {
    const row = html('tr');
    const name = html('th');
    name.scope = 'row';
    const link = html('a', '', label);
    link.href = '#' + method;
    name.append(link);
    row.append(name);
    return row;
  }

  function showRestChanges(changes) {
    const status = document.getElementById('uncued-change-status');
    const table = document.getElementById('uncued-change-table');
    const groups = ['small', 'large'];
    const valid = changes?.window_seconds === 4 && changes.endpoint_ticks === 5
      && changes.thresholds?.small === 0.05 && changes.thresholds.large === 0.20
      && Number.isInteger(changes.reference_windows) && changes.reference_windows >= 0
      && groups.every(group => Number.isInteger(changes.opportunities?.[group]) && changes.opportunities[group] >= 0)
      && changes.opportunities.small + changes.opportunities.large <= changes.reference_windows;
    if (!valid) {
      status.textContent = 'Uncued movement scores are unavailable.';
      table.hidden = true;
      return;
    }
    const rows = [...CONTROL_CHANNELS, CUE_CONTROL].map(channel => {
      const row = waveformRow(channel);
      for (const group of groups) {
        const total = changes.opportunities[group];
        const result = changes.methods?.[channel.id]?.[group];
        let count = 'Unavailable', gain = 'Unavailable';
        if (channel.id === CUE_CONTROL.id) {
          count = gain = 'No cue';
        } else if (Number.isInteger(result?.covered) && result.covered >= 0 && result.covered <= total
            && Number.isInteger(result.correct) && result.correct >= 0 && result.correct <= result.covered) {
          count = `${result.correct} / ${total}`;
          if (result.covered < total) count += ` (${result.covered} measured)`;
          if (result.covered && Number.isFinite(result.median_gain)) {
            gain = (result.median_gain > 0 ? '+' : '') + result.median_gain.toFixed(3);
          }
        }
        row.append(html('td', '', count), html('td', '', gain));
      }
      return row;
    });
    document.getElementById('uncued-change-caption').textContent =
      `${changes.opportunities.small} small changes and ${changes.opportunities.large} larger changes across both pilots`;
    document.getElementById('uncued-change-rows').replaceChildren(...rows);
    status.textContent = '';
    table.hidden = false;
  }

  function showControlScores(payload) {
    const [low, high] = payload.scale ?? [];
    if (!Number.isFinite(low) || !Number.isFinite(high) || low >= 0 || high <= 1
        || !Number.isInteger(payload.reserved_trials) || CONTROL_SCORES.some(key => !Number.isFinite(payload.cue_scores?.[key]))
        || CONTROL_CHANNELS.some(({id}) => CONTROL_SCORES.some(key => !Number.isFinite(payload.scores?.[id]?.[key])))) {
      throw new Error('Invalid control scores');
    }
    function quietCells(id) {
      if (id === CUE_CONTROL.id) return [html('td', '', 'No cue'), html('td', '', 'No cue')];
      const isRestGain = id === REST_GAIN.id;
      const total = isRestGain ? restGain.quiet_rest.reference_windows : payload.quiet_rest?.reference_windows;
      const result = isRestGain ? restGain.quiet_rest : payload.quiet_rest?.methods?.[id];
      if (!Number.isInteger(total) || total < 1 || !Number.isInteger(result?.covered)
          || result.covered < 0 || result.covered > total || !Number.isInteger(result.steady)
          || result.steady < 0 || result.steady > result.covered) {
        return [html('td', '', 'Unavailable'), html('td', '', 'Unavailable')];
      }
      const count = html('td');
      const tally = `${result.steady} / ${total}`;
      if (isRestGain) count.textContent = tally;
      else count.append(quietReplay.countLink(id, tally));
      if (result.covered < total) count.append(` (${result.covered} measured)`);
      const error = result.median_level_mae;
      return [count, html('td', '', Number.isFinite(error) ? error.toFixed(3) : 'Unavailable')];
    }
    function scoreRows(channels, scores, keys, showTrialCount = false) {
      return channels.map(channel => {
        const {id} = channel;
        const row = waveformRow(channel);
        row.append(...keys.map(key => {
          const value = scores[id][key];
          return html('td', '', value === null ? 'Undefined' : value.toFixed(3));
        }));
        if (showTrialCount) {
          for (const key of TURN_HEIGHT_ERRORS) {
            const error = scores[id][key];
            row.append(html('td', '', Number.isFinite(error) && error >= 0 ? error.toFixed(3) : 'Unavailable'));
          }
          const correlations = id === REST_GAIN.id
            ? [...restGain.trials.values()].filter(trial => trial.scores).map(trial => trial.scores.r)
            : trialScores && [...trialScores.values()].map(trial => trial.scores[id][0]);
          const reached = correlations?.filter(r => r >= 0.90).length;
          row.append(...quietCells(id), html('td', '', correlations ? `${reached} / ${correlations.length}` : 'Unavailable'));
        }
        return row;
      });
    }
    trialScores = readTrialScores(payload.trial_scores, payload.reserved_trials);
    const quietTotal = payload.quiet_rest?.reference_windows;
    document.getElementById('control-scores-caption').textContent =
      payload.reserved_trials + ' reserved paced trials' + (Number.isInteger(quietTotal) ? ` · ${quietTotal} low, steady Vernier windows in uncued rest` : '');
    controlScale = [low, high];
    controlRows.replaceChildren(...scoreRows(CONTROL_CHANNELS, payload.scores, CONTROL_SCORES, true),
      ...scoreRows([CUE_CONTROL], {recorded_cue: payload.cue_scores}, CONTROL_SCORES, true));
    const restRow = waveformRow(REST_GAIN);
    controlRows.lastElementChild.before(restRow);
    updateRestGainRow = () => {
      if (restGain) {
        restRow.replaceWith(...scoreRows([REST_GAIN], {[REST_GAIN.id]: restGain.scores}, CONTROL_SCORES, true));
        updateRestGainRow = null;
      } else {
        if (restRow.cells.length === 1) restRow.append(html('td'));
        const status = restRow.cells[1];
        status.colSpan = 10;
        status.textContent = restGainFailed ? 'Live rest and gain scores could not load.' : 'Loading live rest and gain scores…';
      }
    };
    updateRestGainRow();
    document.getElementById('control-scores').hidden = false;
    showRestChanges(payload.rest_changes);
    const repeats = payload.repeat_differences;
    if (!Number.isInteger(repeats?.pairs) || !Number.isInteger(repeats.scored_ticks)
        || REPEAT_CHANNELS.some(({id}) => REPEAT_SCORES.some(key => {
          const value = repeats.scores?.[id]?.[key];
          return value !== null && !Number.isFinite(value);
        }))) {
      controlStatus.textContent = 'Scores for changes between attempts are unavailable.';
      return;
    }
    document.getElementById('control-repeat-caption').textContent =
      `${repeats.pairs} pairs of trials · ${repeats.scored_ticks.toLocaleString('en')} matched sample times`;
    document.getElementById('control-repeat-rows').replaceChildren(...scoreRows(REPEAT_CHANNELS, repeats.scores, REPEAT_SCORES));
    document.getElementById('control-repeat-scores').hidden = false;
    controlStatus.textContent = '';
  }

  async function loadWinners(group, columns) {
    pending.add(group);
    failures.delete(group);
    showWinnerStatus();
    try {
      const version = group === 'control' ? CONTROL_VERSION : group === 'harmonic' ? 'harmonic-plots' : 'polar-modes';
      const response = await fetch(new URL(`pilot-winners-${group}.json?v=${version}`, import.meta.url));
      if (!response.ok) throw new Error('Winner waveforms unavailable');
      const payload = await response.json();
      const format = group === 'control' ? CONTROL_FORMAT : 'respyra-winner-traces-v1';
      const tracks = readProjection(payload, format, columns);
      winnerTracks.set(group, tracks);
    } catch {
      failures.add(group);
    } finally {
      pending.delete(group);
      showWinnerStatus();
      onChange();
    }
  }

  function loadSelectedWinners() {
    for (const [group, columns] of winnerColumns) {
      if (!columns.length || winnerTracks.has(group) || pending.has(group)) continue;
      if (fields.some(field => field.box.checked && field.channel.source === group && inView(field))) {
        loadWinners(group, columns);
      }
    }
  }

  function select(selection) {
    const selectingLeaders = selection === 'leaders';
    for (const field of fields) {
      const {box, channel, label, bio} = field;
      if (selectingLeaders ? bio : selection !== 'default' && !inView(field)) continue;
      if (selection === 'all' && label.hidden) continue;
      if (selection === 'default' || selectingLeaders) {
        const keepInitial = bio || channel.id === CHANNELS[0].id || !winnerRanks.size;
        const leader = keepInitial ? Boolean(channel.initial) : winnerRanks.get(channel.id) <= DEFAULT_WINNERS;
        box.checked = leader || (selectingLeaders && box.checked);
      } else {
        box.checked = selection === 'all'
          || (selection === 'harmonic' && (channel.source === 'harmonic' || channel.id === CHANNELS[0].id));
      }
    }
    showOtherSummary();
    loadSelectedWinners();
  }
  function selectRanked(readouts) {
    const selected = new Set(readouts);
    selected.delete(CHANNELS[0].id);
    if (fields.some(({channel, bio}) => !bio && selected.has(channel.id))) {
      for (const {channel, box, bio} of fields) {
        if (!bio) box.checked = selected.has(channel.id) || channel.id === CHANNELS[0].id;
      }
      if (readouts.some(id => winnerRanks.get(id) > VISIBLE_WINNERS)) otherWinners.open = true;
      showOtherSummary();
      loadSelectedWinners();
    }
  }
  function loadControl(readouts = []) {
    const selected = new Set(readouts);
    if (CONTROL_READOUTS.some(channel => selected.has(channel.id))) {
      for (const {channel, box, bio} of fields) {
        if (bio) box.checked = selected.has(channel.id);
      }
    }
    fields.find(({channel}) => channel.id === 'vernier_calibrated').box.checked = true;
    loadControlScores();
    if (!winnerTracks.has('control') && !pending.has('control')) loadWinners('control', winnerColumns.get('control'));
  }
  function loadControlScores() {
    if (!restGainLoad) {
      restGainFailed = false;
      restGainLoad = fetch(new URL('pilot-rest-gain.json?v=rest-gain', import.meta.url)).then(response => {
        if (!response.ok) throw new Error('Live rest and gain data unavailable');
        return response.json();
      }).then(payload => { restGain = readRestGain(payload); }).catch(() => {
        restGainFailed = true;
        restGainLoad = null;
      }).finally(() => { updateRestGainRow?.(); onChange(); });
    }
    if (scoreLoad) return;
    scoreLoad = fetch(new URL('pilot-control-scores.json?v=' + CONTROL_VERSION, import.meta.url)).then(response => {
      if (!response.ok) throw new Error('Control scores unavailable');
      return response.json();
    }).then(showControlScores).catch(() => {
      scoreLoad = null;
      controlStatus.textContent = 'Bio-responsiveness scores could not load.';
      showRestChanges(null);
    }).finally(onChange);
  }
  for (const [id, selection] of [['comparison-select-all', 'all'], ['comparison-clear', 'none']]) {
    document.getElementById(id).addEventListener('click', () => { select(selection); onChange(); });
  }

  let slots;
  let beltLow = 0;
  let beltHigh = 1;
  let failed = false;
  let signature = '';
  let chart = null;
  let lastReadout = -1;

  function setData(payload) {
    slots = readWaveforms(payload);
    beltLow = 0;
    beltHigh = 1;
    for (const tracks of slots.values()) {
      for (const track of tracks) {
        for (const frame of track) {
          const value = frame[BELT_COLUMN];
          if (value === null) continue;
          beltLow = Math.min(beltLow, value);
          beltHigh = Math.max(beltHigh, value);
        }
      }
    }
  }

  function beltPose(key, time, recording) {
    const tracks = slots?.get(key);
    if (!tracks || recording < 0) return null;
    const value = recording === 2 ? averageAt(tracks, time, BELT_COLUMN) : valueAt(tracks[recording], time, BELT_COLUMN);
    // Keep a common scale across trials and pilots, including breaths outside calibration.
    return value === null ? null : (value - beltLow) / (beltHigh - beltLow);
  }
  function fail() { failed = true; }
  function firstSampleTime(key) {
    const tracks = slots?.get(key);
    return tracks ? Math.max(...tracks.map(track => track[0][0])) : 0;
  }

  function trialScoreText(key, recordings, selected, series) {
    if (!trialScores) return 'Individual-trial scores are unavailable.';
    const [condition, repeat] = key.split(':');
    if (Number(repeat) < 5) return `This is repeat ${repeat}. Individual-trial scores cover reserved repeats 5 and 6.`;
    const methods = selected.filter(channel => channel.source === 'control');
    if (recordings.length !== 1 || recordings[0] === 2 || methods.length !== 1) {
      return 'For an individual-trial score, select one Polar waveform and either Pilot 1 or Pilot 2.';
    }
    const pilot = recordings[0] + 1;
    const method = methods[0];
    if (!series.some(trace => trace.id === method.id)) return '';
    const trial = trialScores.get(`${pilot}:${key}`);
    if (!trial) return 'Individual-trial scores are unavailable.';
    const [, breathing, target] = CONDITIONS.find(([id]) => id === condition);
    if (method.id === REST_GAIN.id && !restGain) return 'Live rest and gain scores are unavailable.';
    const values = method.id === REST_GAIN.id
      ? CONTROL_SCORES.map(score => restGain.trials.get(`${pilot}:${key}`).scores[score]) : trial.scores[method.id];
    const [r, plv, rise, fall, rmse] = values.map(value => value === null ? 'unavailable' : value.toFixed(3));
    return `Pilot ${pilot}, recorded trial ${trial.number} · ${breathing} · ${target} · repeat ${repeat}. `
      + `${method.label} against Vernier · r ${r} · PLV ${plv} · rise gain ${rise} · fall gain ${fall} · level RMSE ${rmse} setup spans.`;
  }

  function render(key, position, recordings, published, playing, targetTracks, gain) {
    const tracks = published && slots?.get(key);
    const useControl = controlToggle.checked;
    const selected = fields.filter(field => field.box.checked && inView(field)).map(({channel}) => channel);
    const next = [key, recordings.join(','), selected.map(channel => channel.id).join(','),
      Boolean(tracks), published, failed, Boolean(targetTracks), gain, useControl, Boolean(controlScale),
      Boolean(restGain), restGainFailed, ...winnerTracks.keys()].join('|');
    if (next !== signature) {
      signature = next;
      lastReadout = -1;
      controls.hidden = !tracks;
      const series = tracks && (!useControl || controlScale) ? selected.flatMap(channel => {
        let source = channel.source ? winnerTracks.get(channel.source)?.get(key) : tracks;
        if (!source) return [];
        let column = channel.column ?? COLUMNS.indexOf(channel.id) + 1;
        if (channel.id === REST_GAIN.id) {
          if (!restGain) return [];
          source = adjustedTracks(source, key, restGain);
          column = 1;
        }
        const symbol = new Path2D(channel.shape);
        return recordings.map(recording => ({
          ...channel, symbol, recording, points: seriesFor(source, recording, column, MAX_AGE_MS, gain),
        }));
      }) : [];
      if (series.length && targetTracks) {
        const withinTrial = targetTracks.map(track => track.slice(0, atOrBefore(track, DURATION_MS, frame => frame[0]) + 1));
        series.unshift(...recordings.map(recording => ({
          ...TARGET, recording, points: seriesFor(withinTrial, recording, 1, TARGET.maxAge),
        })));
      }
      chart = series.length ? drawPanel(series, gain, useControl ? controlScale : null) : null;
      charts.replaceChildren(...(chart ? [chart.panel] : []));
      trialScore.textContent = useControl && chart ? trialScoreText(key, recordings, selected, series) : '';
      trialScore.hidden = !trialScore.textContent;
      controlKey.hidden = !useControl || !chart;
      if (!controlKey.hidden) {
        const ids = new Set(series.map(trace => trace.id));
        for (const [id, item] of keyItems) item.hidden = !ids.has(id);
        recordingKey.textContent = recordings.map(i => ['Pilot 1 · solid', 'Pilot 2 · dashed', 'Average of both pilots · dotted'][i]).join(' / ');
      }
      readout.replaceChildren();
      details.hidden = !chart;
      let status = '';
      if (!published) status = 'Waveform comparisons are available for the published pilot recordings.';
      else if (failed) status = 'The comparison data could not be loaded.';
      else if (!tracks) status = 'Loading waveform comparisons.';
      else if (useControl && !controlScale) status = scoreLoad
        ? 'Loading the fixed level scale.' : 'The fixed level scale could not load. Reopen this view to retry.';
      else if (selected.some(channel => channel.id === REST_GAIN.id) && !restGain) {
        status = restGainFailed ? 'Live rest and gain data could not load. Reopen this view to retry.' : 'Loading live rest and gain data.';
      }
      else if (!chart) status = 'Select a waveform and a recording in Display settings to compare.';
      else if (series.some(trace => trace.source === 'harmonic' && trace.points.every(([, value]) => value === null))) {
        status = 'Paced harmonic traces start after each pilot’s setup trial. The average requires a trace from both pilots.';
      }
      else if (series.some(trace => trace.id === REST_GAIN.id && trace.points.every(([, value]) => value === null))) {
        status = `Live rest + gain starts after recorded trial ${restGain.pilots[1].gain_setup_trial} for Pilot 1 and trial ${restGain.pilots[2].gain_setup_trial} for Pilot 2. The average requires a calibrated trace from both pilots.`;
      }
      else if (series.some(trace => PACKET_MEANS.includes(trace.id) && trace.points.every(([, value]) => value === null))) {
        status = 'Packet averages need completed Polar setup, a marked rest, and fresh packets.';
      }
      else if (series.some(trace => POSTURE_CORRECTIONS.includes(trace.id) && trace.points.every(([, value]) => value === null))) {
        status = 'Posture corrections need completed Polar setup and a marked rest. The average requires a trace from both pilots.';
      }
      else if (series.some(trace => SETUP_CORRECTIONS.includes(trace.id) && trace.points.every(([, value]) => value === null))) {
        status = 'These recalibration traces need a completed Polar setup and a marked rest. The average requires a trace from both pilots.';
      }
      else if (series.some(trace => trace.id === 'control_packet_coupling' && trace.points.every(([, value]) => value === null))) {
        status = 'Vibration-corrected tilt starts after the recorded gain setup. The average requires a trace from both pilots.';
      }
      else if (series.some(trace => trace.id === 'control_stage_normal_center' && trace.points.every(([, value]) => value === null))) {
        status = 'The normal-breath midpoint starts after recorded trial 7 for Pilot 1 and trial 1 for Pilot 2. The average requires a trace from both pilots.';
      }
      message.textContent = status;
    }
    if (!chart) return null;
    const x = xAt(position);
    chart.cursor.setAttribute('x1', x);
    chart.cursor.setAttribute('x2', x);
    for (const trace of chart.series) {
      trace.index = atOrBefore(trace.points, position, row => row[0]);
      const point = trace.points[trace.index];
      trace.level = point && position - point[0] <= (trace.maxAge ?? MAX_AGE_MS) ? point[1] : null;
      trace.marker.classList.toggle('comparison-marker-visible', trace.level !== null);
      if (trace.level !== null) {
        trace.marker.style.left = (point[0] / DURATION_MS * 100) + '%';
        trace.marker.style.top = (chart.yAt(trace.level) / HEIGHT * 100) + '%';
      }
    }
    const sample = playing ? Math.floor(position / 100) * 100 : position;
    if (details.open && sample !== lastReadout) {
      lastReadout = sample;
      readout.replaceChildren(...chart.series.map(({label, recording, level}) =>
        html('li', '', RECORDINGS[recording] + ' · ' + label + ' · ' + (level === null ? '—' : Number(level.toPrecision(5))))));
    }
    return chart;
  }
  return {render, setData, setWinners, setWinnerRanks, fail, select, selectRanked, loadControl, loadControlScores, firstSampleTime, beltPose,
    get ready() { return Boolean(slots); }};
}
