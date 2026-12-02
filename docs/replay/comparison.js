import {CONDITIONS, DURATION, MAX_FRAME_AGE_MS, atOrBefore} from './data.js?v=trial-gain';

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
    color: '#bb6020', shape: 'M6 .5L7.6 4.4 11.5 6 7.6 7.6 6 11.5 4.4 7.6 .5 6 4.4 4.4Z', initial: true},
  {id: 'wave_signed_tilt_bandpass', group: 'polar-waveforms', label: 'Signed tilt · bandpass',
    color: '#bd4d3e', shape: 'M2 1L11 6 2 11Z'},
  {id: 'wave_recursive_tangent_pca', group: 'polar-waveforms', label: 'Recursive tangent PCA',
    color: '#927000', shape: 'M6 .5L11.5 6 6 11.5 .5 6Z'},
];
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

export function readWaveforms(payload) {
  if (payload?.format !== 'respyra-waveforms-v1' || !Array.isArray(payload.trials) || payload.trials.length !== 36
      || !Array.isArray(payload.columns) || payload.columns.length !== COLUMNS.length
      || COLUMNS.some((id, index) => payload.columns[index] !== id)) {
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
        if (!Array.isArray(frame) || frame.length !== COLUMNS.length + 1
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

function xAt(time) { return time / DURATION_MS * WIDTH; }

function pathFor(points, yAt, maxAge = MAX_AGE_MS) {
  let previous = -Infinity;
  const path = [];
  for (const [time, value] of points) {
    if (value === null) {
      previous = -Infinity;
      continue;
    }
    const x = xAt(time).toFixed(2);
    const y = yAt(value).toFixed(2);
    path.push((time - previous > maxAge ? 'M' : 'L') + x + ' ' + y);
    previous = time;
  }
  return path.join('');
}

function drawPanel(series, gain) {
  const panel = html('div', 'comparison-panel');
  let low = 0;
  let high = 1;
  for (const {points} of series) {
    for (const [, value] of points) {
      if (value === null) continue;
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  const yAt = value => 5 + (high - value) / (high - low) * (HEIGHT - 10);
  const scale = gain === null ? 'Calibration-scaled level' : 'Participant display level (' + gain + '× gain)';
  const unitLine = html('p', 'comparison-unit', scale + ' · ' + Number(low.toPrecision(3)) + ' to ' + Number(high.toPrecision(3)));
  const label = series.some(trace => trace.id === TARGET.id) ? 'Target, belt, and Polar waveforms' : 'Belt and Polar waveforms';
  const graph = svg('svg', {viewBox: '0 0 ' + WIDTH + ' ' + HEIGHT, preserveAspectRatio: 'none',
    role: 'img', 'aria-label': label + ' over 40 seconds. ' + unitLine.textContent});
  graph.classList.add('comparison-graph');
  for (const time of [0, 10000, 20000, 30000, DURATION_MS]) {
    const x = xAt(time);
    graph.append(svg('line', {x1: x, x2: x, y1: 0, y2: HEIGHT, class: 'comparison-gridline'}));
  }
  for (const {points, color, recording, id, maxAge} of series) {
    graph.append(svg('path', {d: pathFor(points, yAt, maxAge), stroke: color,
      'stroke-dasharray': DASH[recording].join(' '), 'data-signal': id, 'data-recording': recording}));
  }
  const cursor = svg('line', {x1: 0, x2: 0, y1: 0, y2: HEIGHT, class: 'comparison-cursor'});
  graph.append(cursor);
  const plot = html('div', 'comparison-plot');
  plot.append(graph);
  for (const trace of series) {
    const {id, shape, color} = trace;
    const marker = signalSymbol(shape, color);
    marker.classList.add('comparison-marker');
    marker.dataset.signal = id;
    plot.append(marker);
    trace.marker = marker;
  }
  const axis = html('div', 'comparison-axis');
  axis.setAttribute('aria-hidden', 'true');
  for (const time of [0, 10, 20, 30, DURATION]) axis.append(html('span', '', time + ' s'));
  panel.append(unitLine, plot, axis);
  return {panel, cursor, series, yAt, low, high};
}

export function createComparison(onChange) {
  const controls = document.getElementById('comparison-fields');
  const charts = document.getElementById('comparison-charts');
  const message = document.getElementById('comparison-status');
  const readout = document.getElementById('comparison-values');
  const details = document.getElementById('comparison-details');
  details.addEventListener('toggle', onChange);
  const fields = CHANNELS.map(({id, group, label: name, controlLabel = name, color, shape, initial}) => {
    const label = html('label');
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.checked = Boolean(initial);
    box.value = id;
    box.addEventListener('change', onChange);
    label.append(box, signalSymbol(shape, color), html('span', '', controlLabel));
    document.getElementById(group).append(label);
    return box;
  });

  function select(selection) {
    fields.forEach((box, i) => {
      box.checked = selection === 'default' ? Boolean(CHANNELS[i].initial) : selection === 'all';
    });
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

  function render(key, position, recordings, published, playing, targetTracks, gain) {
    const tracks = published && slots?.get(key);
    const selected = CHANNELS.filter((_, i) => fields[i].checked);
    const next = [key, recordings.join(','), selected.map(channel => channel.id).join(','),
      Boolean(tracks), published, failed, Boolean(targetTracks), gain].join('|');
    if (next !== signature) {
      signature = next;
      lastReadout = -1;
      controls.hidden = !tracks;
      const series = tracks ? selected.flatMap(channel => {
        const column = COLUMNS.indexOf(channel.id) + 1;
        const symbol = new Path2D(channel.shape);
        return recordings.map(recording => ({
          ...channel, symbol, recording, points: seriesFor(tracks, recording, column, MAX_AGE_MS, gain),
        }));
      }) : [];
      if (series.length && targetTracks) {
        const withinTrial = targetTracks.map(track => track.slice(0, atOrBefore(track, DURATION_MS, frame => frame[0]) + 1));
        series.unshift(...recordings.map(recording => ({
          ...TARGET, recording, points: seriesFor(withinTrial, recording, 1, TARGET.maxAge),
        })));
      }
      chart = series.length ? drawPanel(series, gain) : null;
      charts.replaceChildren(...(chart ? [chart.panel] : []));
      readout.replaceChildren();
      details.hidden = !chart;
      let status = '';
      if (!published) status = 'Waveform comparisons are available for the published pilot recordings.';
      else if (failed) status = 'The comparison data could not be loaded.';
      else if (!tracks) status = 'Loading waveform comparisons.';
      else if (!chart) status = 'Select a waveform and a recording in Display settings to compare.';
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
  return {render, setData, fail, select, firstSampleTime, beltPose, get ready() { return Boolean(slots); }};
}
