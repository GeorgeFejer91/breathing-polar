import {CONDITIONS, DURATION, atOrBefore} from './data.js';

const CHANNELS = [
  ['vernier_calibrated', 'Vernier belt', '#222222', 'wave', true],
  ['wave_chest_pca', 'ChestPCA', '#a35404', 'wave'],
  ['wave_chest_dt_200s', 'ChestDT · 200 s', '#14659e', 'wave'],
  ['wave_chest_dt_20s', 'ChestDT · 20 s', '#713b91', 'wave'],
  ['wave_bandpass_pca', 'Bandpass PCA', '#007a62', 'wave'],
  ['wave_signed_tilt_bandpass', 'Signed tilt · bandpass', '#b33443', 'wave'],
  ['wave_rolling_pca', 'Rolling PCA', '#426b24', 'wave'],
  ['wave_recursive_tangent_pca', 'Recursive tangent PCA', '#2d5092', 'wave'],
  ['wave_calibration_fir', 'Short-calibration FIR', '#bf381d', 'wave', true],
  ['adr_pca_waveform_scaled', 'Stream Mini · PCA waveform', '#6e4b10', 'wave'],
  ['adr_pca_relative_amplitude_scaled', 'Stream Mini · PCA relative amplitude', '#455f6b', 'wave'],
  ['adr_axis_mean_difference_scaled', 'Stream Mini · Axis mean difference', '#ac2874', 'wave'],
  ['adr_moving_average_difference_scaled', 'Stream Mini · Moving average difference', '#6d5537', 'wave'],
  ['adr_axis_difference_magnitude_scaled', 'Stream Mini · Axis difference magnitude', '#386c62', 'wave'],
  ['phan_score_g', 'Phan · Motion score', '#a83d21', 'acc'],
  ['phan_threshold_g', 'Phan · Adaptive threshold', '#155c91', 'acc'],
  ['phan_abs_dx_g', 'Phan · X axis difference', '#007a62', 'acc'],
  ['phan_abs_dy_g', 'Phan · Y axis difference', '#713b91', 'acc'],
  ['phan_abs_dz_g', 'Phan · Z axis difference', '#6e4b10', 'acc'],
  ['phan_bpm', 'Phan · Breath rate', '#007a62', 'rate'],
  ['phan_breath_events_since_previous_plot', 'Phan · Breath events', '#a83d21', 'event'],
];
const GROUPS = {
  wave: ['Belt and Polar waveforms', 'Calibration-scaled level', 1],
  acc: ['Phan detector', 'Acceleration (g)', 0.001],
  rate: ['Breath rate', 'Breaths per minute', 1],
  event: ['Detected breath events', 'Count per observation', 1],
};
const RECORDINGS = ['Pilot 1', 'Pilot 2', 'Average'];
const DASH = ['', '8 5', '2 5'];
const WIDTH = 800;
const HEIGHT = 170;
const DURATION_MS = DURATION * 1000;
const MAX_AGE_MS = 250;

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

export function readWaveforms(payload) {
  if (payload?.format !== 'respyra-waveforms-v1' || !Array.isArray(payload.trials) || payload.trials.length !== 36
      || !Array.isArray(payload.columns) || payload.columns.length !== CHANNELS.length
      || CHANNELS.some(([id], index) => payload.columns[index] !== id)) {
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
        if (!Array.isArray(frame) || frame.length !== CHANNELS.length + 1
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

function valueAt(track, time, column) {
  const frame = track[atOrBefore(track, time, row => row[0])];
  return frame && time - frame[0] <= MAX_AGE_MS ? frame[column] : null;
}

function averageAt(tracks, time, column) {
  const left = valueAt(tracks[0], time, column);
  const right = valueAt(tracks[1], time, column);
  return left === null || right === null ? null : (left + right) / 2;
}

function seriesFor(tracks, recording, column) {
  if (recording < 2) return tracks[recording].map(frame => [frame[0], frame[column]]);
  return Array.from({length: DURATION * 10 + 1}, (_, index) => {
    const time = index * 100;
    return [time, averageAt(tracks, time, column)];
  });
}

function xAt(time) { return time / DURATION_MS * WIDTH; }

function pathFor(points, yAt, event) {
  let previous = -Infinity;
  const path = [];
  for (const [time, value] of points) {
    if (value === null) {
      previous = -Infinity;
      continue;
    }
    const x = xAt(time).toFixed(2);
    const y = yAt(value).toFixed(2);
    if (event) {
      if (value > 0) path.push('M' + x + ' ' + yAt(0).toFixed(2) + 'V' + y);
    } else {
      path.push((time - previous > MAX_AGE_MS ? 'M' : 'L') + x + ' ' + y);
    }
    previous = time;
  }
  return path.join('');
}

function drawPanel(group, series) {
  const [name, unit, upper] = GROUPS[group];
  const panel = html('div', 'comparison-panel');
  let low = 0;
  let high = upper;
  for (const {points} of series) {
    for (const [, value] of points) {
      if (value === null) continue;
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  const yAt = value => 5 + (high - value) / (high - low) * (HEIGHT - 10);
  const unitLine = html('p', 'comparison-unit', unit + ' · ' + Number(low.toPrecision(3)) + ' to ' + Number(high.toPrecision(3)));
  const graph = svg('svg', {viewBox: '0 0 ' + WIDTH + ' ' + HEIGHT, preserveAspectRatio: 'none',
    role: 'img', 'aria-label': name + ' over 40 seconds. ' + unitLine.textContent});
  graph.classList.add('comparison-graph');
  for (const time of [0, 10000, 20000, 30000, DURATION_MS]) {
    const x = xAt(time);
    graph.append(svg('line', {x1: x, x2: x, y1: 0, y2: HEIGHT, class: 'comparison-gridline'}));
  }
  for (const {points, color, recording, id} of series) {
    graph.append(svg('path', {d: pathFor(points, yAt, group === 'event'), stroke: color,
      'stroke-dasharray': DASH[recording], 'data-signal': id, 'data-recording': recording}));
  }
  const cursor = svg('line', {x1: 0, x2: 0, y1: 0, y2: HEIGHT, class: 'comparison-cursor'});
  graph.append(cursor);
  const axis = html('div', 'comparison-axis');
  axis.setAttribute('aria-hidden', 'true');
  for (const time of [0, 10, 20, 30, DURATION]) axis.append(html('span', '', time + ' s'));
  panel.append(unitLine, graph, axis);
  return {panel, cursor};
}

export function createComparison(onChange) {
  const controls = document.getElementById('comparison-fields');
  const charts = document.getElementById('comparison-charts');
  const message = document.getElementById('comparison-status');
  const readout = document.getElementById('comparison-values');
  const details = document.getElementById('comparison-details');
  details.addEventListener('toggle', onChange);
  const fields = CHANNELS.map(([id, name, color, group, selected]) => {
    const label = html('label');
    const box = document.createElement('input');
    const key = html('span', 'comparison-key');
    key.style.backgroundColor = color;
    key.setAttribute('aria-hidden', 'true');
    box.type = 'checkbox';
    box.checked = Boolean(selected);
    box.value = id;
    box.addEventListener('change', onChange);
    label.append(box, key, html('span', '', name));
    document.getElementById(group === 'wave' ? 'waveform-options' : 'phan-options').append(label);
    return box;
  });

  for (const [id, checked] of [['comparison-select-all', true], ['comparison-clear', false]]) {
    document.getElementById(id).addEventListener('click', () => {
      for (const box of fields) box.checked = checked;
      onChange();
    });
  }

  let slots;
  let failed = false;
  let signature = '';
  let cursors = [];
  let visible = [];
  let lastReadout = -1;

  function setData(payload) { slots = readWaveforms(payload); }
  function fail() { failed = true; }

  function render(key, position, recordings, published, playing) {
    const tracks = published && slots?.get(key);
    const selected = fields.flatMap((box, index) => box.checked ? [index] : []);
    const next = JSON.stringify([key, recordings, selected, Boolean(tracks), published, failed]);
    if (next !== signature) {
      signature = next;
      cursors = [];
      visible = [];
      lastReadout = -1;
      charts.replaceChildren();
      readout.replaceChildren();
      controls.hidden = !tracks;
      if (tracks) {
        for (const group of Object.keys(GROUPS)) {
          const series = selected.flatMap(index => {
            const [id, label, color, channelGroup] = CHANNELS[index];
            if (channelGroup !== group) return [];
            return recordings.filter(recording => group !== 'event' || recording < 2).map(recording => ({
              id, label, color, recording, column: index + 1,
              points: seriesFor(tracks, recording, index + 1),
            }));
          });
          if (series.length) {
            const {panel, cursor} = drawPanel(group, series);
            charts.append(panel);
            cursors.push(cursor);
            visible.push(...series);
          }
        }
      }
      const eventNeedsPilot = selected.some(index => CHANNELS[index][3] === 'event') && !recordings.some(index => index < 2);
      let status = '';
      if (failed) status = 'The comparison data could not be loaded.';
      else if (!published) status = 'Waveform comparisons are available for the published pilot recordings.';
      else if (!tracks) status = 'Loading waveform comparisons.';
      else if (!selected.length || !recordings.length) status = 'Select a signal and a recording to compare.';
      else if (eventNeedsPilot) status = 'Select an individual pilot to show breath events.';
      if (message.textContent !== status) message.textContent = status;
      details.hidden = !visible.length;
    }
    const x = xAt(position);
    for (const cursor of cursors) {
      cursor.setAttribute('x1', x);
      cursor.setAttribute('x2', x);
    }
    const sample = playing ? Math.floor(position / 100) * 100 : position;
    if (details.open && visible.length && sample !== lastReadout) {
      lastReadout = sample;
      readout.replaceChildren(...visible.map(({column, label, recording}) => {
        const value = recording === 2 ? averageAt(tracks, position, column) : valueAt(tracks[recording], position, column);
        return html('li', '', RECORDINGS[recording] + ' · ' + label + ' · ' + (value === null ? '—' : Number(value.toPrecision(5))));
      }));
    }
  }
  return {render, setData, fail};
}
