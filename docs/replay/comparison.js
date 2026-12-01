import {CONDITIONS, DURATION, atOrBefore} from './data.js';

const SYMBOLS = {
  square: 'M2 2H10V10H2Z',
  circle: 'M6 1A5 5 0 1 1 6 11A5 5 0 1 1 6 1Z',
  diamond: 'M6 1L11 6 6 11 1 6Z',
  up: 'M6 1L11 10H1Z',
  down: 'M1 2H11L6 11Z',
  right: 'M2 1L11 6 2 11Z',
  left: 'M10 1L1 6 10 11Z',
  hexagon: 'M3 1H9L11 6 9 11H3L1 6Z',
  cross: 'M4.5 1H7.5V4.5H11V7.5H7.5V11H4.5V7.5H1V4.5H4.5Z',
  pentagon: 'M6 1L11 5 9 11H3L1 5Z',
  ring: 'M6 1A5 5 0 1 1 6 11A5 5 0 1 1 6 1ZM6 3.8A2.2 2.2 0 1 0 6 8.2A2.2 2.2 0 1 0 6 3.8Z',
  bowtie: 'M1 1L11 11V1L1 11Z',
  hourglass: 'M1 1H11L1 11H11Z',
  star: 'M6 0.8L7.5 4.2 11.3 4.5 8.4 7 9.4 11 6 8.9 2.6 11 3.6 7 0.7 4.5 4.5 4.2Z',
  slash: 'M2 8.5L8.5 2 10.5 4 4 10.5Z',
  chevron: 'M1 2L6 5 11 2V6L6 9 1 6Z',
  bars: 'M2 2H5V10H2ZM7 2H10V10H7Z',
  equal: 'M2 2H10V5H2ZM2 7H10V10H2Z',
  flag: 'M2 1H10V6H4V11H2Z',
  wave: 'M1 8L4 2 7 6 9 3H11L8 10 4 6 2 10Z',
  asterisk: 'M1 3L3 1 6 4 9 1 11 3 8 6 11 9 9 11 6 8 3 11 1 9 4 6Z',
};
const CHANNELS = [
  ['vernier_calibrated', 'Vernier belt', '#222222', 'wave', 'square', true],
  ['wave_chest_pca', 'ChestPCA', '#a35404', 'wave', 'circle'],
  ['wave_chest_dt_200s', 'ChestDT · 200 s', '#14659e', 'wave', 'diamond'],
  ['wave_chest_dt_20s', 'ChestDT · 20 s', '#713b91', 'wave', 'up'],
  ['wave_bandpass_pca', 'Bandpass PCA', '#007a62', 'wave', 'down'],
  ['wave_signed_tilt_bandpass', 'Signed tilt · bandpass', '#b33443', 'wave', 'right'],
  ['wave_rolling_pca', 'Rolling PCA', '#426b24', 'wave', 'left'],
  ['wave_recursive_tangent_pca', 'Recursive tangent PCA', '#2d5092', 'wave', 'hexagon'],
  ['wave_calibration_fir', 'Short-calibration FIR', '#bf381d', 'wave', 'cross', true],
  ['adr_pca_waveform_scaled', 'Stream Mini · PCA waveform', '#6e4b10', 'wave', 'pentagon'],
  ['adr_pca_relative_amplitude_scaled', 'Stream Mini · PCA relative amplitude', '#455f6b', 'wave', 'ring'],
  ['adr_axis_mean_difference_scaled', 'Stream Mini · Axis mean difference', '#ac2874', 'wave', 'bowtie'],
  ['adr_moving_average_difference_scaled', 'Stream Mini · Moving average difference', '#6d5537', 'wave', 'hourglass'],
  ['adr_axis_difference_magnitude_scaled', 'Stream Mini · Axis difference magnitude', '#386c62', 'wave', 'star'],
  ['phan_score_g', 'Phan · Motion score', '#a83d21', 'acc', 'slash'],
  ['phan_threshold_g', 'Phan · Adaptive threshold', '#155c91', 'acc', 'chevron'],
  ['phan_abs_dx_g', 'Phan · X axis difference', '#007a62', 'acc', 'bars'],
  ['phan_abs_dy_g', 'Phan · Y axis difference', '#713b91', 'acc', 'equal'],
  ['phan_abs_dz_g', 'Phan · Z axis difference', '#6e4b10', 'acc', 'flag'],
  ['phan_bpm', 'Phan · Breath rate', '#007a62', 'rate', 'wave'],
  ['phan_breath_events_since_previous_plot', 'Phan · Breath events', '#a83d21', 'event', 'asterisk'],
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

function signalSymbol(shape, color) {
  const icon = svg('svg', {viewBox: '0 0 12 12', class: 'comparison-symbol',
    'aria-hidden': 'true', focusable: 'false'});
  icon.append(svg('path', {d: SYMBOLS[shape], fill: color, 'fill-rule': 'evenodd'}));
  return icon;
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
  const plot = html('div', 'comparison-plot');
  plot.append(graph);
  const markers = series.map(({id, shape, color, points}) => {
    const marker = signalSymbol(shape, color);
    marker.classList.add('comparison-marker');
    marker.dataset.signal = id;
    plot.append(marker);
    return {marker, points};
  });
  const axis = html('div', 'comparison-axis');
  axis.setAttribute('aria-hidden', 'true');
  for (const time of [0, 10, 20, 30, DURATION]) axis.append(html('span', '', time + ' s'));
  panel.append(unitLine, plot, axis);
  return {panel, cursor, markers, yAt, event: group === 'event'};
}

export function createComparison(onChange) {
  const controls = document.getElementById('comparison-fields');
  const charts = document.getElementById('comparison-charts');
  const message = document.getElementById('comparison-status');
  const readout = document.getElementById('comparison-values');
  const details = document.getElementById('comparison-details');
  details.addEventListener('toggle', onChange);
  const fields = CHANNELS.map(([id, name, color, group, shape, selected]) => {
    const label = html('label');
    const box = document.createElement('input');

    box.type = 'checkbox';
    box.checked = Boolean(selected);
    box.value = id;
    box.addEventListener('change', onChange);
    label.append(box, html('span', '', name), signalSymbol(shape, color));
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
  let panels = [];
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
      panels = [];
      visible = [];
      lastReadout = -1;
      charts.replaceChildren();
      readout.replaceChildren();
      controls.hidden = !tracks;
      if (tracks) {
        for (const group of Object.keys(GROUPS)) {
          const series = selected.flatMap(index => {
            const [id, label, color, channelGroup, shape] = CHANNELS[index];
            if (channelGroup !== group) return [];
            return recordings.filter(recording => group !== 'event' || recording < 2).map(recording => ({
              id, label, color, shape, recording, column: index + 1,
              points: seriesFor(tracks, recording, index + 1),
            }));
          });
          if (series.length) {
            const chart = drawPanel(group, series);
            charts.append(chart.panel);
            panels.push(chart);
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
    for (const {cursor, markers, yAt, event} of panels) {
      cursor.setAttribute('x1', x);
      cursor.setAttribute('x2', x);
      for (const {marker, points} of markers) {
        const point = points[atOrBefore(points, position, row => row[0])];
        const shown = point && point[1] !== null && position - point[0] <= MAX_AGE_MS && (!event || point[1] > 0);
        marker.classList.toggle('comparison-marker-visible', Boolean(shown));
        if (shown) {
          marker.style.left = (point[0] / DURATION_MS * 100) + '%';
          marker.style.top = (yAt(point[1]) / HEIGHT * 100) + '%';
        }
      }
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
