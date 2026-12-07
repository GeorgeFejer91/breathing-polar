import {CONDITIONS, DURATION} from '../data.js?v=trial-gain';
import {measureNaturalWidth, prepareWithSegments} from '../pretext/layout.js';
import {liveCandidates, matchesCandidate} from './candidates.js?v=live-candidate-filters';
import {PolarAccelerometer, SAMPLE_RATE} from './polar.js';

const root = document.getElementById('breathing-live-playground');
const get = id => document.getElementById(`live-${id}`);
const candidate = get('candidate');
const waveformFilter = get('waveform-filter');
const setupFilter = get('setup-filter');
const filterStatus = get('filter-status');
const condition = get('condition');
const connect = get('connect');
const connectLabel = connect.querySelector('.live-connect-label');
const connectEmblem = connect.querySelector('img');
const simulate = get('simulate');
const start = get('start');
const stop = get('stop');
const instructions = get('instructions');
const results = get('results');
const phaseLabel = get('phase');
const timeLabel = get('time');
const requirement = get('requirement');
const connection = get('connection');
const canvas = get('screen');
const ctx = canvas.getContext('2d');
const standby = 'Choose a tracker and an input to begin.';
const canConnect = Boolean(navigator.bluetooth && window.isSecureContext);
const phaseInfo = {
  range: ['Breathing range', 'Breathe at your own pace. Vary between comfortable shallow and deeper breaths.'],
  rest: ['Relaxed baseline', 'Sit still and breathe normally.'],
  pace: ['Paced setup', 'Breathe in as the dot rises and breathe out as it falls.'],
  normal: ['Normal-breath setup', 'Follow the dot with comfortable, normal-depth breaths.'],
  reference: ['Reference rest', 'Sit still and breathe comfortably.'],
  gain: ['Gain setup', 'Follow the dot for two more normal-depth breaths.'],
  profile_rest: ['Repeat setup rest', 'Settle in a comfortable posture before the next calibration breaths.'],
  profile: ['Repeat paced setup', 'Keep this posture and follow the dot for two normal-depth breaths.'],
  mark: ['Pre-trial rest', 'Sit still and breathe comfortably until the trial starts.'],
};
const paced = new Set(['pace', 'normal', 'gain', 'profile', 'trial']);
const nativePacketMethods = new Set(['control_packet_coupling', 'control_packet_history',
  'control_pose_step_half', 'control_pose_step_midpoint', 'control_posture_half',
  'control_posture_full', 'control_setup_median_span', 'control_setup_consensus_direction']);
const target = (seconds, amplitude = 2 / 7) => 0.5 + amplitude * Math.sin(2 * Math.PI * seconds / 10);
const clamp = level => Math.max(0, Math.min(1, level));
const stepMs = 100;
let plans = {};
let labels = new Map();
let worker;
let requestId = 0;
const pending = new Map();
let source = '';
let connecting = false;
let polar;
let packets = [];
let lastStamp = -Infinity;
let packetWidth = null;
let session;
let frame;
let completedMethod;

function request(action, payload = {}) {
  if (!worker) {
    worker = new Worker(new URL('./worker.js?v=live-v2', import.meta.url), {type: 'module'});
    worker.onmessage = ({data}) => {
      const callback = pending.get(data.id);
      if (!callback) return;
      pending.delete(data.id);
      callback(data.error ? new Error(data.error) : null, data.levels);
    };
    worker.onerror = () => resetWorker('The tracker engine could not start.');
  }
  const id = ++requestId;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => resetWorker('The tracker engine timed out.'), action === 'setup' ? 90000 : 10000);
    pending.set(id, (error, levels) => {
      clearTimeout(timer);
      if (error) reject(error);
      else resolve(levels);
    });
    worker.postMessage({id, action, ...payload});
  });
}

function resetWorker(message) {
  worker?.terminate();
  worker = null;
  for (const callback of pending.values()) callback(new Error(message));
  pending.clear();
}

function fitButtons() {
  if (!document.fonts) return;
  document.fonts.ready.then(() => {
    for (const button of root.querySelectorAll('.live-actions button')) {
      try {
        const label = button === connect ? connectLabel : button;
        const style = getComputedStyle(label);
        const font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
        const letterSpacing = parseFloat(style.letterSpacing) || 0;
        const prepared = prepareWithSegments(label.textContent, font, {letterSpacing});
        const insets = ['paddingLeft', 'paddingRight', 'borderLeftWidth', 'borderRightWidth']
          .reduce((sum, name) => sum + parseFloat(style[name]), 0);
        const emblemWidth = button === connect ? connectEmblem.width : 0;
        const width = Math.ceil(measureNaturalWidth(prepared) + insets + emblemWidth + 2);
        button.style.setProperty('--live-label-width', `${width}px`);
      } catch {
        // The CSS wraps the full label when the measurement API is unavailable.
      }
    }
  });
}

function controls() {
  const busy = Boolean(session);
  for (const filter of [waveformFilter, setupFilter]) filter.disabled = busy || !labels.size;
  candidate.disabled = busy || !candidate.value;
  condition.disabled = busy;
  start.disabled = busy || !source || !Object.hasOwn(plans, candidate.value)
    || (source === 'polar' && (packetWidth === null || (nativePacketMethods.has(candidate.value) && packetWidth !== 36)));
  stop.disabled = !busy;
  connect.disabled = !canConnect || connecting || (busy && source !== 'polar');
  simulate.disabled = connecting || busy || source === 'polar';
  simulate.setAttribute('aria-pressed', String(source === 'simulation'));
  connectLabel.textContent = source === 'polar' ? 'Disconnect Polar' : 'Connect Polar H10';
  fitButtons();
}

function selectMethod(id) {
  if (session) return;
  if (completedMethod && completedMethod !== id) end(standby);
  candidate.value = id;
  const entry = labels.get(id);
  if (!entry) {
    requirement.textContent = '';
    controls();
    return;
  }
  const {label, note, reason} = entry;
  const selectPlan = plans[id];
  if (!selectPlan) {
    requirement.textContent = `${label} · ${reason} ${note}`;
  } else {
    const setup = selectPlan.reduce((seconds, [, duration]) => seconds + duration, 0);
    const duration = setup >= 60 ? `${Math.floor(setup / 60)} min ${setup % 60} s` : `${setup} s`;
    requirement.textContent = setup ? `${label} · ${duration} guided setup.`
      : `${label} · No setup. Wear the H10 across the chest with the logo upright.`;
    if (source === 'polar' && nativePacketMethods.has(id) && packetWidth !== null && packetWidth !== 36) {
      requirement.textContent += ` This candidate needs 36-sample H10 packets. The current packets contain ${packetWidth} samples.`;
    }
    requirement.textContent += ` ${note}`;
  }
  controls();
}

const livePlans = fetch(new URL('./setup-plans.json?v=live-v2', import.meta.url))
  .then(response => response.ok ? response.json() : null).catch(() => null);

function renderCandidates(preferredId = candidate.value) {
  const live = document.createElement('optgroup');
  live.label = 'Live with Polar H10';
  const offline = document.createElement('optgroup');
  offline.label = 'Replay only';
  for (const [id, entry] of labels) {
    if (matchesCandidate(entry, waveformFilter.value, setupFilter.value)) {
      (entry.live ? live : offline).append(new Option(entry.label, id));
    }
  }
  const groups = [live, offline].filter(group => group.children.length);
  candidate.replaceChildren(...(groups.length ? groups : [new Option('No matching candidates', '')]));
  candidate.value = preferredId;
  selectMethod(candidate.value || groups[0]?.firstElementChild.value || '');
  const count = [live, offline].filter(group => group.children.length)
    .map(group => `${group.children.length} ${group === live ? 'live' : 'replay only'}`).join(' · ');
  filterStatus.hidden = false;
  filterStatus.textContent = count || 'No candidates match. Change a filter to see more.';
}

function showCandidate(id) {
  const entry = labels.get(id);
  if (!entry || session) return;
  if (!matchesCandidate(entry, waveformFilter.value, 'all')) waveformFilter.value = 'all';
  if (!matchesCandidate(entry, 'all', setupFilter.value)) setupFilter.value = 'all';
  renderCandidates(id);
}

export async function mountLivePlayground(data, winners, ranking, laterOrder) {
  const loaded = await livePlans;
  if (!loaded) {
    requirement.textContent = 'The live tracker catalogue could not load. Reload the page to retry.';
    return new Set();
  }
  plans = loaded;
  labels = liveCandidates(data, winners, ranking, laterOrder, plans);
  const selected = new URLSearchParams(location.search).get('live');
  renderCandidates(selected ?? '');
  document.fonts.ready.then(() => {
    try {
      const widths = [waveformFilter, setupFilter].flatMap(filter => {
        const style = getComputedStyle(filter);
        const font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
        const letterSpacing = parseFloat(style.letterSpacing) || 0;
        const insets = ['paddingLeft', 'paddingRight', 'borderLeftWidth', 'borderRightWidth']
          .reduce((sum, name) => sum + parseFloat(style[name]), 0);
        return [...filter.options].map(option =>
          measureNaturalWidth(prepareWithSegments(option.text, font, {letterSpacing})) + insets + 24);
      });
      waveformFilter.closest('.live-filters').style.setProperty('--live-filter-width', `${Math.ceil(Math.max(...widths))}px`);
    } catch {
      // The grid uses its readable minimum until text measurement is available.
    }
  });
  return new Set(Object.keys(plans));
}

function end(message, keepDisplay = false) {
  const wasFocused = document.activeElement === stop;
  session = null;
  cancelAnimationFrame(frame);
  if (!keepDisplay) {
    draw(null, null, []);
    results.hidden = true;
    completedMethod = null;
  }
  phaseLabel.textContent = keepDisplay ? 'Trial complete' : 'Ready';
  if (!keepDisplay) timeLabel.textContent = `0 / ${DURATION} s`;
  instructions.textContent = message;
  controls();
  if (wasFocused) (start.disabled ? candidate : start).focus({preventScroll: true});
}

function dropPolar(message) {
  source = '';
  packets = [];
  packetWidth = null;
  connection.textContent = message;
  if (session) end('The live run stopped. Reconnect the Polar H10 and restart.');
  else selectMethod(candidate.value);
}

connect.addEventListener('click', async () => {
  if (completedMethod) end(standby);
  connecting = true;
  controls();
  try {
    if (source === 'polar') {
      dropPolar('Polar H10 disconnected.');
      await polar.disconnect();
      return;
    }
    source = '';
    packets = [];
    lastStamp = -Infinity;
    connection.textContent = 'Connecting to the Polar H10…';
    polar = new PolarAccelerometer({
      onPacket(packet, received) {
        if (packet.endMs <= lastStamp) return;
        lastStamp = packet.endMs;
        packets.push({received, samples: packet.samples});
        if (packets.length > 40) packets.shift();
        const width = packet.samples.length / 3;
        if (width !== packetWidth) {
          packetWidth = width;
          if (!session) selectMethod(candidate.value);
        }
      },
      onDisconnect: () => dropPolar('Polar H10 disconnected.'),
      onDecodeError() { connection.textContent = 'A Polar packet could not be read. Waiting for fresh acceleration.'; },
    });
    const name = await polar.connect();
    source = 'polar';
    connection.textContent = `${name} connected. Keep the strap on for the full run.`;
    selectMethod(candidate.value);
  } catch (error) {
    dropPolar(error.name === 'NotFoundError' ? 'No Polar H10 selected.'
      : `${error.message} Close other apps streaming from the strap and retry.`);
  } finally {
    connecting = false;
    controls();
  }
});

simulate.addEventListener('click', () => {
  if (completedMethod) end(standby);
  source = source === 'simulation' ? '' : 'simulation';
  connection.textContent = source ? 'Simulated acceleration. No strap is connected.'
    : canConnect ? 'Put on the strap and moisten the electrodes before connecting.'
      : 'Use a browser with Web Bluetooth such as desktop Chrome, or try simulated input here.';
  controls();
});

function packetFor(scheduled, run, elapsed) {
  if (source === 'polar') {
    const latest = packets.findLast(packet => packet.received <= scheduled);
    if (!latest || scheduled - latest.received > 750) return [null, null];
    return [latest.samples, (scheduled - latest.received) / 1000];
  }
  const packetMs = 36 / SAMPLE_RATE * 1000;
  const burst = Math.floor((scheduled - run.created) / packetMs) * packetMs;
  const stageOffset = elapsed - (scheduled - run.created - burst) / 1000;
  const samples = new Int16Array(36 * 3);
  const range = run.phase === 'range';
  for (let i = 0; i < 36; i++) {
    const t = stageOffset - (35 - i) / SAMPLE_RATE;
    const time = burst / 1000 - (35 - i) / SAMPLE_RATE;
    const breath = Math.sin(2 * Math.PI * t / (range ? 8 : 10) - 0.1);
    const depth = run.phase === 'trial' ? 0.035 / run.gain : range ? 0.047 : paced.has(run.phase) ? 0.035 : 0.008;
    const angle = -0.07 - depth * breath;
    const vibration = 0.8 * (2 + breath) * Math.sin(2 * Math.PI * 17 * time);
    samples[i * 3] = 1000 * Math.sin(angle) + vibration;
    samples[i * 3 + 1] = 12 + 6 * Math.sin(angle * 10) + 2 * Math.sin(time) + vibration;
    samples[i * 3 + 2] = 1000 * Math.cos(angle) + 2 * vibration;
  }
  return [samples, (scheduled - run.created - burst) / 1000];
}

function draw(cue, hue, trail, seconds = 0) {
  const {width, height} = canvas;
  const left = width * .10;
  const right = width * .86;
  const top = height * .15;
  const bottom = height * .74;
  const y = level => bottom - clamp(level) * (bottom - top);
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = '#3e4749';
  ctx.strokeRect(left, top, right - left, bottom - top);
  ctx.strokeStyle = '#39ed67';
  ctx.lineWidth = 2;
  ctx.beginPath();
  let linked = false;
  for (const [time, level] of trail) {
    if (seconds - time > 5 || level == null) {
      linked = false;
      continue;
    }
    const x = right - (seconds - time) * (right - left) / 5;
    if (linked) ctx.lineTo(x, y(level));
    else ctx.moveTo(x, y(level));
    linked = true;
  }
  ctx.stroke();
  if (cue !== null) {
    ctx.fillStyle = hue === null ? '#bbb' : `hsl(${hue} 100% 50%)`;
    ctx.beginPath();
    ctx.arc(right + width * .035, y(cue), height * .027, 0, 2 * Math.PI);
    ctx.fill();
  }
}

async function nextPhase(run) {
  const next = run.stages.shift();
  if (!next) {
    const scores = await request('score', {rows: run.levels});
    if (session !== run) return;
    results.textContent = scores.length
      ? `Displayed feedback vs target · Correlation ${scores[0].toFixed(3)} · Phase locking ${scores[1].toFixed(3)} · Rate error ${scores[2].toFixed(2)} breaths/min · ${scores[3]} s scored`
      : 'Target scores need at least 30 continuous seconds of varying feedback.';
    results.hidden = false;
    completedMethod = candidate.value;
    end('Mock trial complete.', true);
    return;
  }
  const [phase, duration] = next;
  run.phase = phase;
  run.duration = duration;
  run.nextTick = 0;
  run.trail = [];
  const [label, prompt] = phase === 'trial' ? ['Live trial', 'Follow the moving dot with your breathing.']
    : phase === 'ready' ? ['Get ready', phaseInfo[run.stages[0][0]]?.[1] ?? 'Follow the moving dot with your breathing.']
      : phaseInfo[phase];
  if (phase !== 'ready') await request('begin', {phase});
  if (session !== run) return;
  phaseLabel.textContent = label;
  instructions.textContent = prompt;
  run.started = performance.now();
  frame = requestAnimationFrame(now => render(run, now));
}

function render(run, now) {
  if (run !== session) return;
  const elapsed = Math.min(run.duration, Math.max(0, (now - run.started) / 1000));
  timeLabel.textContent = `${Math.floor(elapsed)} / ${run.duration} s`;
  const cue = paced.has(run.phase) ? target(elapsed, run.phase === 'trial' ? 2 / 7 : run.setupAmplitude) : null;
  const last = run.trail.at(-1);
  const available = last && elapsed - last[0] <= .75 && last[1] !== null;
  const hue = run.color && available
    ? 120 * (1 - Math.sqrt(clamp(Math.abs(cue - last[1]) * 7 / 3))) : null;
  draw(cue, hue, run.trail, elapsed);
  if (!run.waiting) {
    const due = Math.min(run.duration * 10, Math.floor(elapsed * 10) + 1);
    if (run.phase === 'ready') {
      if (elapsed === run.duration) {
        nextPhase(run).catch(error => end(error.message));
        return;
      }
    } else if (due > run.nextTick || elapsed === run.duration) {
      run.waiting = true;
      ticks(run, due, elapsed).catch(error => {
        if (session === run) end(error.message);
      });
    }
  }
  frame = requestAnimationFrame(next => render(run, next));
}

async function ticks(run, due, elapsed) {
  const from = run.nextTick;
  const inputs = [];
  for (let i = from; i < due; i++) {
    inputs.push(packetFor(run.started + i * stepMs, run, i / 10));
  }
  const levels = inputs.length ? await request('ticks', {rows: inputs}) : [];
  if (session !== run) return;
  if (run.phase === 'trial') {
    for (const [i, level] of levels.entries()) {
      const shown = level == null ? null : 0.5 + run.gain * (level - 0.5);
      run.trail.push([(from + i) / 10, shown]);
      run.levels.push(shown);
    }
    run.trail = run.trail.slice(-55);
    const last = levels.at(-1);
    const prompt = last == null ? 'Waiting for fresh Polar feedback…' : 'Follow the moving dot with your breathing.';
    if (instructions.textContent !== prompt && levels.length) instructions.textContent = prompt;
  }
  run.nextTick = due;
  if (elapsed === run.duration) {
    cancelAnimationFrame(frame);
    await request('finish', {phase: run.phase});
    if (session === run) {
      run.waiting = false;
      await nextPhase(run);
    }
    return;
  }
  run.waiting = false;
}

candidate.addEventListener('change', () => selectMethod(candidate.value));
for (const filter of [waveformFilter, setupFilter]) filter.addEventListener('change', () => renderCandidates());
condition.addEventListener('change', () => {
  if (completedMethod) end(standby);
});
root.addEventListener('live-candidate', event => showCandidate(event.detail));
for (const [id, breathing, color] of CONDITIONS) {
  condition.add(new Option(`${breathing.replace(' breathing', '')} · ${color.toLowerCase()}`, id));
}
start.addEventListener('click', async () => {
  if (start.disabled) return;
  const id = candidate.value;
  const selected = CONDITIONS.find(([key]) => key === condition.value);
  const run = {created: performance.now(), color: selected[2] === 'Color target', gain: selected[3],
    setupAmplitude: ['winner_176', 'winner_177', 'benchmark-178'].includes(id) ? 2 / 7 : .25,
    stages: [['ready', 3], ...plans[id], ['trial', DURATION]], waiting: false, levels: []};
  session = run;
  completedMethod = null;
  results.hidden = true;
  controls();
  stop.focus({preventScroll: true});
  canvas.scrollIntoView({block: 'nearest'});
  instructions.textContent = 'Loading the live tracker…';
  try {
    await request('setup', {method: id});
    if (session === run) await nextPhase(run);
  } catch (error) {
    if (session === run) {
      resetWorker(error.message);
      end(error.message);
    }
  }
});
stop.addEventListener('click', () => end('Mock run stopped.'));
document.addEventListener('visibilitychange', () => {
  if (document.hidden && session) end('Mock run stopped when the tab became inactive.');
});
window.addEventListener('pagehide', () => {
  if (session) end(standby);
  polar?.cleanup();
  resetWorker('Page closed.');
  source = '';
  controls();
});
if (!canConnect) connection.textContent = 'Use a browser with Web Bluetooth such as desktop Chrome, or try simulated input here.';
controls();
draw(null, null, []);
