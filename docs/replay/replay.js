import {CONDITIONS, DURATION, MAX_FILE_BYTES, ORIGINAL_FORMAT, atOrBefore, keyFor, makeDemo, readOriginal, readReplay, timedGrid} from './data.js';
import {measureNaturalWidth, prepareWithSegments} from './pretext/layout.js';

const get = id => document.getElementById(id);
const clock = get('clock');
const trial = get('trial');
const condition = get('condition');
const repeat = get('repeat');
const seek = get('seek');
const play = get('play');
const playLabel = play.querySelector('span');
const screen = get('screen');
const ctx = screen.getContext('2d');
const title = get('screen-title');
const note = get('position-info');
const fields = ['target', 'vernier', 'chest-pca', 'chest-dt'].map(get);
const recordChecks = ['pilot1', 'pilot2', 'average'].map(get);
const names = ['Pilot 1', 'Pilot 2', 'Average'];
const TRAIL_MS = 5000;
const MAX_FRAME_AGE_MS = 150;
const demo = {recordings: null, slots: timedGrid(makeDemo())};
let dataset = demo;
let published = null;
let position = 0;
let duration = DURATION * 1000;
let reference = null;
let frameRequest = null;
let wallTime = 0;
let width = 0;
let height = 0;
let request = 0;

for (const [value, label] of CONDITIONS) condition.add(new Option(label, value));
for (let i = 1; i <= 6; i++) repeat.add(new Option(String(i), String(i)));

function setText(element, value) {
  if (element.textContent !== value) element.textContent = value;
}

function fit(element) {
  if (!element.clientWidth || !element.textContent) return;
  const style = getComputedStyle(element);
  const font = `${style.fontWeight} ${style.fontSize} Arial`;
  const measured = measureNaturalWidth(prepareWithSegments(element.textContent, font));
  element.dataset.fit = measured <= element.clientWidth ? 'one-line' : 'wrap';
}

function formatTime(ms) {
  const tenths = Math.floor(ms / 100);
  return `${Math.floor(tenths / 600)}:${String(Math.floor(tenths / 10) % 60).padStart(2, '0')}.${tenths % 10}`;
}

function originalClock() { return dataset.recordings && clock.value !== 'matched'; }

function stateAtPosition() {
  if (!originalClock()) {
    const key = `${condition.value}:${repeat.value}`;
    return {tracks: dataset.slots.get(key), elapsed: position, label: 'TRACKING',
      left: Math.max(0, duration - position), description: 'Matched trial · same condition, repeat, and time'};
  }
  const index = atOrBefore(reference, position, item => item.start_ms);
  const item = reference[index];
  if (!item || position >= item.end_ms) {
    const next = reference[index + 1];
    return {tracks: null, label: next ? 'Between trials' : 'Replay complete', next,
      description: next ? `Trial ${index + 2} begins at ${formatTime(next.start_ms)}` : ''};
  }
  if (trial.selectedIndex !== index) trial.selectedIndex = index;
  return {tracks: dataset.slots.get(keyFor(item)), elapsed: position - item.start_ms,
    label: `TRACKING -- Trial ${index + 1}/${reference.length}`, left: item.end_ms - position,
    description: CONDITIONS.find(([id]) => id === item.condition)[2]};
}

function sample(track, time) {
  const index = atOrBefore(track, time, frame => frame[0]);
  const frame = track[index];
  return frame && time - frame[0] <= MAX_FRAME_AGE_MS ? frame : null;
}

function signal(tracks, recording, channel, time) {
  if (recording < 2) return sample(tracks[recording], time)?.[channel] ?? null;
  const left = sample(tracks[0], time)?.[channel];
  const right = sample(tracks[1], time)?.[channel];
  return left == null || right == null ? null : (left + right) / 2;
}

function updateScreen(state) {
  if (title.textContent !== state.label) {
    setText(title, state.label);
    fit(title);
  }
  setText(get('screen-message'), state.next ? `Next trial in ${Math.ceil((state.next.start_ms - position) / 1000)} s` : '');
  setText(get('screen-instruction'), state.tracks ? `Follow the dot -- ${Math.round(state.left / 1000)}s remaining` : '');
  setText(note, state.description);
}

function draw(state) {
  ctx.clearRect(0, 0, width, height);
  if (!state.tracks || height <= 0) {
    get('readout').replaceChildren();
    return;
  }
  const {tracks, elapsed} = state;
  const left = width / 2 - 0.6 * height;
  const right = width / 2 + 0.55 * height;
  const top = 0.15 * height;
  const bottom = 0.65 * height;
  const targetX = right + 0.05 * height;
  const y = value => bottom - value * (bottom - top);
  const primary = originalClock() ? Number(clock.value) : 0;
  const enabled = [2, 1 - primary, primary].filter(i => recordChecks[i].checked);
  const showTargetTrail = get('target-trail').checked;
  const showPolar = fields[2].checked || fields[3].checked;
  const metrics = [[1, '#aaa', showTargetTrail, 'Target'], [2, '#0f0', true, 'Vernier'],
    [3, '#ffb454', true, 'ChestPCA'], [4, '#72cafa', true, 'ChestDT']];
  const text = [];
  ctx.strokeStyle = '#333';
  ctx.lineWidth = 1;
  ctx.setLineDash([]);
  ctx.strokeRect(left, top, right - left, bottom - top);
  for (const recording of enabled) {
    const parts = [];
    metrics.forEach(([channel, color, trail, name], i) => {
      if (!fields[i].checked) return;
      const level = signal(tracks, recording, channel, elapsed);
      parts.push(`${name} ${level === null ? '—' : level.toFixed(2)}`);
      const currentX = i === 0 ? targetX : right;
      const dash = recording === primary ? [] : recording === 2 ? [2, 4] : [8, 5];
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(1.25, height * .0028);
      ctx.setLineDash(dash);
      if (trail) {
        ctx.beginPath();
        let connected = false;
        for (let age = TRAIL_MS; age >= 0; age -= 50) {
          const time = elapsed - age;
          const value = time < 0 ? null : signal(tracks, recording, channel, time);
          if (value === null) {
            connected = false;
            continue;
          }
          const x = currentX - age / TRAIL_MS * (right - left);
          if (connected) ctx.lineTo(x, y(value));
          else ctx.moveTo(x, y(value));
          connected = true;
        }
        ctx.stroke();
      }
      if (level === null || (i === 1 && recording === primary && !showTargetTrail && !showPolar && enabled.length === 1)) return;
      ctx.setLineDash([]);
      const hue = i === 0 && recording < 2 ? sample(tracks[recording], elapsed)?.[5] : null;
      ctx.fillStyle = hue == null ? color : `hsl(${hue} 100% 50%)`;
      ctx.strokeStyle = ctx.fillStyle;
      ctx.beginPath();
      const radius = Math.max(2, height * (i === 0 && recording === primary ? .03 : .013));
      const currentY = y(level);
      if (i === 3) {
        ctx.moveTo(currentX, currentY - radius);
        ctx.lineTo(currentX + radius, currentY);
        ctx.lineTo(currentX, currentY + radius);
        ctx.lineTo(currentX - radius, currentY);
        ctx.closePath();
      } else ctx.arc(currentX, currentY, radius, 0, 2 * Math.PI);
      if (recording === primary && i < 2) ctx.fill();
      else ctx.stroke();
    });
    if (parts.length) text.push(`${names[recording]} · ${parts.join(' · ')}`);
  }
  const value = text.reverse().join('  |  ');
  setText(get('readout'), value);
}

function render() {
  seek.value = position / 1000;
  const time = formatTime(position);
  setText(get('time'), time);
  if (frameRequest === null) seek.setAttribute('aria-valuetext', `${(position / 1000).toFixed(1)} seconds`);
  const state = stateAtPosition();
  updateScreen(state);
  draw(state);
}

function stop() {
  if (frameRequest !== null) cancelAnimationFrame(frameRequest);
  frameRequest = null;
  setText(playLabel, 'Play');
  fit(playLabel);
}

function tick(now) {
  position = Math.min(duration, Math.max(position, now - wallTime));
  if (position === duration) stop();
  else frameRequest = requestAnimationFrame(tick);
  render();
}

function changeClock() {
  stop();
  const original = originalClock();
  get('matched').hidden = Boolean(original);
  get('trial-field').hidden = !original;
  if (original) {
    reference = dataset.recordings[Number(clock.value)];
    duration = reference.at(-1).end_ms;
    trial.replaceChildren(...reference.map((_, i) => new Option(`Trial ${i + 1}`, String(i))));
    position = reference[0].start_ms + reference[0].frames[0][0];
  } else {
    duration = DURATION * 1000;
    const tracks = dataset.slots.get(`${condition.value}:${repeat.value}`);
    position = tracks ? Math.max(...tracks.map(track => track.find(frame => frame[1] !== null)?.[0] ?? 0)) : 0;
  }
  seek.max = duration / 1000;
  render();
}

function showDataset(next, status) {
  dataset = next;
  for (const option of [...clock.options].slice(0, 2)) option.disabled = !dataset.recordings;
  clock.value = dataset.recordings ? '0' : 'matched';
  get('published').hidden = !published || dataset === published;
  setText(get('status'), status);
  restoreView();
  changeClock();
}

function restoreView() {
  recordChecks.forEach((box, i) => { box.checked = i === (originalClock() ? Number(clock.value) : 0); });
  get('target').checked = get('vernier').checked = true;
  get('target-trail').checked = fields[2].checked = fields[3].checked = false;
}

play.addEventListener('click', () => {
  if (frameRequest !== null) {
    stop();
    return render();
  }
  if (position >= duration) position = 0;
  wallTime = performance.now() - position;
  setText(playLabel, 'Pause');
  fit(playLabel);
  frameRequest = requestAnimationFrame(tick);
});
seek.addEventListener('input', () => {
  stop();
  position = Math.max(0, Math.min(duration, Number(seek.value) * 1000));
  render();
});
clock.addEventListener('change', () => {
  if (recordChecks.filter(box => box.checked).length === 1 && !recordChecks[2].checked) {
    const primary = originalClock() ? Number(clock.value) : 0;
    recordChecks[0].checked = primary === 0;
    recordChecks[1].checked = primary === 1;
  }
  changeClock();
});
for (const control of [condition, repeat]) control.addEventListener('change', changeClock);
trial.addEventListener('change', () => {
  stop();
  const item = reference[Number(trial.value)];
  position = item.start_ms + item.frames[0][0];
  render();
});
for (const control of document.querySelectorAll('input[type="checkbox"]')) {
  control.addEventListener('change', render);
}
get('restore').addEventListener('click', () => { restoreView(); render(); });

get('file').addEventListener('change', async ({currentTarget}) => {
  const file = currentTarget.files[0];
  currentTarget.value = '';
  if (!file) return;
  const revision = ++request;
  try {
    if (file.size > MAX_FILE_BYTES) throw new Error('This replay file exceeds 16 MB.');
    const data = JSON.parse(await file.text());
    const next = data.format === ORIGINAL_FORMAT ? readOriginal(data) : {recordings: null, slots: timedGrid(readReplay(data))};
    if (revision === request) showDataset(next, 'Local replay file loaded in this tab.');
  } catch (error) {
    if (revision === request) setText(get('status'), error instanceof SyntaxError ? 'This file is not valid replay JSON.' : error.message);
  }
});
get('published').addEventListener('click', () => {
  request++;
  showDataset(published, 'Pilot recordings loaded.');
  get('file').focus();
});

new ResizeObserver(() => {
  width = screen.clientWidth;
  height = screen.clientHeight;
  const dpr = devicePixelRatio || 1;
  screen.width = Math.round(width * dpr);
  screen.height = Math.round(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  fit(title);
  fit(playLabel);
  render();
}).observe(get('screen-box'));
seek.max = DURATION;
clock.value = 'matched';
get('matched').hidden = false;
get('trial-field').hidden = true;

async function loadPublished() {
  try {
    const response = await fetch('pilot-original-replay.json');
    if (!response.ok) throw new Error('Published replay unavailable');
    published = readOriginal(await response.json());
    if (request === 0) showDataset(published, 'Pilot recordings loaded.');
    else get('published').hidden = false;
  } catch {
    if (request === 0) showDataset(demo, 'Pilot replay unavailable. Showing a synthetic matched trial.');
  }
}

loadPublished();
