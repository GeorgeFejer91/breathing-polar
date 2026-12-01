import {createComparison} from './comparison.js?v=waveform-comparison';
import {CONDITIONS, DURATION, MAX_FILE_BYTES, ORIGINAL_FORMAT, atOrBefore, makeDemo, readOriginal, readReplay, timedGrid} from './data.js';
import {measureNaturalWidth, prepareWithSegments} from './pretext/layout.js';

const get = id => document.getElementById(id);
const conditionStrip = get('condition-steps');
const autoAdvance = get('auto-advance');
const repeat = get('repeat');
const seek = get('seek');
const play = get('play');
const playLabel = play.querySelector('span');
const screen = get('screen');
const ctx = screen.getContext('2d');
const title = get('screen-title');
const fields = ['target', 'vernier', 'chest-pca', 'chest-dt'].map(get);
const recordChecks = ['pilot1', 'pilot2', 'average'].map(get);
const names = ['Pilot 1', 'Pilot 2', 'Average'];
const TRAIL_MS = 5000;
const MAX_FRAME_AGE_MS = 150;
const duration = DURATION * 1000;
const demo = timedGrid(makeDemo());
let dataset = demo;
let published = null;
let conditionIndex = 0;
let position = 0;
let frameRequest = null;
let wallTime = 0;
let width = 0;
let height = 0;
let request = 0;
const comparison = createComparison(render);

const conditionSteps = CONDITIONS.map(([, label], index) => {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'condition-step';
  button.textContent = label;
  button.addEventListener('click', () => {
    jumpToCondition(index, performance.now());
    render();
  });
  return button;
});
conditionStrip.append(...conditionSteps);
conditionSteps[conditionIndex].setAttribute('aria-current', 'step');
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

function trialKey() {
  return `${CONDITIONS[conditionIndex][0]}:${repeat.value}`;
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

function draw(tracks, elapsed) {
  ctx.clearRect(0, 0, width, height);
  if (height <= 0) {
    get('readout').replaceChildren();
    return;
  }
  const left = width / 2 - 0.6 * height;
  const right = width / 2 + 0.55 * height;
  const top = 0.15 * height;
  const bottom = 0.65 * height;
  const targetX = right + 0.05 * height;
  const y = value => bottom - value * (bottom - top);
  const enabled = [2, 1, 0].filter(i => recordChecks[i].checked);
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
      const dash = recording === 0 ? [] : recording === 2 ? [2, 4] : [8, 5];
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
      if (level === null || (i === 1 && recording === 0 && !showTargetTrail && !showPolar && enabled.length === 1)) return;
      ctx.setLineDash([]);
      const hue = i === 0 && recording < 2 ? sample(tracks[recording], elapsed)?.[5] : null;
      ctx.fillStyle = hue == null ? color : `hsl(${hue} 100% 50%)`;
      ctx.strokeStyle = ctx.fillStyle;
      ctx.beginPath();
      const radius = Math.max(2, height * (i === 0 && recording === 0 ? .03 : .013));
      const currentY = y(level);
      if (i === 3) {
        ctx.moveTo(currentX, currentY - radius);
        ctx.lineTo(currentX + radius, currentY);
        ctx.lineTo(currentX, currentY + radius);
        ctx.lineTo(currentX - radius, currentY);
        ctx.closePath();
      } else ctx.arc(currentX, currentY, radius, 0, 2 * Math.PI);
      if (recording === 0 && i < 2) ctx.fill();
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
  setText(get('screen-instruction'), `Follow the dot -- ${Math.round((duration - position) / 1000)}s remaining`);
  const key = trialKey();
  draw(dataset.get(key), position);
  const recordings = [0, 1, 2].filter(i => recordChecks[i].checked);
  comparison.render(key, position, recordings, dataset === published, frameRequest !== null);
}

function stop() {
  if (frameRequest !== null) cancelAnimationFrame(frameRequest);
  frameRequest = null;
  setText(playLabel, 'Play');
  fit(playLabel);
}

function tick(now) {
  position = Math.min(duration, Math.max(position, now - wallTime));
  if (position === duration) {
    if (autoAdvance.checked && conditionIndex + 1 < conditionSteps.length) {
      jumpToCondition(conditionIndex + 1, now);
    } else stop();
  }
  if (frameRequest !== null) frameRequest = requestAnimationFrame(tick);
  render();
}

function resetTrialPosition() {
  position = Math.min(duration, Math.max(...dataset.get(trialKey()).map(track =>
    track.find(frame => frame[1] !== null)?.[0] ?? 0)));
  setText(get('position-info'), `Matched trial · ${CONDITIONS[conditionIndex][1]} · Repeat ${repeat.value}`);
}

function jumpToCondition(index, now) {
  conditionSteps[conditionIndex].removeAttribute('aria-current');
  conditionIndex = index;
  const button = conditionSteps[index];
  button.setAttribute('aria-current', 'step');
  const left = button.offsetLeft;
  const right = left + button.offsetWidth;
  if (left < conditionStrip.scrollLeft) conditionStrip.scrollLeft = left;
  else if (right > conditionStrip.scrollLeft + conditionStrip.clientWidth) {
    conditionStrip.scrollLeft = right - conditionStrip.clientWidth;
  }
  resetTrialPosition();
  wallTime = now - position;
}

function selectTrial() {
  stop();
  resetTrialPosition();
  render();
}

function showDataset(next, status) {
  dataset = next;
  get('published').hidden = !published || dataset === published;
  setText(get('status'), status);
  setText(title, 'TRACKING');
  fit(title);
  restoreView();
  selectTrial();
}

function restoreView() {
  recordChecks.forEach((box, i) => { box.checked = i === 0; });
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
repeat.addEventListener('change', selectTrial);
for (const control of document.querySelectorAll('.settings input[type="checkbox"]')) {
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
    const next = data.format === ORIGINAL_FORMAT ? readOriginal(data) : timedGrid(readReplay(data));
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

document.fonts.ready.then(() => {
  const style = getComputedStyle(conditionSteps[0]);
  const font = `${style.fontWeight} ${style.fontSize} Arial`;
  const letterSpacing = parseFloat(style.letterSpacing) || 0;
  const widths = conditionSteps.map(button =>
    measureNaturalWidth(prepareWithSegments(button.textContent, font, {letterSpacing})));
  conditionStrip.style.setProperty('--condition-label-width', `${Math.ceil(Math.max(...widths))}px`);
});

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

async function loadComparison() {
  try {
    const response = await fetch('pilot-waveform-replay.json');
    if (!response.ok) throw new Error('Published comparisons unavailable');
    comparison.setData(await response.json());
  } catch {
    comparison.fail();
  }
  render();
}

loadPublished();
loadComparison();
