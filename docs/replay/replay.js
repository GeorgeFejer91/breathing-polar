import {CONDITIONS, DURATION, MAX_FILE_BYTES, STEP, averageTracks, makeDemo, readReplay} from './data.js';
import {measureNaturalWidth, prepareWithSegments} from './pretext/layout.js';

const get = id => document.getElementById(id);
const condition = get('condition');
const repeat = get('repeat');
const seek = get('seek');
const play = get('play');
const playLabel = play.querySelector('span');
const chart = get('chart');
const cursor = get('cursor');
const ctx = chart.getContext('2d');
const trailFrames = Math.round(10 / STEP);
const canvasInset = {left: 36, right: 12, top: 13, bottom: 30};
const modeLabels = {2: 'ChestPCA', 3: 'ChestDT'};
const labels = ['Target', 'Vernier', 'Polar'];
const colors = ['#1c344b', '#006f68', '#a63f0f'];
const demo = makeDemo();
let published = null;
let dataset = demo;
let shown = [];
let polar = 2;
let position = 0;
let frameRequest = null;
let timeOrigin = 0;

for (const [value, label] of CONDITIONS) condition.add(new Option(label, value));
for (let i = 1; i <= 6; i++) repeat.add(new Option(String(i), String(i)));
seek.max = DURATION;

function makeLane(name) {
  const section = document.createElement('section');
  section.className = 'lane';
  section.setAttribute('aria-label', name);
  const title = document.createElement('h3');
  title.textContent = name;
  const trail = document.createElement('canvas');
  trail.className = 'trail';
  trail.setAttribute('aria-hidden', 'true');
  const values = document.createElement('dl');
  values.className = 'values';
  const amounts = [];
  labels.forEach(label => {
    const value = document.createElement('div');
    const term = document.createElement('dt');
    term.textContent = label;
    const amount = document.createElement('dd');
    value.append(term, amount);
    values.append(value);
    amounts.push(amount);
  });
  section.append(title, trail, values);
  return {section, trail, pen: trail.getContext('2d'), amounts};
}

function prepareTrails() {
  const dpr = window.devicePixelRatio || 1;
  for (const lane of shown) {
    lane.width = lane.trail.clientWidth;
    lane.height = lane.trail.clientHeight;
    lane.trail.width = Math.round(lane.width * dpr);
    lane.trail.height = Math.round(lane.height * dpr);
    lane.pen.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
}

function drawTrail({pen, width, height, track}, currentFrame) {
  const lastX = width - 11;
  const y = value => 9 + (1 - value) * (height - 18);
  pen.clearRect(0, 0, width, height);
  pen.strokeStyle = '#d5dfd9';
  pen.lineWidth = 1;
  pen.beginPath();
  for (const level of [0, 0.25, 0.5, 0.75, 1]) {
    pen.moveTo(0, y(level));
    pen.lineTo(lastX, y(level));
  }
  pen.moveTo(lastX, y(0));
  pen.lineTo(lastX, y(1));
  pen.stroke();

  const channels = [0, 1, polar];
  channels.forEach((channel, index) => {
    pen.strokeStyle = colors[index];
    pen.lineWidth = index === 0 ? 2 : 1.8;
    pen.setLineDash(index === 2 ? [4, 3] : []);
    pen.beginPath();
    let joined = false;
    for (let frame = Math.max(0, currentFrame - trailFrames); frame <= currentFrame; frame++) {
      const value = track[frame][channel];
      if (value === null) {
        joined = false;
        continue;
      }
      const x = lastX * (1 - (currentFrame - frame) / trailFrames);
      if (joined) pen.lineTo(x, y(value));
      else pen.moveTo(x, y(value));
      joined = true;
    }
    pen.stroke();
  });
  pen.setLineDash([]);
  channels.forEach((channel, index) => {
    const value = track[currentFrame][channel];
    if (value === null) return;
    const dotY = y(value);
    pen.beginPath();
    if (index === 1) {
      pen.moveTo(lastX, dotY - 5);
      pen.lineTo(lastX + 5, dotY);
      pen.lineTo(lastX, dotY + 5);
      pen.lineTo(lastX - 5, dotY);
      pen.closePath();
    } else pen.arc(lastX, dotY, index === 0 ? 7 : 3.5, 0, 2 * Math.PI);
    pen.fillStyle = index === 2 ? 'white' : colors[index];
    pen.strokeStyle = index === 2 ? colors[index] : 'white';
    pen.lineWidth = 1.5;
    pen.fill();
    pen.stroke();
  });
}

function renderPosition() {
  const frame = Math.min(Math.floor(position / STEP + 1e-8), Math.round(DURATION / STEP));
  seek.value = position;
  const time = `${position.toFixed(1)} s`;
  const spoken = `${position.toFixed(1)} seconds of ${DURATION}`;
  if (get('time').textContent !== time) get('time').textContent = time;
  if (frameRequest === null) seek.setAttribute('aria-valuetext', spoken);
  const width = chart.clientWidth - canvasInset.left - canvasInset.right;
  cursor.style.left = `${canvasInset.left + position / DURATION * width}px`;
  for (const lane of shown) {
    const {track, amounts} = lane;
    if (lane.previousFrame !== frame) {
      drawTrail(lane, frame);
      lane.previousFrame = frame;
    }
    const sample = track[frame];
    [0, 1, polar].forEach((channel, index) => {
      const value = sample[channel];
      const display = value === null ? '—' : value.toFixed(2);
      if (amounts[index].textContent !== display) amounts[index].textContent = display;
    });
  }
}

function drawTraces() {
  const {clientWidth: width, clientHeight: height} = chart;
  const dpr = window.devicePixelRatio || 1;
  chart.width = Math.round(width * dpr);
  chart.height = Math.round(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const plotWidth = width - canvasInset.left - canvasInset.right;
  const plotHeight = height - canvasInset.top - canvasInset.bottom;
  const x = t => canvasInset.left + t / DURATION * plotWidth;
  const y = value => canvasInset.top + (1 - value) * plotHeight;
  ctx.font = '12px Arial';
  ctx.strokeStyle = '#d5dfd9';
  ctx.fillStyle = '#4b5c61';
  ctx.lineWidth = 1;
  ctx.setLineDash([]);
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const level of [0, 0.25, 0.5, 0.75, 1]) {
    ctx.beginPath();
    ctx.moveTo(x(0), y(level));
    ctx.lineTo(x(DURATION), y(level));
    ctx.stroke();
    if (level % 0.5 === 0) ctx.fillText(String(level), x(0) - 6, y(level));
  }
  ctx.textAlign = 'center';
  for (let second = 0; second <= DURATION; second += 10) {
    ctx.beginPath();
    ctx.moveTo(x(second), y(0));
    ctx.lineTo(x(second), y(1));
    ctx.stroke();
    ctx.fillText(`${second}s`, x(second), y(0) + 17);
  }
  for (const {track, dash} of shown) {
    ctx.setLineDash(dash);
    [0, 1, polar].forEach((channel, index) => {
      ctx.strokeStyle = colors[index];
      ctx.lineWidth = 1.65;
      ctx.beginPath();
      let joined = false;
      track.forEach((frame, i) => {
        const value = frame[channel];
        if (value === null) {
          joined = false;
          return;
        }
        if (joined) ctx.lineTo(x(i * STEP), y(value));
        else ctx.moveTo(x(i * STEP), y(value));
        joined = true;
      });
      ctx.stroke();
    });
  }
}

function selectTracks() {
  const [pilot1, pilot2] = dataset.get(`${condition.value}:${repeat.value}`);
  const tracks = [
    {id: 'pilot1', name: 'Pilot 1', dash: [], track: pilot1},
    {id: 'pilot2', name: 'Pilot 2', dash: [7, 4], track: pilot2},
  ];
  if (get('average').checked) {
    tracks.push({id: 'average', name: 'Average', dash: [2, 4], track: averageTracks(pilot1, pilot2)});
  }
  shown = tracks.filter(({id}) => get(id).checked).map(track => ({...track, ...makeLane(track.name)}));
  get('lanes').replaceChildren(...shown.map(({section}) => section));
  get('empty').hidden = shown.length > 0;
  cursor.hidden = shown.length === 0;
  get('gain').textContent = CONDITIONS.find(([key]) => key === condition.value)[2];
  get('method').textContent = modeLabels[polar];
  prepareTrails();
  drawTraces();
  renderPosition();
}

function measurePlayLabel() {
  const style = getComputedStyle(playLabel);
  const font = `${style.fontWeight} ${style.fontSize} Arial`;
  const prepared = prepareWithSegments(playLabel.textContent, font);
  playLabel.dataset.fit = measureNaturalWidth(prepared) <= playLabel.clientWidth ? 'one-line' : 'wrap';
}

function stop() {
  if (frameRequest !== null) cancelAnimationFrame(frameRequest);
  frameRequest = null;
  playLabel.textContent = 'Play trial';
  measurePlayLabel();
  renderPosition();
}

function tick(now) {
  position = Math.min(DURATION, (now - timeOrigin) / 1000);
  if (position === DURATION) stop();
  else {
    renderPosition();
    frameRequest = requestAnimationFrame(tick);
  }
}

play.addEventListener('click', () => {
  if (frameRequest !== null) return stop();
  if (position === DURATION) position = 0;
  timeOrigin = performance.now() - 1000 * position;
  playLabel.textContent = 'Pause trial';
  measurePlayLabel();
  frameRequest = requestAnimationFrame(tick);
});
seek.addEventListener('input', () => {
  position = Number(seek.value);
  stop();
});
for (const select of [condition, repeat]) select.addEventListener('change', () => {
  stop();
  position = 0;
  selectTracks();
});
for (const checkbox of document.querySelectorAll('input[type="checkbox"]')) {
  checkbox.addEventListener('change', selectTracks);
}
for (const radio of document.querySelectorAll('[name="polar"]')) {
  radio.addEventListener('change', () => {
    polar = Number(radio.value);
    selectTracks();
  });
}

function showDataset(nextDataset, status) {
  dataset = nextDataset;
  position = 0;
  stop();
  selectTracks();
  get('status').textContent = status;
  get('demo').hidden = !published && dataset === demo;
  get('demo').textContent = dataset === demo ? 'Show pilot recordings' : 'Show synthetic demo';
}

const publishedStatus = 'Pilot recordings loaded. Values show relative display height.';
const demoStatus = 'Synthetic demo. Open a replay file to view other recordings.';
let sourceRevision = 0;
get('file').addEventListener('change', async ({currentTarget}) => {
  const file = currentTarget.files[0];
  currentTarget.value = '';
  if (!file) return;
  const revision = ++sourceRevision;
  try {
    if (file.size > MAX_FILE_BYTES) throw new Error('This replay file exceeds 16 MB.');
    const nextDataset = readReplay(JSON.parse(await file.text()));
    if (revision !== sourceRevision) return;
    showDataset(nextDataset, 'Local pilot replay loaded. The file stays in this tab.');
  } catch (error) {
    if (revision === sourceRevision) get('status').textContent = error instanceof SyntaxError
      ? 'This file is not valid replay JSON.' : error.message;
  }
});
get('demo').addEventListener('click', () => {
  sourceRevision++;
  if (dataset === demo && published) showDataset(published, publishedStatus);
  else showDataset(demo, demoStatus);
  if (get('demo').hidden) get('file').focus();
});

selectTracks();
new ResizeObserver(() => {
  for (const lane of shown) lane.previousFrame = null;
  prepareTrails();
  drawTraces();
  renderPosition();
  measurePlayLabel();
}).observe(chart);
document.fonts.ready.then(measurePlayLabel);

async function loadPublishedReplay() {
  try {
    const response = await fetch('pilot-replay.json');
    if (!response.ok) throw new Error('Published replay unavailable');
    published = readReplay(await response.json());
    if (sourceRevision === 0) showDataset(published, publishedStatus);
    else get('demo').hidden = false;
  } catch {
    if (sourceRevision === 0) get('status').textContent = 'Pilot replay unavailable. Showing the synthetic demo.';
  }
}

loadPublishedReplay();
