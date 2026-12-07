import {ADDITIONAL_RANKED_TRACKERS, createComparison, DASH, MAX_AGE_MS, loadWinnerCatalog} from './comparison.js?v=ranked-pair-v1';
import {CONDITIONS, DURATION, MAX_FILE_BYTES, MAX_FRAME_AGE_MS, ORIGINAL_FORMAT, atOrBefore, makeDemo, readOriginal, readReplay, timedGrid} from './data.js?v=trial-gain';
import {measureNaturalWidth, prepareWithSegments} from './pretext/layout.js';
import {createAirflow, sampleAirflow} from './airflow.js?v=target-phase';
import {loadFeedbackAgreement} from './feedback-agreement.js?v=live-candidate-filters';

const get = id => document.getElementById(id);
function openLinkedPlot() {
  const section = get(location.hash.slice(1));
  if (section instanceof HTMLDetailsElement) section.open = true;
}
window.addEventListener('hashchange', openLinkedPlot);
openLinkedPlot();
get('feedback-span-link').addEventListener('click', event => {
  if (!event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) get('feedback-span').open = true;
});
const conditionStrip = get('condition-steps');
const conditionPlayhead = get('condition-playhead');
const seek = get('seek');
const play = get('play');
const playIcon = play.querySelector('svg');
const playLabel = play.querySelector('span');
const screen = get('screen');
const ctx = screen.getContext('2d');
const title = get('screen-title');
const avatar = get('belt-avatar');
const avatarSource = get('avatar-source');
const airflow = createAirflow(avatar, get('airflow'), get('airflow-phase'));
function setAvatarSource(value) {
  if (avatarSource.textContent === value) return;
  setText(avatarSource, value);
  fit(avatarSource);
}
avatar.addEventListener('load', () => {
  if (!avatar.duration) return showAvatarStill();
  avatar.parentElement.dataset.ready = '';
  render();
});
function showAvatarStill() {
  airflow(null);
  delete avatar.parentElement.dataset.ready;
  avatar.parentElement.dataset.still = '';
  avatar.hidden = true;
  setAvatarSource('Sensor placement · still view');
}
avatar.addEventListener('error', showAvatarStill);
import('./vendor/model-viewer/model-viewer.min.js').catch(showAvatarStill);
const recordChecks = ['pilot1', 'pilot2', 'average'].map(get);
const targetTrailControl = get('target-trail');
const gainControl = get('trial-gain');
const controlView = get('control-view');
const names = ['Pilot 1', 'Pilot 2', 'Average'];
const TRAIL_MS = 5000;
const repeatCount = 6;
const trialDuration = DURATION * 1000;
const trials = Array.from({length: repeatCount}, (_, round) => CONDITIONS.map(([condition, breathing, target, gain], conditionIndex) => ({
  key: `${condition}:${round + 1}`, label: `${breathing} · ${target}`, conditionIndex, repeat: round + 1, gain,
}))).flat();
const trialCount = trials.length;
const duration = trialDuration * trialCount;
const demo = timedGrid(makeDemo());
let dataset = demo;
let published = null;
let position = 0;
let activeTrial = -1;
let frameRequest = null;
let autoplayPending = true;
let wallTime = 0;
let width = 0;
let height = 0;
let request = 0;
const comparison = createComparison(render);

const conditionSteps = CONDITIONS.map(([condition, breathing, target], index) => {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'condition-step';
  button.dataset.condition = condition;
  const breathingLabel = document.createElement('span');
  const targetLabel = document.createElement('span');
  breathingLabel.textContent = breathing;
  targetLabel.textContent = target;
  button.append(breathingLabel, targetLabel);
  button.addEventListener('click', () => {
    const roundStart = Math.floor(trialIndex() / CONDITIONS.length) * CONDITIONS.length;
    jumpToTrial(roundStart + index);
  });
  return button;
});
conditionPlayhead.before(...conditionSteps);

function setText(element, value) {
  if (element.textContent !== value) element.textContent = value;
}

function fit(element, availableWidth = element.clientWidth) {
  if (!availableWidth || !element.textContent) return;
  const style = getComputedStyle(element);
  const font = `${style.fontWeight} ${style.fontSize} Arial`;
  const letterSpacing = parseFloat(style.letterSpacing) || 0;
  const measured = measureNaturalWidth(prepareWithSegments(element.textContent, font, {letterSpacing}));
  element.dataset.fit = measured <= availableWidth ? 'one-line' : 'wrap';
}

function fitPlayLabel() {
  const style = getComputedStyle(play);
  const availableWidth = play.clientWidth - playIcon.getBoundingClientRect().width -
    parseFloat(style.paddingLeft) - parseFloat(style.paddingRight) - parseFloat(style.columnGap);
  fit(playLabel, availableWidth);
}

function formatTime(ms) {
  const tenths = Math.floor(ms / 100);
  return `${Math.floor(tenths / 600)}:${String(Math.floor(tenths / 10) % 60).padStart(2, '0')}.${tenths % 10}`;
}

function trialIndex() {
  return Math.min(trialCount - 1, Math.floor(position / trialDuration));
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

// A single body can show one trace. Prefer the selected average, then the first selected pilot.
function poseAvatar(key, tracks, elapsed) {
  if (!avatar.loaded || !avatar.duration || avatar.hidden) return;
  const recording = recordChecks[2].checked ? 2 : recordChecks.findIndex(box => box.checked);
  const measured = dataset === published && comparison.ready;
  const levelAt = time => measured ? comparison.beltPose(key, time, recording) : signal(tracks, recording, 2, time);
  const value = recording < 0 ? null : levelAt(elapsed);
  const targetAt = time => signal(tracks, recording, 1, time);
  airflow(controlView.checked || recording < 0 || targetAt(elapsed) === null
    ? null : sampleAirflow(targetAt, elapsed, trialDuration));
  const source = measured ? 'Vernier' : 'Feedback';
  setAvatarSource(recording < 0 ? 'No recording selected'
    : value === null ? source + ' sample unavailable' : source + ' motion · ' + names[recording]);
  // Scrub the linear clip on the replay clock, stopping just short of its loop point.
  const pose = Math.min(value ?? 0.5, 0.99999) * avatar.duration;
  if (Math.abs(avatar.currentTime - pose) > 0.000001) avatar.currentTime = pose;
}

function drawWaveform(trace, elapsed, left, right, y) {
  const {points, index, level, color, recording, symbol, dashOffset = 0} = trace;
  const start = elapsed - TRAIL_MS;
  const x = time => right - (elapsed - time) / TRAIL_MS * (right - left);
  const first = Math.max(0, atOrBefore(points, start, point => point[0]));
  let previous = -Infinity;
  ctx.strokeStyle = ctx.fillStyle = color;
  ctx.setLineDash(DASH[recording]);
  ctx.lineDashOffset = dashOffset;
  ctx.beginPath();
  for (let i = first; i <= index; i++) {
    const [time, value] = points[i];
    if (time < start || value === null) {
      previous = -Infinity;
      continue;
    }
    if (time - previous > MAX_AGE_MS) ctx.moveTo(x(time), y(value));
    else ctx.lineTo(x(time), y(value));
    previous = time;
  }
  ctx.stroke();
  ctx.lineDashOffset = 0;
  if (level !== null) {
    ctx.save();
    ctx.translate(x(points[index][0]), y(level));
    const size = Math.max(6, height * .028);
    ctx.scale(size / 12, size / 12);
    ctx.translate(-6, -6);
    ctx.fill(symbol);
    ctx.restore();
  }
}

function draw(tracks, elapsed, chart, recordings) {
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
  const low = chart?.low ?? 0;
  const high = chart?.high ?? 1;
  const y = value => bottom - (value - low) / (high - low) * (bottom - top);
  const showTargetTrail = targetTrailControl.checked;
  const metrics = controlView.checked ? [] : [
    [1, '#aaa', showTargetTrail, 'Target', get('target').checked],
    [2, '#0f0', true, 'Participant feedback', get('vernier').checked],
  ];
  const text = [];
  ctx.strokeStyle = '#333';
  ctx.lineWidth = 1;
  ctx.setLineDash([]);
  ctx.strokeRect(left, top, right - left, bottom - top);
  if (controlView.checked && chart) {
    ctx.setLineDash([3, 5]);
    ctx.beginPath();
    for (const level of [0, 1]) {
      ctx.moveTo(left, y(level));
      ctx.lineTo(right, y(level));
    }
    ctx.stroke();
  }
  for (const recording of [...recordings].reverse()) {
    const parts = [];
    metrics.forEach(([channel, color, trail, name, checked], i) => {
      if (!checked) return;
      const level = signal(tracks, recording, channel, elapsed);
      parts.push(`${name} ${level === null ? '—' : level.toFixed(2)}`);
      const currentX = i === 0 ? targetX : right;
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(1.25, height * .0028);
      ctx.setLineDash(DASH[recording]);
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
      if (level === null || (i === 1 && recording === 0 && !showTargetTrail && !chart && recordings.length === 1)) return;
      ctx.setLineDash([]);
      const hue = i === 0 && recording < 2 ? sample(tracks[recording], elapsed)?.[5] : null;
      ctx.fillStyle = hue == null ? color : `hsl(${hue} 100% 50%)`;
      ctx.strokeStyle = ctx.fillStyle;
      ctx.beginPath();
      const radius = Math.max(2, height * (i === 0 && recording === 0 ? .03 : .013));
      const currentY = y(level);
      ctx.arc(currentX, currentY, radius, 0, 2 * Math.PI);
      if (recording === 0) ctx.fill();
      else ctx.stroke();
    });
    for (const trace of chart?.series ?? []) {
      if (trace.recording !== recording || trace.id === 'target') continue;
      ctx.lineWidth = Math.max(1.25, height * .0028);
      drawWaveform(trace, elapsed, left, right, y);
      parts.push(`${trace.label} ${trace.level === null ? '—' : trace.level.toFixed(2)}`);
    }
    if (parts.length) text.push(`${names[recording]} · ${parts.join(' · ')}`);
  }
  const value = text.reverse().join('  |  ');
  setText(get('readout'), value);
}

function revealCondition(button) {
  if (conditionStrip.contains(document.activeElement) && document.activeElement.matches(':focus-visible')) return;
  const left = button.offsetLeft;
  const right = left + button.offsetWidth;
  if (left < conditionStrip.scrollLeft) conditionStrip.scrollLeft = left;
  else if (right > conditionStrip.scrollLeft + conditionStrip.clientWidth) {
    conditionStrip.scrollLeft = right - conditionStrip.clientWidth;
  }
}

function render() {
  const index = trialIndex();
  const {key, label, conditionIndex, repeat, gain} = trials[index];
  const elapsed = position - index * trialDuration;
  if (index !== activeTrial) {
    if (activeTrial >= 0) conditionSteps[trials[activeTrial].conditionIndex].removeAttribute('aria-current');
    activeTrial = index;
    const button = conditionSteps[conditionIndex];
    button.setAttribute('aria-current', 'step');
    conditionPlayhead.style.gridColumn = `${conditionIndex + 1} / span 1`;
    revealCondition(button);
    setText(get('position-info'), `Matched trial ${index + 1} of ${trialCount} · ${label} · Repeat ${repeat} of ${repeatCount}`);
  }
  conditionPlayhead.style.setProperty('--condition-progress', elapsed / trialDuration);
  seek.value = position / 1000;
  setText(get('time'), formatTime(position));
  if (frameRequest === null) {
    seek.setAttribute('aria-valuetext', `${(position / 1000).toFixed(1)} seconds, trial ${index + 1} of ${trialCount}`);
  }
  const seconds = Math.round((trialDuration - elapsed) / 1000);
  setText(get('screen-instruction'), controlView.checked
    ? `Vernier comparison · ${seconds}s remaining` : `Follow the dot -- ${seconds}s remaining`);
  const recordings = [0, 1, 2].filter(i => recordChecks[i].checked);
  const tracks = dataset.get(key);
  const chart = comparison.render(key, elapsed, recordings, dataset === published, frameRequest !== null,
    !controlView.checked && get('target').checked ? tracks : null, !controlView.checked && gainControl.checked ? gain : null);
  poseAvatar(key, tracks, elapsed);
  draw(tracks, elapsed, chart, recordings);
}

function stop() {
  if (frameRequest !== null) cancelAnimationFrame(frameRequest);
  frameRequest = null;
  delete play.dataset.playing;
  setText(playLabel, 'Play');
  fitPlayLabel();
}

function start() {
  if (position >= duration) position = 0;
  wallTime = performance.now() - position;
  play.dataset.playing = '';
  setText(playLabel, 'Pause');
  fitPlayLabel();
  seek.removeAttribute('aria-valuetext');
  frameRequest = requestAnimationFrame(tick);
}

function tick(now) {
  position = Math.min(duration, Math.max(position, now - wallTime));
  if (position === duration) stop();
  else frameRequest = requestAnimationFrame(tick);
  render();
}

function jumpToTrial(index) {
  const {key} = trials[index];
  const tracks = dataset.get(key);
  const firstFrame = Math.max(dataset === published ? comparison.firstSampleTime(key) : 0,
    ...tracks.map(track => track.find(frame => frame[1] !== null)?.[0] ?? 0));
  position = index * trialDuration + (firstFrame < trialDuration ? firstFrame : 0);
  wallTime = performance.now() - position;
  render();
}

function showDataset(next, status) {
  dataset = next;
  get('published').hidden = !published || dataset === published;
  setText(get('status'), status);
  setText(title, 'TRACKING');
  fit(title);
  restoreView(next === published || next === demo);
  if (!gainControl.disabled) {
    comparison.select('default');
    get('vernier').checked = false;
  }
  stop();
  jumpToTrial(trialIndex());
}

function restoreView(useReplayDefaults = false) {
  setControlView(false);
  recordChecks.forEach((box, i) => {
    box.checked = useReplayDefaults ? box.defaultChecked : i === 0;
  });
  get('target').checked = get('vernier').checked = true;
  targetTrailControl.checked = useReplayDefaults && targetTrailControl.defaultChecked;
  gainControl.checked = false;
  comparison.select('none');
}

function setControlView(enabled, readouts = []) {
  controlView.checked = enabled;
  gainControl.disabled = enabled || dataset !== published || !comparison.ready;
  for (const id of ['other-waveform-options', 'participant-display', 'participant-comparison-notes', 'default-view-note']) {
    get(id).hidden = enabled;
  }
  for (const id of ['control-waveforms', 'control-comparison-note']) get(id).hidden = !enabled;
  if (enabled) comparison.loadControl(readouts);
}

controlView.addEventListener('change', () => { setControlView(controlView.checked); render(); });
play.addEventListener('click', () => {
  autoplayPending = false;
  if (frameRequest !== null) {
    stop();
    return render();
  }
  start();
});
seek.addEventListener('input', () => {
  autoplayPending = false;
  stop();
  position = Math.max(0, Math.min(duration, Number(seek.value) * 1000));
  render();
});
for (const control of [...recordChecks, get('target'), targetTrailControl, get('vernier'), gainControl]) {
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
  fitPlayLabel();
  render();
  revealCondition(conditionSteps[trials[activeTrial].conditionIndex]);
}).observe(get('screen-box'));
const avatarTitle = get('avatar-title');
new ResizeObserver(() => {
  fit(avatarTitle);
  fit(avatarSource);
}).observe(avatarTitle);
seek.max = duration / 1000;

function widestLabel(elements, wrap = false) {
  const style = getComputedStyle(elements[0]);
  const font = `${style.fontWeight} ${style.fontSize} Arial`;
  const letterSpacing = parseFloat(style.letterSpacing) || 0;
  const labels = Array.from(elements, element => element.textContent);
  const runs = wrap ? labels.flatMap(label => label.split(' ')) : labels;
  return Math.ceil(Math.max(...runs.map(text =>
    measureNaturalWidth(prepareWithSegments(text, font, {letterSpacing})))));
}

function fitWaveformOptions() {
  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
  const waveOptions = get('waveform-options');
  const waveformWidth = Math.max(
    widestLabel(waveOptions.querySelectorAll('.comparison-label')) / rem + 4.65,
    widestLabel(waveOptions.querySelectorAll('legend')) / rem,
  );
  document.querySelector('.settings').style.setProperty('--waveform-column-width', `${waveformWidth}rem`);
}

const comparisonLabels = new ResizeObserver(entries => {
  for (const {target, contentRect} of entries) fit(target, contentRect.width);
});

document.fonts.ready.then(() => {
  const creatorLabel = get('creator-credit-label');
  if (creatorLabel) {
    new ResizeObserver(([entry]) => fit(creatorLabel, entry.contentRect.width)).observe(creatorLabel);
  }
  fit(get('gain-label'));
  const quietLabels = new ResizeObserver(entries => entries.forEach(entry => fit(entry.target, entry.contentRect.width)));
  for (const id of ['quiet-direct-label', 'quiet-zoom-label', 'feedback-span-label', 'turn-stop-label', 'height-adjustment-label', 'rest-gain-box-label']) quietLabels.observe(get(id));
  const controlLabel = get('control-view-label');
  new ResizeObserver(([entry]) => fit(controlLabel, entry.contentRect.width)).observe(controlLabel);
  document.querySelectorAll('#waveform-options .comparison-label, #control-chart-key .comparison-label')
    .forEach(label => comparisonLabels.observe(label));
  for (const id of ['control-scores', 'uncued-change-table', 'control-repeat-scores', 'paired-depth-scores', 'axis-scores', 'height-adjustment-scores']) {
    const table = get(id);
    for (const header of table.querySelectorAll('thead th:not(:first-child)')) {
      header.style.setProperty('--control-score-width', `${widestLabel([header]) + 20}px`);
    }
  }
  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
  const breathingWidth = widestLabel(conditionSteps.map(button => button.firstElementChild), true);
  const targetWidth = widestLabel(conditionSteps.map(button => button.lastElementChild), true);
  conditionStrip.style.setProperty('--condition-label-width', `${Math.max(breathingWidth, targetWidth) / rem}rem`);
  fitWaveformOptions();
});

async function loadPublished() {
  const waveforms = loadComparison();
  const winners = loadWinnerCatalog().then(async entries => {
    comparison.setWinners(entries);
    await document.fonts.ready;
    document.querySelectorAll('#tracker-panel .comparison-label').forEach(label => comparisonLabels.observe(label));
    fitWaveformOptions();
    return entries;
  }).catch(() => {
    const status = get('winner-status');
    setText(status, 'The benchmark winner list could not load.');
    status.hidden = false;
    return [];
  });
  const leaderboard = loadFeedbackAgreement(
    winners.then(entries => [...entries, ...ADDITIONAL_RANKED_TRACKERS]), comparison.setWinnerRanks,
    () => { comparison.select('leaders'); render(); },
  );
  comparison.loadControlScores();
  let status = 'Pilot recordings loaded.';
  const firstReservedTrial = trials.findIndex(trial => trial.repeat === 5);
  try {
    const response = await fetch(new URL('pilot-original-replay.json', import.meta.url));
    if (!response.ok) throw new Error('Published replay unavailable');
    const payload = await response.json();
    const data = readOriginal(payload);
    await Promise.all([waveforms, winners, leaderboard]);
    published = data;
  } catch {
    status = 'Pilot replay unavailable. Showing synthetic matched trials.';
  }
  if (request === 0) {
    const shouldPlay = frameRequest !== null ||
      (autoplayPending && !matchMedia('(prefers-reduced-motion: reduce)').matches);
    const params = new URLSearchParams(location.search);
    const plot = params.get('plot');
    if (published) {
      const requested = plot === 'control'
        ? trials.findIndex(trial => trial.key === `${params.get('condition')}:${params.get('repeat')}`) : -1;
      position = (requested < 0 ? firstReservedTrial : requested) * trialDuration;
    }
    showDataset(published ?? demo, status);
    if (published && plot === 'control') {
      setControlView(true, params.getAll('readout'));
      const pilot = params.get('pilot');
      if (pilot === '1' || pilot === '2') {
        recordChecks.forEach((box, index) => { box.checked = index === Number(pilot) - 1; });
      }
      render();
    } else {
      if (published && params.has('readout')) {
        comparison.selectRanked(params.getAll('readout'));
        render();
      } else if (published && plot === 'harmonic') {
        comparison.select('harmonic');
        render();
      }
      if (shouldPlay) start();
    }
  } else if (published) {
    get('published').hidden = false;
  }
}

async function loadComparison() {
  try {
    const response = await fetch(new URL('pilot-waveform-replay.json', import.meta.url));
    if (!response.ok) throw new Error('Published comparisons unavailable');
    comparison.setData(await response.json());
  } catch {
    comparison.fail();
  }
}

loadPublished();
