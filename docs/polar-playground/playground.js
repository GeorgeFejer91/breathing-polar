import { PolarAccelerometer } from './polar.js';
import { BreathSignal, RadiusDriver, DEFAULTS, PERIOD, GUIDE_MS } from './breath.js';
import { prepareWithSegments, measureLineStats } from './vendor/pretext-0.0.9.js';

const byId = (id) => document.getElementById(id);
const write = (node, value) => { if (node.textContent !== value) node.textContent = value; };
const connect = byId('connect');
const demo = byId('demo');
const calibrate = byId('calibrate');
const circle = byId('circle');
const plot = byId('plot');
const canvas = plot.getContext('2d');
const pause = byId('pause');
const settings = { ...DEFAULTS };
const trace = [];
const drawDelays = [];
let signal = new BreathSignal();
let driver = new RadiusDriver();
let source = '';
let transport;
let demoTimer;
let busy = false;
let paused = matchMedia('(prefers-reduced-motion: reduce)').matches;
let mode = 'waveform';
let amount = 0.5;
let lastReceived = -Infinity;
let lastDeviceTime = -Infinity;
let packetInterval = 0;
let processing = 0;
let missed = 0;
let pendingFrame;
let frameId = 0;
let lastPaint = -Infinity;
let lastMetrics = -Infinity;
let lastDrawnAmount;
let fitFrame = 0;
let calibrationWasActive = false;
let plotSize = plot.getBoundingClientRect();

function fresh(now) {
  return now - lastReceived <= settings.staleMs && !document.hidden;
}

function status(message) {
  write(byId('connection-status'), message);
  scheduleFit();
}

function controls() {
  connect.disabled = busy || source === 'simulation' || !navigator.bluetooth || !isSecureContext;
  write(connect, source === 'polar' && !busy ? 'Disconnect Polar' : 'Connect Polar H10');
  demo.disabled = busy || source === 'polar';
  write(demo, source === 'simulation' ? 'Stop simulation' : 'Try simulation');
  calibrate.disabled = busy || !fresh(performance.now()) || Boolean(signal.calibration);
  byId('reset-radius').disabled = mode !== 'phase';
  pause.setAttribute('aria-pressed', String(paused));
  write(pause, paused ? 'Resume circle' : 'Pause circle');
  write(byId('input-label'), source === 'simulation' ? 'Simulated input' : source === 'polar' ? 'Polar H10' : 'No input');
  scheduleFit();
}

function resetSource(kind) {
  source = kind;
  signal = new BreathSignal();
  signal.settings = settings;
  driver = new RadiusDriver();
  trace.length = drawDelays.length = 0;
  lastReceived = lastDeviceTime = -Infinity;
  packetInterval = processing = missed = 0;
  pendingFrame = undefined;
  calibrationWasActive = false;
  amount = 0.5;
  lastMetrics = lastPaint = -Infinity;
  write(byId('calibration-status'), 'Follow two inhale and exhale prompts to set direction and range.');
  controls();
  schedule();
}

function disconnect(message) {
  if (demoTimer) clearInterval(demoTimer);
  demoTimer = undefined;
  transport = null;
  resetSource('');
  status(message);
}

function schedule() {
  if (!frameId) frameId = requestAnimationFrame(render);
}

function scheduleFit() {
  if (!fitFrame) fitFrame = requestAnimationFrame(measureLabels);
}

// Text measurement is separate from the packet and animation paths.
const fitCache = new Map();
function measureLabels() {
  fitFrame = 0;
  const measurements = [];
  for (const node of document.querySelectorAll('[data-fit]')) {
    const width = node.clientWidth || node.getBoundingClientRect().width;
    if (!width) continue;
    const style = getComputedStyle(node);
    const font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    const key = `${font}|${node.textContent}`;
    let prepared = fitCache.get(key);
    if (!prepared) {
      prepared = prepareWithSegments(node.textContent.trim(), font);
      if (fitCache.size >= 64) fitCache.delete(fitCache.keys().next().value);
      fitCache.set(key, prepared);
    }
    const inner = width - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    if (inner > 0) measurements.push([node, measureLineStats(prepared, inner).lineCount > 1]);
  }
  for (const [node, wrapped] of measurements) node.dataset.wrap = String(wrapped);
}

function ingest({ samples, endMs }, receivedAt) {
  if (document.hidden || endMs <= lastDeviceTime || !samples.length) return;
  const gap = receivedAt - lastReceived;
  if (gap > settings.staleMs) {
    signal.clearHistory();
    if (Number.isFinite(lastReceived)) {
      signal.cancelCalibration('A packet gap interrupted calibration. Retry once the stream is steady.');
      trace.push({ at: receivedAt, wave: null, amount: null });
    }
  } else {
    packetInterval = packetInterval ? packetInterval + 0.2 * (gap - packetInterval) : gap;
  }
  const started = performance.now();
  const count = samples.length / 3;
  // The PMD timestamp orders packets. Browser arrival time drives presentation.
  for (let i = 0; i < count; i += 1) {
    const at = receivedAt - (count - 1 - i) * PERIOD;
    signal.sample(samples[3 * i], samples[3 * i + 1], samples[3 * i + 2], at, receivedAt);
  }
  lastReceived = receivedAt;
  lastDeviceTime = endMs;
  driver.observe(receivedAt, paused ? 0 : signal.direction, settings);
  const settling = receivedAt < (signal.movingUntil ?? 0);
  const plottedAmount = paused || settling ? amount : mode === 'phase' ? driver.value : signal.progress;
  if (signal.calibrated) trace.push({ at: receivedAt, wave: settling ? null : signal.filtered, amount: plottedAmount });
  while (trace.length > 600 || trace[0]?.at < receivedAt - 20500) trace.shift();
  const cost = performance.now() - started;
  processing += 0.2 * (cost - processing);
  pendingFrame = receivedAt;
  schedule();
}

function drawChart(now) {
  const { width, height } = plotSize;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const pixelWidth = Math.round(width * dpr);
  const pixelHeight = Math.round(height * dpr);
  if (plot.width !== pixelWidth || plot.height !== pixelHeight) {
    plot.width = pixelWidth;
    plot.height = pixelHeight;
  }
  canvas.setTransform(dpr, 0, 0, dpr, 0, 0);
  canvas.clearRect(0, 0, width, height);
  const left = 39, right = width - 10, top = 6, base = height - 18;
  const x = (at) => right - (now - at) / 20000 * (right - left);
  const y = (signalValue) => base - (0.08 + 0.84 * signalValue) * (base - top);
  canvas.font = '11px Tahoma, sans-serif';
  canvas.fillStyle = '#465d56';
  canvas.strokeStyle = '#d8e3dc';
  canvas.lineWidth = 1;
  canvas.beginPath();
  for (const value of [0, 0.5, 1]) {
    canvas.fillText(`${100 * value}%`, 2, y(value) + 3);
    canvas.moveTo(left, y(value));
    canvas.lineTo(right, y(value));
  }
  for (const seconds of [20, 10, 0]) {
    const mark = x(now - seconds * 1000);
    canvas.moveTo(mark, top);
    canvas.lineTo(mark, base);
    canvas.textAlign = seconds === 0 ? 'right' : 'left';
    canvas.fillText(seconds === 0 ? 'now' : `−${seconds} s`, mark, height - 3);
  }
  canvas.textAlign = 'left';
  canvas.stroke();
  canvas.save();
  canvas.beginPath();
  canvas.rect(left, top, right - left, base - top);
  canvas.clip();
  for (const [key, color, dash] of [['wave', '#147958', []], ['amount', '#506080', [4, 4]]]) {
    canvas.beginPath();
    canvas.lineWidth = key === 'wave' ? 2 : 1.2;
    canvas.setLineDash(dash);
    canvas.strokeStyle = color;
    let started = false;
    for (const point of trace) {
      if (!Number.isFinite(point[key])) { started = false; continue; }
      if (started) canvas.lineTo(x(point.at), y(point[key]));
      else canvas.moveTo(x(point.at), y(point[key]));
      started = true;
    }
    canvas.stroke();
  }
  canvas.restore();
}

function median(values) {
  const ordered = [...values].sort((a, b) => a - b);
  return ordered[Math.floor(ordered.length / 2)];
}

function render() {
  frameId = 0;
  const now = performance.now();
  const available = fresh(now);
  const ready = available && signal.calibrated;
  const motion = now < (signal.movingUntil ?? 0);
  const guide = signal.guide(now);
  const integrated = driver.advance(now, settings);
  if (!paused && ready && !motion) amount = mode === 'phase' ? integrated : signal.progress;
  if (amount !== lastDrawnAmount) {
    circle.style.transform = `scale(${0.26 + 0.74 * amount})`;
    lastDrawnAmount = amount;
  }
  if (pendingFrame !== undefined) {
    drawDelays.push(now - pendingFrame);
    if (drawDelays.length > 48) drawDelays.shift();
    pendingFrame = undefined;
  }
  if (now - lastPaint >= 34) {
    drawChart(now);
    lastPaint = now;
  }
  if (now - lastMetrics >= 125) {
    const phase = signal.direction === 1 ? 'Inhale' : signal.direction === -1 ? 'Exhale' : 'Still / uncertain';
    const heading = guide?.text || (motion && available ? 'Movement detected' : ready ? phase
      : available ? 'Ready to calibrate' : source ? 'Waiting for packets' : 'Waiting for input');
    const oldHeading = byId('phase').textContent;
    write(byId('phase'), heading);
    const detail = guide ? (guide.remaining ? `${guide.remaining} s · calibration ${guide.step + 1} of 4` : 'Using the last calibration samples.')
      : paused ? 'Circle paused.' : motion && available ? 'Circle paused while the strap settles.'
        : ready ? (signal.direction ? 'Measured chest movement' : 'Weak or flat motion signal')
          : available ? 'Set the inhale direction and waveform range.' : 'Connect a strap or try the simulation.';
    if (oldHeading !== heading || byId('stage-detail').textContent !== detail) scheduleFit();
    write(byId('stage-detail'), detail);
    byId('stage').dataset.dim = String(!ready || motion || paused);
    if (signal.calibration) calibrationWasActive = true;
    else if (calibrationWasActive) {
      write(byId('calibration-status'), signal.calibrationError || 'Calibrated. Breathe normally and compare the two modes.');
      calibrationWasActive = false;
    }
    write(byId('wave-value'), ready && !motion ? `${Math.round(signal.filtered * 100)}%` : '—');
    write(byId('radius-value'), `${Math.round(amount * 100)}%`);
    write(byId('packet-interval'), packetInterval ? `${packetInterval.toFixed(0)} ms` : '—');
    write(byId('packet-age'), Number.isFinite(lastReceived) ? `${Math.round(now - lastReceived)} ms` : '—');
    write(byId('frame-delay'), drawDelays.length ? `${median(drawDelays).toFixed(1)} ms` : '—');
    write(byId('processing'), Number.isFinite(lastReceived) ? `${processing.toFixed(2)} ms` : '—');
    calibrate.disabled = busy || !available || Boolean(signal.calibration);
    lastMetrics = now;
  }
  if (source) schedule();
}

function modelSample(time, isCalibration) {
  const phase = isCalibration ? time / (2 * GUIDE_MS) : time / 9100;
  const amount = 1 - Math.cos(2 * Math.PI * phase);
  return [Math.round(30 * amount), Math.round(-14 * amount + 0.6 * Math.sin(time / 31)), 997];
}

function startDemo() {
  resetSource('simulation');
  const initial = performance.now();
  signal.startCalibration(initial - 16005);
  for (let t = 0; t <= 16005; t += PERIOD) {
    signal.sample(...modelSample(t, true), initial - 16005 + t, initial);
  }
  let latest = initial;
  function tick() {
    const now = performance.now();
    if (document.hidden) { latest = now; return; }
    if (now - latest > 250) latest = now - 40;
    const values = [];
    while (latest + PERIOD <= now) {
      latest += PERIOD;
      const cal = signal.calibration;
      values.push(...modelSample(cal ? latest - cal.start : latest - initial, Boolean(cal)));
    }
    if (values.length) ingest({ samples: values, endMs: latest }, now);
  }
  write(byId('calibration-status'), 'Simulation is calibrated. Calibrate again to try the guided sequence.');
  status('Simulation active · no sensor connected.');
  demoTimer = setInterval(tick, 42);
  tick();
}

connect.addEventListener('click', async () => {
  if (busy) return;
  busy = true;
  controls();
  if (source === 'polar' && transport) {
    let message = 'Polar disconnected.';
    try { await transport.disconnect(); }
    catch { message = 'Polar disconnected after the stop command failed.'; }
    finally {
      busy = false;
      disconnect(message);
    }
    return;
  }
  resetSource('polar');
  status('Choose a Polar H10 in Chrome.');
  const session = new PolarAccelerometer({
    onPacket: (packet, arrived) => { if (transport === session) ingest(packet, arrived); },
    onDecodeError: (error) => {
      missed += 1;
      if (missed === 1) status(`ACC packet could not be decoded. ${error.message}`);
    },
    onDisconnect: () => {
      if (transport !== session) return;
      busy = false;
      disconnect('Polar connection lost. Reconnect to continue.');
    },
  });
  transport = session;
  try {
    const name = await session.connect();
    if (transport === session) status(`${name} connected · 200 Hz ACC requested. Keep this tab visible.`);
  } catch (error) {
    if (transport === session) disconnect(error.name === 'NotFoundError' ? 'No Polar H10 was selected.'
      : `${error.message} Check strap contact and close any other app streaming ACC.`);
  } finally {
    if (!transport || transport === session) busy = false;
    controls();
  }
});
demo.addEventListener('click', () => source === 'simulation' ? disconnect('Simulation stopped.') : startDemo());
calibrate.addEventListener('click', () => {
  const now = performance.now();
  signal.startCalibration(now);
  calibrationWasActive = true;
  driver.stop(now);
  trace.push({ at: now, wave: null, amount: null });
  write(byId('calibration-status'), 'Calibration in progress. Follow the prompts above the waveform.');
  controls();
  schedule();
});
pause.addEventListener('click', () => {
  paused = !paused;
  const now = performance.now();
  driver.stop(now);
  driver.value = amount;
  controls();
  lastMetrics = -Infinity;
  schedule();
});
byId('reset-radius').addEventListener('click', () => {
  amount = driver.value = 0.5;
  schedule();
});
for (const button of document.querySelectorAll('input[name="mode"]')) {
  button.addEventListener('change', () => {
    mode = button.value;
    driver.value = amount;
    driver.stop(performance.now());
    write(byId('mode-label'), mode === 'phase' ? 'Phase' : 'Waveform');
    write(byId('mode-help'), mode === 'phase'
      ? 'Inhale expands the circle at a fixed rate. Exhale contracts it at a fixed rate.'
      : 'Radius follows the calibrated acceleration waveform.');
    controls();
    schedule();
  });
}
for (const id of Object.keys(settings).filter((key) => key !== 'staleMs').concat('inverted')) {
  const input = byId(id);
  input.addEventListener('input', () => {
    const now = performance.now();
    driver.advance(now, settings);
    settings[id] = input.type === 'range' ? Number(input.value) : input.type === 'checkbox' ? input.checked : input.value;
    if (!['inhaleSeconds', 'exhaleSeconds'].includes(id)) {
      signal.clearHistory();
      driver.stop(now);
    }
    const label = byId(`${id}-out`);
    if (label) {
      const value = settings[id];
      write(label, id.endsWith('Seconds') ? `${value.toFixed(2)} s`
        : id === 'deadband' ? `${value.toFixed(3)} range/s`
          : id === 'quietMs' && !value ? 'Off' : `${value} ms`);
    }
    schedule();
  });
}
document.addEventListener('visibilitychange', () => {
  driver.stop(performance.now());
  signal.clearHistory();
  signal.cancelCalibration('Calibration paused when the tab was hidden. Restart it in the foreground.');
  schedule();
});
new ResizeObserver(([entry]) => {
  plotSize = entry.contentRect;
  lastPaint = -Infinity;
  schedule();
  scheduleFit();
}).observe(plot);
document.fonts.ready.then(scheduleFit);
if (!navigator.bluetooth || !isSecureContext) status('Bluetooth needs desktop Chrome over HTTPS or localhost. Simulation is available.');
controls();
schedule();
