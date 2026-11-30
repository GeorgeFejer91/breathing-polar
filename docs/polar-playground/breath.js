import { SAMPLE_RATE } from './polar.js';

export const PERIOD = 1000 / SAMPLE_RATE;
export const GUIDE_MS = 4000;
export const CALIBRATION_MS = 4 * GUIDE_MS;
export const DEFAULTS = Object.freeze({
  filter: 'fixed', classifier: 'slope', smoothingMs: 35, historyMs: 550,
  deadband: 0.045, quietMs: 800, inhaleSeconds: 4, exhaleSeconds: 4, staleMs: 650,
});
export const clamp01 = (value) => Math.max(0, Math.min(1, value));
const blend = (ms) => ms > 0 ? -Math.expm1(-PERIOD / ms) : 1;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const difference = (a, b) => a.map((value, i) => value - b[i]);

class VectorMean {
  constructor(seconds) {
    this.values = new Float64Array(seconds * SAMPLE_RATE * 3);
    this.sum = [0, 0, 0];
    this.cursor = 0;
    this.count = 0;
  }

  push(x, y, z) {
    const offset = this.cursor;
    this.sum[0] += x - this.values[offset];
    this.sum[1] += y - this.values[offset + 1];
    this.sum[2] += z - this.values[offset + 2];
    this.values[offset] = x;
    this.values[offset + 1] = y;
    this.values[offset + 2] = z;
    this.cursor = (offset + 3) % this.values.length;
    this.count = Math.min(this.count + 1, this.values.length / 3);
  }

  project(axis) {
    return dot(this.sum, axis) / this.count;
  }
}

function quantile(samples, fraction) {
  const sorted = samples.sort((a, b) => a - b);
  return sorted[Math.round((sorted.length - 1) * fraction)];
}

function endpoint(rows, phase) {
  const end = (phase + 1) * GUIDE_MS;
  const points = rows.filter((row) => row.time >= end - 900 && row.time < end - 150);
  if (points.length < 6) return null;
  return [0, 1, 2].map((axis) => quantile(points.map((p) => p.short[axis]), 0.5));
}

export class BreathSignal {
  settings = { ...DEFAULTS };
  constructor() {
    this.means = {
      short: new VectorMean(0.2),
      dt20: new VectorMean(20),
      dt200: new VectorMean(200),
    };
    this.history = new Float64Array(3 * SAMPLE_RATE);
    this.clearHistory();
  }

  get calibrated() { return Boolean(this.axis); }

  clearHistory() {
    this.head = this.count = 0;
    this.direction = 0;
    this.quietSince = null;
    this.filtered = this.slow = this.fast = null;
    this.score = 0;
  }

  startCalibration(now) {
    this.axis = null;
    this.calibration = { start: now, rows: [], last: -Infinity };
    this.calibrationError = '';
    this.clearHistory();
  }

  guide(now) {
    if (!this.calibration) return null;
    const elapsed = Math.max(0, now - this.calibration.start);
    const step = Math.floor(elapsed / GUIDE_MS);
    if (step > 3) return { text: 'Finishing calibration', remaining: 0, step };
    return { text: step % 2 ? 'Breathe out' : 'Breathe in',
      remaining: Math.ceil((GUIDE_MS - elapsed % GUIDE_MS) / 1000), step };
  }

  cancelCalibration(message) {
    if (!this.calibration) return;
    this.calibration = null;
    this.calibrationError = message;
  }

  finishCalibration() {
    const { rows } = this.calibration;
    this.calibration = null;
    const endpoints = [0, 1, 2, 3].map((i) => endpoint(rows, i));
    if (rows.length < 120 || endpoints.some((point) => !point)) {
      this.calibrationError = 'Not enough steady data. Keep the strap still and retry.';
      return;
    }
    const a = difference(endpoints[0], endpoints[1]);
    const b = difference(endpoints[2], endpoints[3]);
    const vector = a.map((value, i) => (value + b[i]) / 2);
    const magnitude = Math.hypot(...vector);
    const firstTravel = Math.hypot(...a);
    const secondTravel = Math.hypot(...b);
    if (Math.min(magnitude, firstTravel, secondTravel) < 3 || dot(a, b) < 0.25 * firstTravel * secondTravel) {
      this.calibrationError = 'Chest movement was too small or inconsistent. Check strap fit and retry.';
      return;
    }
    this.axis = vector.map((value) => value / magnitude);
    this.ranges = {};
    for (const id of ['fixed', 'dt20', 'dt200']) {
      const values = rows.map((row) => dot(row[id], this.axis));
      const low = quantile(values, 0.05);
      const high = quantile(values, 0.95);
      this.ranges[id] = { low, span: Math.max(3, high - low) };
    }
    this.clearHistory();
  }

  sample(x, y, z, sampleAt, receivedAt) {
    const prior = this.lastVector;
    if (prior && (x - prior[0]) ** 2 + (y - prior[1]) ** 2 + (z - prior[2]) ** 2 > 120 ** 2) {
      this.movingUntil = receivedAt + 350;
      this.clearHistory();
    }
    this.lastVector = [x, y, z];
    const moving = receivedAt < (this.movingUntil ?? 0);
    for (const mean of Object.values(this.means)) mean.push(x, y, z);

    const cal = this.calibration;
    if (cal) {
      const time = sampleAt - cal.start;
      if (time >= CALIBRATION_MS) this.finishCalibration();
      else if (time >= 0 && time - cal.last >= 40 && !moving) {
        cal.last = time;
        const { short, dt20, dt200 } = this.means;
        const avg = short.sum.map((value) => value / short.count);
        cal.rows.push({ time, short: avg, fixed: [x, y, z],
          dt20: difference(avg, dt20.sum.map((value) => value / dt20.count)),
          dt200: difference(avg, dt200.sum.map((value) => value / dt200.count)) });
      }
    }
    if (!this.axis || moving) return;
    const { filter, classifier, smoothingMs, historyMs, deadband, quietMs, inverted } = this.settings;
    const { low, span } = this.ranges[filter];
    const projection = filter === 'fixed' ? dot(this.lastVector, this.axis)
      : this.means.short.project(this.axis) - this.means[filter].project(this.axis);
    const normalized = (projection - low) / span;
    const value = inverted ? 1 - normalized : normalized;
    this.filtered = this.filtered === null ? value : this.filtered + blend(smoothingMs) * (value - this.filtered);
    this.progress = clamp01(this.filtered);
    this.fast ??= this.filtered;
    this.slow ??= this.filtered;
    this.fast += blend(100) * (this.filtered - this.fast);
    this.slow += blend(historyMs / 2) * (this.filtered - this.slow);
    const lag = Math.max(1, Math.round(historyMs / PERIOD));
    const past = this.history[(this.head - lag + this.history.length) % this.history.length];
    this.history[this.head] = this.filtered;
    this.head = (this.head + 1) % this.history.length;
    this.count = Math.min(this.count + 1, this.history.length);
    if (this.count <= lag) return;
    this.score = classifier === 'means'
      ? (this.fast - this.slow) * 1000 / Math.max(30, historyMs / 2 - 100)
      : (this.filtered - past) * 1000 / (lag * PERIOD);
    if (Math.abs(this.score) > deadband) {
      this.direction = Math.sign(this.score);
      this.quietSince = null;
    } else {
      this.quietSince ??= sampleAt;
      if (quietMs && sampleAt - this.quietSince >= quietMs) this.direction = 0;
    }
  }
}

export class RadiusDriver {
  constructor(value = 0.5) {
    this.value = clamp01(value);
    this.direction = 0;
    this.last = null;
    this.observed = -Infinity;
  }

  advance(now, { inhaleSeconds, exhaleSeconds, staleMs }) {
    const end = Math.min(now, this.observed + staleMs);
    const elapsed = this.last === null ? 0 : Math.max(0, end - this.last);
    this.last = now;
    const seconds = this.direction > 0 ? inhaleSeconds : exhaleSeconds;
    this.value = clamp01(this.value + this.direction * elapsed / (seconds * 1000));
    return this.value;
  }

  observe(now, direction, speeds) {
    this.advance(now, speeds);
    this.observed = now;
    this.direction = direction;
  }

  stop(now) {
    this.direction = 0;
    this.last = now;
  }
}
