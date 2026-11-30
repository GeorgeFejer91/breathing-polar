import assert from 'node:assert/strict';
import test from 'node:test';
import { decodeAccelerometer, SAMPLE_RATE } from '../docs/polar-playground/polar.js';
import { BreathSignal, RadiusDriver } from '../docs/polar-playground/breath.js';

test('decodes a signed, timestamped PMD packet within its DataView', () => {
  const frame = new DataView(new ArrayBuffer(25), 3, 16);
  frame.setUint8(0, 2);
  frame.setBigUint64(1, 123456789000n, true);
  frame.setUint8(9, 1);
  frame.setInt16(10, -24, true);
  frame.setInt16(12, 51, true);
  frame.setInt16(14, 1007, true);
  assert.deepEqual(decodeAccelerometer(frame), {
    endMs: 123456.789, samples: new Int16Array([-24, 51, 1007]),
  });
  assert.throws(() => decodeAccelerometer(new DataView(frame.buffer, 3, 15)), /incomplete/i);
});

test('delta groups accumulate positive and negative XYZ samples', () => {
  const bytes = Uint8Array.from([2, 0, 0, 0, 0, 0, 0, 0, 0, 0x80,
    100, 0, 156, 255, 0, 0, 3, 2, 0x39, 0x04, 0x00]);
  assert.deepEqual([...decodeAccelerometer(new DataView(bytes.buffer)).samples], [100, -100, 0, 101, -101, 0, 103, -101, 0]);
  assert.throws(() => decodeAccelerometer(new DataView(bytes.buffer, 0, 20)), /truncated/i);
});

test('phase radius advances linearly, clamps, reverses and stops at packet expiry', () => {
  const driver = new RadiusDriver(0);
  const speeds = { inhaleSeconds: 2, exhaleSeconds: 4, staleMs: 500 };
  for (let now = 0; now <= 2400; now += 200) {
    driver.observe(now, 1, speeds);
    assert.ok(Math.abs(driver.advance(now, speeds) - Math.min(1, now / 2000)) < 1e-12);
  }
  driver.observe(2400, -1, speeds);
  assert.equal(driver.advance(2800, speeds), 0.9);
  assert.equal(driver.advance(3200, speeds), 0.875);
  driver.observe(3200, 0, speeds);
  assert.equal(driver.advance(3500, speeds), 0.875);
});

test('guided calibration learns inhale polarity without the live cue', () => {
  const signal = new BreathSignal();
  signal.startCalibration(0);
  const step = 1000 / SAMPLE_RATE;
  for (let now = 0; now <= 16000; now += step) {
    signal.sample(-40 * Math.cos(2 * Math.PI * now / 8000), 0, 1000, now, now);
  }
  assert.ok(signal.calibrated);
  assert.equal(signal.guide(17000), null);
  signal.settings.smoothingMs = 0;
  signal.settings.quietMs = 0;
  for (let now = 16005; now <= 18500; now += step) {
    signal.sample(-40 * Math.cos(2 * Math.PI * now / 8000), 0, 1000, now, now);
  }
  assert.ok(signal.progress > 0.45);
  assert.equal(signal.direction, 1);
  for (let now = 18505; now <= 23000; now += step) {
    signal.sample(-40 * Math.cos(2 * Math.PI * now / 8000), 0, 1000, now, now);
  }
  assert.equal(signal.direction, -1);
  assert.ok(signal.progress < 0.35);
});

test('flat acceleration fails calibration and stale history cannot supply direction', () => {
  const signal = new BreathSignal();
  signal.startCalibration(0);
  for (let now = 0; now <= 16000; now += 5) signal.sample(0, 0, 1000, now, now);
  assert.equal(signal.calibrated, false);
  assert.match(signal.calibrationError, /small|consistent/i);
  signal.clearHistory();
  assert.equal(signal.direction, 0);
});
