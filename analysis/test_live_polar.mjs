import assert from 'node:assert/strict';
import test from 'node:test';
import {PolarAccelerometer} from '../docs/replay/live/polar.js';

const CONTROL = 'fb005c81-02e7-f387-1cad-8acd2d8df0c8';
const DATA = 'fb005c82-02e7-f387-1cad-8acd2d8df0c8';

test('the circle starts centred, follows tilt in both directions and keeps a held level', async () => {
  const {BreathingCircle} = await import('../docs/replay/live/breathing-circle.js');
  const circle = new BreathingCircle();
  const frame = x => Int16Array.of(x, 0, 1000, x, 0, 1000);
  assert.equal(circle.update(frame(0)), 0.5);
  const expanding = circle.update(frame(-24));
  assert.ok(expanding > 0.5 && expanding < 1);
  for (let count = 0; count < 10; count++) assert.equal(circle.update(frame(-24)), expanding);
  assert.ok(circle.update(frame(24)) < 0.5);
  assert.equal(circle.update(frame(-500)), 1);
  circle.reset();
  assert.equal(circle.update(frame(-500)), 0.5);
});

test('a marked inhale expands the circle even when the strap moves on a different axis', async () => {
  const {BreathingCircle} = await import('../docs/replay/live/breathing-circle.js');
  const circle = new BreathingCircle();
  const exhale = Int16Array.of(0, -30, 1000);
  const inhale = Int16Array.of(16, 20, 1000);
  circle.update(exhale);
  assert.equal(circle.markExhale(), true);
  assert.equal(circle.markInhale(), null);
  circle.update(inhale);
  assert.ok(circle.markInhale() > 0.8);
  assert.ok(circle.update(exhale) < 0.2);
  assert.ok(circle.update(inhale) > 0.8);
  circle.reset({keepCalibration: true});
  assert.ok(circle.update(inhale) > 0.8);
  circle.reset();
  assert.equal(circle.update(inhale), 0.5);
});

class Characteristic extends EventTarget {
  async startNotifications() {}

  notify(bytes) {
    this.value = new DataView(Uint8Array.from(bytes).buffer);
    this.dispatchEvent(new Event('characteristicvaluechanged'));
  }
}

function fixture(t, options = {}) {
  const control = new Characteristic();
  const data = new Characteristic();
  const device = new EventTarget();
  device.name = 'Polar H10 fixture';
  device.gatt = {
    connected: false,
    async connect() {
      this.connected = true;
      return this;
    },
    disconnect() { this.connected = false; },
    async getPrimaryService() {
      return {async getCharacteristic(uuid) { return {[CONTROL]: control, [DATA]: data}[uuid]; }};
    },
  };
  const request = t.mock.fn(async () => device);
  Object.defineProperty(navigator, 'bluetooth', {configurable: true, value: {requestDevice: request}});
  t.after(() => delete navigator.bluetooth);
  const statuses = [];
  const onDisconnect = t.mock.fn();
  const onPacket = t.mock.fn();
  const onRecovery = t.mock.fn();
  const polar = new PolarAccelerometer({onStatus: status => statuses.push(status), onPacket, onDisconnect, onRecovery}, options);
  t.after(() => polar.cleanup());
  return {polar, device, control, data, request, statuses, onPacket, onDisconnect, onRecovery};
}

const packet = [2, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];

function sendStartup(control, data) {
  control.writeValueWithResponse = async bytes => {
    if (bytes[0] !== 2) return;
    control.notify([0xf0, 2, 2, 0]);
    data.notify(packet);
  };
}

test('a live link drop reconnects the selected H10 and delivers a fresh packet', async t => {
  const {polar, device, control, data, request, onPacket, onRecovery, onDisconnect} = fixture(t, {retryDelays: [0]});
  sendStartup(control, data);
  await polar.connect();
  device.gatt.connected = false;
  device.dispatchEvent(new Event('gattserverdisconnected'));
  await polar.recovery;
  assert.equal(device.gatt.connected, true);
  assert.equal(request.mock.callCount(), 1);
  assert.equal(onPacket.mock.callCount(), 2);
  assert.deepEqual(onRecovery.mock.calls.map(call => call.arguments[0]), [true, false]);
  assert.equal(onDisconnect.mock.callCount(), 0);
  await polar.disconnect();
});

test('a connected but silent strap is reopened once and stops retrying after manual disconnect', async t => {
  const {polar, device, control, data, request, onRecovery} = fixture(t, {retryDelays: [0], silenceTimeout: 20});
  const connect = t.mock.method(device.gatt, 'connect');
  sendStartup(control, data);
  await polar.connect();
  for (let attempt = 0; attempt < 20 && connect.mock.callCount() < 2; attempt++) {
    await new Promise(resolve => setTimeout(resolve, 5));
  }
  assert.equal(connect.mock.callCount(), 2);
  assert.equal(onRecovery.mock.calls[0].arguments[0], true);
  await polar.disconnect();
  await new Promise(resolve => setTimeout(resolve, 40));
  assert.equal(connect.mock.callCount(), 2);
  assert.equal(request.mock.callCount(), 1);
  assert.equal(device.gatt.connected, false);
});

test('exhausted recovery reports the last Bluetooth failure and leaves the device closed', async t => {
  const {polar, device, control, data, request, onDisconnect} = fixture(t, {retryDelays: [0, 0]});
  const connect = t.mock.method(device.gatt, 'connect');
  sendStartup(control, data);
  await polar.connect();
  connect.mock.mockImplementation(async () => { throw new DOMException('Strap out of range.', 'NetworkError'); });
  device.gatt.connected = false;
  device.dispatchEvent(new Event('gattserverdisconnected'));
  await polar.recovery;
  assert.equal(connect.mock.callCount(), 3);
  assert.equal(request.mock.callCount(), 1);
  assert.equal(onDisconnect.mock.callCount(), 1);
  assert.match(onDisconnect.mock.calls[0].arguments[0], /Strap out of range/);
  assert.equal(device.gatt.connected, false);
});

test('a missing ACC characteristic reports the discovery step rather than the chooser', async t => {
  const {polar, device, statuses} = fixture(t);
  device.gatt.getPrimaryService = async () => ({async getCharacteristic() {
    throw new DOMException('Characteristic inaccessible.', 'NotFoundError');
  }});
  await assert.rejects(polar.connect(), /accelerometer control.*Characteristic inaccessible/i);
  assert.match(statuses[0], /choose.*Polar H10/i);
  assert.equal(device.gatt.connected, false);
});

test('a transient Bluetooth link failure retries the selected sensor without reopening the chooser', async t => {
  const {polar, device, control, data, request, statuses} = fixture(t);
  const connect = device.gatt.connect;
  let attempts = 0;
  device.gatt.connect = async function () {
    if (++attempts === 1) throw new DOMException('Link dropped.', 'NetworkError');
    return connect.call(this);
  };
  control.writeValueWithResponse = async bytes => {
    if (bytes[0] !== 2) return;
    control.notify([0xf0, 2, 2, 0]);
    data.notify([2, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
  };
  assert.equal(await polar.connect(), device.name);
  assert.equal(request.mock.callCount(), 1);
  assert.equal(attempts, 2);
  assert.ok(statuses.some(status => /retry/i.test(status)));
  await polar.disconnect();
});

test('an acknowledged ACC stream is ready only when a live packet arrives', async t => {
  const {polar, device, control, data, statuses, onPacket} = fixture(t);
  control.writeValueWithResponse = async bytes => {
    if (bytes[0] === 2) control.notify([0xf0, 2, 2, 0]);
  };
  let ready = false;
  const connected = polar.connect().then(() => { ready = true; });
  void connected.catch(() => {});
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(ready, false);
  assert.match(statuses.at(-1), /waiting.*first.*packet/i);
  data.notify([2, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
  await connected;
  assert.equal(onPacket.mock.callCount(), 1);
  assert.equal(ready, true);
  await polar.disconnect();
  assert.equal(device.gatt.connected, false);
});

test('an existing stream cannot confirm the requested 100 Hz setup', async t => {
  const {polar, control, data} = fixture(t);
  control.writeValueWithResponse = async () => {
    data.notify([2, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
    control.notify([0xf0, 2, 2, 6]);
  };
  await assert.rejects(polar.connect(), /already streaming.*close other apps/i);
});
