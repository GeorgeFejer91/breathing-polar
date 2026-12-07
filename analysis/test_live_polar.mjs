import assert from 'node:assert/strict';
import test from 'node:test';
import {PolarAccelerometer} from '../docs/replay/live/polar.js';

const CONTROL = 'fb005c81-02e7-f387-1cad-8acd2d8df0c8';
const DATA = 'fb005c82-02e7-f387-1cad-8acd2d8df0c8';

class Characteristic extends EventTarget {
  async startNotifications() {}

  notify(bytes) {
    this.value = new DataView(Uint8Array.from(bytes).buffer);
    this.dispatchEvent(new Event('characteristicvaluechanged'));
  }
}

function fixture(t) {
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
  const polar = new PolarAccelerometer({onStatus: status => statuses.push(status), onPacket, onDisconnect});
  return {polar, device, control, data, request, statuses, onPacket, onDisconnect};
}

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
