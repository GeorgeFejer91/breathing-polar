// PMD ACC framing and stream settings adapted from Polar-Stream (MIT).
// Ported from Polar Stream Mini at b2adb5203c87a8221afe8fa954a14a19f09597c0.
// The pilot estimators use 100 Hz ACC. See POLAR-STREAM-LICENSE.txt.
export const SAMPLE_RATE = 100;
const SERVICE = 'fb005c80-02e7-f387-1cad-8acd2d8df0c8';
const CONTROL = 'fb005c81-02e7-f387-1cad-8acd2d8df0c8';
const DATA = 'fb005c82-02e7-f387-1cad-8acd2d8df0c8';
const START = Uint8Array.of(2, 2, 2, 1, 8, 0, 0, 1, SAMPLE_RATE, 0, 1, 1, 16, 0);
const STOP = Uint8Array.of(3, 2);

export function decodeAccelerometer(view) {
  if (view.byteLength < 10) throw new Error('Incomplete PMD header.');
  if ((view.getUint8(0) & 0x3f) !== 2) return null;
  const endMs = Number(view.getBigUint64(1, true)) / 1e6;
  const type = view.getUint8(9);
  const compressed = (type & 0x80) !== 0;
  const format = type & 0x7f;
  const length = view.byteLength;
  if (!compressed) {
    const width = format + 1;
    if (width !== 1 && width !== 2) throw new Error('Unsupported ACC sample format.');
    if (length === 10 || (length - 10) % (3 * width)) throw new Error('Incomplete ACC sample.');
    const samples = new Int16Array((length - 10) / width);
    for (let i = 0; i < samples.length; i += 1) {
      samples[i] = width === 2 ? view.getInt16(10 + i * width, true) : view.getInt8(10 + i);
    }
    return { endMs, samples };
  }
  if (format > 1 || length < 16) throw new Error('Unsupported compressed ACC frame.');
  const xyz = [view.getInt16(10, true), view.getInt16(12, true), view.getInt16(14, true)];
  const samples = [...xyz];
  let offset = 16;
  while (offset < length) {
    if (offset + 2 > length) throw new Error('Truncated ACC delta header.');
    const bits = view.getUint8(offset++);
    const count = view.getUint8(offset++);
    if (bits > 16 || !count) throw new Error('Invalid ACC delta group.');
    const bytes = Math.ceil(bits * count * 3 / 8);
    if (offset + bytes > length) throw new Error('Truncated ACC deltas.');
    let bit = 0;
    for (let i = 0; i < count * 3; i += 1) {
      let value = 0;
      for (let k = 0; k < bits; k += 1, bit += 1) {
        value |= ((view.getUint8(offset + (bit >> 3)) >> (bit & 7)) & 1) << k;
      }
      const delta = bits && value >= 2 ** (bits - 1) ? value - 2 ** bits : value;
      const axis = i % 3;
      xyz[axis] = Math.max(-32768, Math.min(32767, xyz[axis] + delta));
      samples.push(xyz[axis]);
    }
    offset += bytes;
  }
  return { endMs, samples: Int16Array.from(samples) };
}

export class PolarAccelerometer {
  constructor({ onPacket, onDisconnect, onDecodeError }) {
    this.onPacket = onPacket;
    this.onDisconnect = onDisconnect;
    this.onDecodeError = onDecodeError;
    this.disconnected = () => {
      this.cleanup();
      this.onDisconnect();
    };
    this.notification = (event) => {
      const receivedAt = performance.now();
      try {
        const packet = decodeAccelerometer(event.target.value);
        if (packet) this.onPacket(packet, receivedAt);
      } catch (error) {
        this.onDecodeError(error);
      }
    };
  }

  async connect() {
    // Keep the chooser on the click's transient activation.
    this.device = await navigator.bluetooth.requestDevice({
      filters: [{ namePrefix: 'Polar H10' }],
      optionalServices: [SERVICE],
    });
    try {
      this.device.addEventListener('gattserverdisconnected', this.disconnected);
      const server = await this.device.gatt.connect();
      const service = await server.getPrimaryService(SERVICE);
      this.control = await service.getCharacteristic(CONTROL);
      this.data = await service.getCharacteristic(DATA);
      this.data.addEventListener('characteristicvaluechanged', this.notification);
      await this.control.startNotifications();
      await this.data.startNotifications();
      await this.startStream();
      this.streaming = true;
      return this.device.name || 'Polar H10';
    } catch (error) {
      this.cleanup();
      throw error;
    }
  }

  startStream() {
    const control = this.control;
    return new Promise((resolve, reject) => {
      const finish = (error) => {
        clearTimeout(timer);
        control.removeEventListener('characteristicvaluechanged', reply);
        this.cancelStart = null;
        if (error) reject(error);
        else resolve();
      };
      const reply = (event) => {
        const value = event.target.value;
        if (value.byteLength < 4 || value.getUint8(0) !== 0xf0
            || value.getUint8(1) !== 2 || (value.getUint8(2) & 0x3f) !== 2) return;
        const status = value.getUint8(3);
        finish(status === 0 ? null : new Error(`Polar rejected ACC start (PMD status ${status}).`));
      };
      const timer = setTimeout(() => finish(new Error('Polar did not confirm the ACC start command.')), 5000);
      this.cancelStart = () => finish(new Error('Polar disconnected during setup.'));
      control.addEventListener('characteristicvaluechanged', reply);
      this.write(START).catch(finish);
    });
  }

  write(bytes) {
    return this.control.writeValueWithResponse
      ? this.control.writeValueWithResponse(bytes) : this.control.writeValue(bytes);
  }

  cleanup() {
    this.cancelStart?.();
    this.data?.removeEventListener('characteristicvaluechanged', this.notification);
    this.device?.removeEventListener('gattserverdisconnected', this.disconnected);
    if (this.device?.gatt.connected) this.device.gatt.disconnect();
    this.streaming = false;
    this.device = this.control = this.data = null;
  }

  async disconnect() {
    try {
      if (this.streaming && this.device?.gatt.connected) await this.write(STOP);
    } finally {
      this.cleanup();
    }
  }
}
