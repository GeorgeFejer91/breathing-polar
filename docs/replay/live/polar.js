// PMD ACC framing and stream settings adapted from Polar-Stream (MIT).
// Ported from Polar Stream Mini at b2adb5203c87a8221afe8fa954a14a19f09597c0.
// The pilot estimators use 100 Hz ACC. See POLAR-STREAM-LICENSE.txt.
export const SAMPLE_RATE = 100;
const SERVICE = 'fb005c80-02e7-f387-1cad-8acd2d8df0c8';
const CONTROL = 'fb005c81-02e7-f387-1cad-8acd2d8df0c8';
const DATA = 'fb005c82-02e7-f387-1cad-8acd2d8df0c8';
const START = Uint8Array.of(2, 2, 2, 1, 8, 0, 0, 1, SAMPLE_RATE, 0, 1, 1, 16, 0);
const STOP = Uint8Array.of(3, 2);
const LINK_TIMEOUT_MS = 8000;
const FIRST_PACKET_TIMEOUT_MS = 5000;
const RETRY_DELAY_MS = 750;
const transientLinkErrors = new Set(['AbortError', 'NetworkError', 'TimeoutError']);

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
  constructor({ onPacket, onDisconnect, onDecodeError, onStatus, onRecovery },
    { retryDelays = [750, 1500, 3000], silenceTimeout = 2500 } = {}) {
    this.onPacket = onPacket;
    this.onDisconnect = onDisconnect;
    this.onDecodeError = onDecodeError;
    this.onStatus = onStatus;
    this.onRecovery = onRecovery;
    this.retryDelays = retryDelays;
    this.silenceTimeout = silenceTimeout;
    this.disconnected = () => {
      if (this.streaming && !this.closed) this.recover();
      else this.cancelStage?.();
    };
    this.notification = (event) => {
      if (this.closed || event.target !== this.data || (!this.streaming && !this.firstPacket)) return;
      let packet;
      try {
        packet = decodeAccelerometer(event.target.value);
      } catch (error) {
        this.onDecodeError?.(error);
        return;
      }
      if (!packet || packet.endMs <= this.lastEndMs) return;
      this.lastEndMs = packet.endMs;
      if (this.streaming) this.armWatchdog();
      this.onPacket(packet, performance.now());
      this.firstPacket?.();
    };
  }

  async connect() {
    this.closed = false;
    // Keep the chooser on the click's transient activation.
    this.onStatus?.('Choose your Polar H10 in the browser Bluetooth picker.');
    const device = await navigator.bluetooth.requestDevice({
      filters: [{ namePrefix: 'Polar H10' }], optionalServices: [SERVICE],
    }).catch(error => {
      const message = error.name === 'NotFoundError'
        ? 'No Polar H10 was selected. If the picker did not appear, open this page in desktop Chrome and retry.'
        : `Bluetooth picker failed. ${error.message}`;
      throw new Error(message, {cause: error});
    });

    // As in ECGaming, retry a dropped GATT setup with the already selected device.
    for (let attempt = 0; ; attempt += 1) {
      if (this.closed) throw new Error('The Polar connection was cancelled.');
      try {
        await this.openDevice(device);
        return device.name || 'Polar H10';
      } catch (error) {
        this.releaseDevice();
        if (this.closed || attempt || !transientLinkErrors.has(error.cause?.name)) throw error;
        this.onStatus?.('The Bluetooth link dropped during setup. Retrying the selected Polar H10…');
        await this.wait(RETRY_DELAY_MS);
      }
    }
  }

  armWatchdog() {
    clearTimeout(this.watchdog);
    this.watchdog = setTimeout(() => this.recover(), this.silenceTimeout);
  }

  recover() {
    if (this.closed || !this.streaming || this.recovery) return;
    clearTimeout(this.watchdog);
    this.streaming = false;
    this.onRecovery?.(true);
    this.recovery = this.reopen(this.device).finally(() => { this.recovery = null; });
  }

  async reopen(device) {
    // On a silent but connected link, stop our own stream before reopening it.
    await this.stopStream();
    this.releaseDevice();
    let message = 'The Polar Bluetooth link disconnected.';
    for (const [index, delay] of this.retryDelays.entries()) {
      if (this.closed) return;
      this.onStatus?.(`Reconnecting to the Polar H10 (${index + 1}/${this.retryDelays.length})…`);
      await this.wait(delay);
      if (this.closed) return;
      try {
        await this.openDevice(device);
        this.onRecovery?.(false);
        return;
      } catch (error) {
        this.releaseDevice();
        message = error.message;
        if (!transientLinkErrors.has(error.cause?.name)) break;
      }
    }
    if (!this.closed) this.onDisconnect(`${message} Keep the strap on and reconnect.`);
  }

  wait(delay) {
    return new Promise(resolve => {
      const finish = () => {
        clearTimeout(timer);
        this.cancelDelay = null;
        resolve();
      };
      const timer = setTimeout(finish, delay);
      this.cancelDelay = finish;
    });
  }

  async openDevice(device) {
    this.device = device;
    this.lastEndMs = -Infinity;
    device.addEventListener('gattserverdisconnected', this.disconnected);
    this.onStatus?.('Connecting to the Polar H10…');
    const server = await this.step('Bluetooth link', async () => {
      const connectedServer = await device.gatt.connect();
      if (this.device !== device) connectedServer.disconnect();
      return connectedServer;
    });
    this.onStatus?.('Finding the Polar accelerometer service and channels…');
    const service = await this.step('Polar accelerometer service discovery', () => server.getPrimaryService(SERVICE));
    this.control = await this.step('Polar accelerometer control discovery', () => service.getCharacteristic(CONTROL));
    this.data = await this.step('Polar accelerometer data discovery', () => service.getCharacteristic(DATA));
    this.data.addEventListener('characteristicvaluechanged', this.notification);
    this.onStatus?.('Opening the Polar accelerometer channels…');
    await this.step('Polar control indications', () => this.control.startNotifications());
    await this.step('Polar accelerometer notifications', () => this.data.startNotifications());
    this.onStatus?.('Starting the Polar accelerometer…');
    await this.step('Polar accelerometer startup', () => this.startStream());
    if (!device.gatt.connected) {
      throw new Error('The Bluetooth link dropped before acceleration was ready.', {
        cause: new DOMException('Polar H10 disconnected.', 'NetworkError'),
      });
    }
    this.streaming = true;
    this.armWatchdog();
  }

  async step(label, operation, limit = LINK_TIMEOUT_MS) {
    let timer;
    try {
      const interruption = new Promise((_, reject) => {
        this.cancelStage = () => reject(new DOMException('The strap disconnected.', 'NetworkError'));
        timer = setTimeout(() => reject(new DOMException('The browser response timed out.', 'TimeoutError')), limit);
      });
      return await Promise.race([interruption, Promise.resolve().then(operation)]);
    } catch (error) {
      throw new Error(`${label} failed. ${error.message}`, {cause: error});
    } finally {
      clearTimeout(timer);
      this.cancelStage = null;
    }
  }

  startStream() {
    const control = this.control;
    return new Promise((resolve, reject) => {
      let accepted = false;
      let received = false;
      let finished = false;
      const finish = (error) => {
        if (finished) return;
        finished = true;
        clearTimeout(timer);
        control.removeEventListener('characteristicvaluechanged', reply);
        this.cancelStart = null;
        this.firstPacket = null;
        if (error) reject(error);
        else resolve();
      };
      const reply = (event) => {
        const value = event.target.value;
        if (value.byteLength < 4 || value.getUint8(0) !== 0xf0
            || value.getUint8(1) !== 2 || (value.getUint8(2) & 0x3f) !== 2) return;
        const status = value.getUint8(3);
        if (status === 6) {
          finish(new Error('The strap is already streaming. Close other apps using it and retry.'));
          return;
        }
        if (status !== 0) {
          finish(new Error(`The strap rejected the accelerometer command (PMD status ${status}).`));
          return;
        }
        accepted = true;
        if (received) finish();
        else this.onStatus?.('Waiting for the first live accelerometer packet…');
      };
      const timer = setTimeout(() => finish(new DOMException(accepted
        ? 'The strap sent no live accelerometer packets. Close other apps using it and retry.'
        : 'The strap did not confirm accelerometer startup. Close other apps using it and retry.', 'TimeoutError')), FIRST_PACKET_TIMEOUT_MS);
      this.cancelStart = () => finish(new Error('Polar disconnected during setup.'));
      this.firstPacket = () => {
        received = true;
        if (accepted) finish();
      };
      control.addEventListener('characteristicvaluechanged', reply);
      this.write(START).catch(finish);
    });
  }

  write(bytes) {
    return this.control.writeValueWithResponse
      ? this.control.writeValueWithResponse(bytes) : this.control.writeValue(bytes);
  }

  cleanup() {
    this.closed = true;
    this.cancelDelay?.();
    this.cancelStage?.();
    this.releaseDevice();
  }

  releaseDevice() {
    clearTimeout(this.watchdog);
    this.cancelStart?.();
    this.data?.removeEventListener('characteristicvaluechanged', this.notification);
    this.device?.removeEventListener('gattserverdisconnected', this.disconnected);
    this.device?.gatt.disconnect();
    this.streaming = false;
    this.device = this.control = this.data = null;
  }

  async disconnect() {
    this.closed = true;
    clearTimeout(this.watchdog);
    if (this.streaming) await this.stopStream();
    this.cleanup();
    await this.recovery;
  }

  async stopStream() {
    if (this.control && this.device?.gatt.connected) {
      // Some browser/driver combinations never resolve a write on a lost link.
      await this.step('Polar accelerometer stop', () => this.write(STOP), 1000).catch(() => {});
    }
  }
}
