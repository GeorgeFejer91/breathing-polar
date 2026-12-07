export class BreathingCircle {
  reset() {
    this.center = undefined;
  }

  update(samples) {
    // At 100 Hz, 12 XYZ samples cover the latest 120 ms of the packet.
    let x = 0, y = 0, z = 0;
    for (let i = Math.max(0, samples.length - 36); i < samples.length; i += 3) {
      x += samples[i];
      y += samples[i + 1];
      z += samples[i + 2];
    }
    const magnitude = Math.hypot(x, y, z);
    if (!magnitude) return null;
    const tilt = -x / magnitude;
    this.center ??= tilt;
    return Math.max(0, Math.min(1, 0.5 + (tilt - this.center) / 0.08));
  }
}
