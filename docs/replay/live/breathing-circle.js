export class BreathingCircle {
  reset({keepCalibration = false} = {}) {
    this.sample = this.exhale = undefined;
    if (!keepCalibration || !this.axis) this.center = undefined;
    if (!keepCalibration) this.axis = this.scale = undefined;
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
    this.sample = [x / magnitude, y / magnitude, z / magnitude];
    this.center ??= this.sample;
    return this.level();
  }

  get calibrating() { return this.exhale !== undefined; }
  get calibrated() { return this.axis !== undefined; }

  markExhale() {
    this.exhale = this.sample;
    return this.calibrating;
  }

  cancelCalibration() { this.exhale = undefined; }

  markInhale() {
    if (!this.exhale || !this.sample) return null;
    const change = this.sample.map((value, i) => value - this.exhale[i]);
    const span = Math.hypot(...change);
    if (span < 0.006) return null;
    this.axis = change.map(value => value / span);
    this.center = this.sample.map((value, i) => (value + this.exhale[i]) / 2);
    this.scale = 1.4 * span;
    this.cancelCalibration();
    return this.level();
  }

  level() {
    const projection = this.axis
      ? this.axis.reduce((sum, component, i) => sum + component * (this.sample[i] - this.center[i]), 0)
      : this.center[0] - this.sample[0];
    return Math.max(0, Math.min(1, 0.5 + projection / (this.scale ?? 0.08)));
  }
}
