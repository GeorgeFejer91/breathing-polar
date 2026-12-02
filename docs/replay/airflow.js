// Interpolate two overlapping 400 ms means on the trial clock. Their difference
// gives the direction of travel, including on the first frame after a seek.
const STEP_MS = 50;
const WINDOW_MS = 400;
const QUIET_RATE = 0.015; // Fraction of the avatar's full excursion per second.

export function sampleAirflow(levelAt, time, duration) {
  const center = Math.round(time / STEP_MS) * STEP_MS;
  const start = center - WINDOW_MS / 2;
  if (start < 0 || start + WINDOW_MS > duration) return null;
  let sum = 0, first, last;
  for (let t = start; t <= start + WINDOW_MS; t += STEP_MS) {
    const value = levelAt(t);
    if (!Number.isFinite(value)) return null;
    if (t === start) first = value;
    sum += value;
    last = value;
  }
  const fraction = (time - center) / STEP_MS + 0.5;
  const level = (sum - last + fraction * (last - first)) / (WINDOW_MS / STEP_MS);
  return {level, rate: (last - first) * 1000 / WINDOW_MS};
}

const landmarks = ['air', 'mouth', 'throat', 'left-lung', 'right-lung'];
const particles = Array.from({length: 18}, (_, i) => ({
  offset: i / 18,
  lane: i % 2,
  radius: 0.8 + 0.35 * ((i * 0.732051) % 1),
}));

function particleAt(t, lane, [air, mouth, throat, left, right], scale) {
  if (t < 0.46) {
    const u = t / 0.46;
    const spread = (lane - 0.5) * (1 - u) * scale * 0.14;
    return {
      x: air.x + (mouth.x - air.x) * u,
      y: air.y + (mouth.y - air.y) * u + spread * (1 + 0.25 * Math.sin(Math.PI * u)),
    };
  }
  const u = (t - 0.46) / 0.54;
  const v = 1 - u;
  const x = left.x + (right.x - left.x) * lane;
  const y = left.y + (right.y - left.y) * lane;
  return {
    x: v * v * mouth.x + 2 * v * u * throat.x + u * u * x,
    y: v * v * mouth.y + 2 * v * u * throat.y + u * u * y,
  };
}

export function createAirflow(avatar, canvas, label) {
  const ctx = canvas.getContext('2d');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  let sample = null;
  let width = 0, height = 0;

  function paint() {
    ctx.clearRect(0, 0, width, height);
    if (!sample || Math.abs(sample.rate) <= QUIET_RATE || reducedMotion.matches || !avatar.loaded) return;
    const points = landmarks.map(name => avatar.queryHotspot('hotspot-' + name)?.canvasPosition);
    if (points.some(p => !p || !Number.isFinite(p.x) || !Number.isFinite(p.y))) return;
    const [, mouth, , left, right] = points;
    const scale = Math.hypot(mouth.x - (left.x + right.x) / 2, mouth.y - (left.y + right.y) / 2);
    const radius = Math.max(1.3, Math.min(3.5, scale * 0.032));
    const intensity = Math.min(1, (Math.abs(sample.rate) - QUIET_RATE) / 0.075);
    ctx.fillStyle = sample.rate > 0 ? '#88c9f7' : '#f0b768';
    for (const particle of particles) {
      // Increasing expansion advances toward the lungs. Reversing the signal
      // retraces the path. Phase and position never depend on animation history.
      const t = (particle.offset + sample.level * 2.3) % 1;
      const head = particleAt(t, particle.lane, points, scale);
      // Tracers lose opacity beyond the lips and regain it on their return.
      const depth = Math.max(0, (t - 0.46) / 0.54);
      const opacity = 0.18 + 0.76 * Math.exp(-3.4 * depth);
      ctx.globalAlpha = opacity * intensity * Math.min(1, t * 13, (1 - t) * 13);
      ctx.beginPath();
      ctx.arc(head.x, head.y, radius * particle.radius, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  new ResizeObserver(() => {
    width = avatar.clientWidth;
    height = avatar.clientHeight;
    const dpr = devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    paint();
  }).observe(avatar);
  avatar.addEventListener('camera-change', paint);
  reducedMotion.addEventListener('change', paint);

  return function update(next) {
    sample = next;
    let phase = '';
    if (sample) {
      if (sample.rate > QUIET_RATE) phase = 'Inhaling';
      else if (sample.rate < -QUIET_RATE) phase = 'Exhaling';
      else phase = 'Steady';
    }
    if (label.textContent !== phase) label.textContent = phase;
    label.hidden = !phase;
    paint();
  };
}
