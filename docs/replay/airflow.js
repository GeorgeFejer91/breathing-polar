const STEP_MS = 50;
const HALF_WINDOW_MS = 250;
const QUIET_RATE = 0.015; // Fraction of the avatar's full excursion per second.

export function sampleAirflow(levelAt, time, duration) {
  if (time < HALF_WINDOW_MS || time > duration - HALF_WINDOW_MS) return null;
  // A sliding Hann window and its derivative give continuous position and
  // velocity from the same belt samples, even on the first frame after a seek.
  const start = (Math.floor(time / STEP_MS) + 1) * STEP_MS - HALF_WINDOW_MS;
  const radiansPerMs = Math.PI / HALF_WINDOW_MS;
  const count = 2 * HALF_WINDOW_MS / STEP_MS;
  let level = 0, rate = 0;
  for (let t = start; t < time + HALF_WINDOW_MS; t += STEP_MS) {
    const value = levelAt(t);
    if (!Number.isFinite(value)) return null;
    const angle = (t - time) * radiansPerMs;
    level += value * (1 + Math.cos(angle));
    rate += value * Math.sin(angle);
  }
  return {level: level / count, rate: rate * radiansPerMs * 1000 / count};
}

const landmarks = ['air', 'mouth', 'throat', 'left-lung', 'right-lung'];
const particles = Array.from({length: 18}, (_, i) => ({
  rest: 0.02 + 0.52 * i / 17,
  lane: i % 2,
  radius: 0.8 + 0.35 * ((i * 0.732051) % 1),
}));

const exhaleColor = [240, 183, 104];
const inhaleColor = [136, 201, 247];

function airflowColor(rate) {
  // Slow reversals pass through a shared midpoint tint at zero velocity.
  const u = Math.max(0, Math.min(1, 0.5 + rate / 0.18));
  const mix = u * u * (3 - 2 * u);
  const channels = exhaleColor.map((v, i) => Math.round(v + (inhaleColor[i] - v) * mix));
  return `rgb(${channels.join(',')})`;
}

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
    if (!sample || reducedMotion.matches || !avatar.loaded) return;
    const points = landmarks.map(name => avatar.queryHotspot('hotspot-' + name)?.canvasPosition);
    if (points.some(p => !p || !Number.isFinite(p.x) || !Number.isFinite(p.y))) return;
    const [, mouth, , left, right] = points;
    const scale = Math.hypot(mouth.x - (left.x + right.x) / 2, mouth.y - (left.y + right.y) / 2);
    const radius = Math.max(1.3, Math.min(3.5, scale * 0.032));
    ctx.fillStyle = airflowColor(sample.rate);
    for (const particle of particles) {
      // Each tracer retraces its own bounded excursion as the belt contracts.
      const t = particle.rest + 0.45 * sample.level;
      const head = particleAt(t, particle.lane, points, scale);
      // Tracers lose opacity beyond the lips and regain it on their return.
      const depth = Math.max(0, (t - 0.46) / 0.54);
      ctx.globalAlpha = 0.14 + 0.54 * Math.exp(-3.4 * depth);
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
