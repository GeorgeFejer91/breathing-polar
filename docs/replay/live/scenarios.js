import {DURATION} from '../data.js?v=trial-gain';

export const INFERENCE_HZ = 10;
export const TARGET_AMPLITUDE = 2 / 7;
const BOX_PHASE_SECONDS = 4;
const BOX_ROUNDS = 2;
const boxPhases = [
  {label: 'Inhale', prompt: 'Inhale as the dot rises.'},
  {label: 'Hold after inhale', prompt: 'Hold at the top.'},
  {label: 'Exhale', prompt: 'Exhale as the dot falls.'},
  {label: 'Hold after exhale', prompt: 'Hold at the bottom.'},
];
const boxPeriod = boxPhases.length * BOX_PHASE_SECONDS;

export const clampLevel = level => Math.max(0, Math.min(1, level));

export function pacedTarget(seconds, amplitude = TARGET_AMPLITUDE) {
  return 0.5 + amplitude * Math.sin(2 * Math.PI * seconds / 10);
}

function boxTarget(seconds) {
  const step = Math.max(0, seconds) % boxPeriod / BOX_PHASE_SECONDS;
  const phase = Math.floor(step);
  const progress = step - phase;
  const displacement = [2 * progress - 1, 1, 1 - 2 * progress, -1][phase];
  return 0.5 + TARGET_AMPLITUDE * displacement;
}

export const scenarios = {
  paced: {
    duration: DURATION,
    description: 'Four breaths at six per minute. 40 s total.',
    level: seconds => pacedTarget(seconds),
  },
  box: {
    duration: boxPeriod * BOX_ROUNDS,
    description: 'Inhale, hold, exhale, then hold for 4 s each. Two rounds, 32 s total.',
    level: boxTarget,
  },
};

export function boxPhaseAt(seconds) {
  const age = Math.max(0, Math.min(seconds, scenarios.box.duration));
  const index = Math.min(Math.floor(age / BOX_PHASE_SECONDS), BOX_ROUNDS * boxPhases.length - 1);
  return {...boxPhases[index % boxPhases.length], remaining: Math.ceil((index + 1) * BOX_PHASE_SECONDS - age)};
}

export function boxScores(levels) {
  const shown = levels.map(level => Number.isFinite(level) ? clampLevel(level) : null);
  let totalError = 0;
  let scored = 0;
  for (const [i, level] of shown.entries()) {
    if (level === null) continue;
    totalError += Math.abs(level - boxTarget(i / INFERENCE_HZ));
    scored++;
  }
  function holdMovement(phase) {
    const ticks = BOX_PHASE_SECONDS * INFERENCE_HZ;
    const spans = [];
    for (let round = 0; round < BOX_ROUNDS; round++) {
      const start = (round * boxPhases.length + phase) * ticks;
      const hold = shown.slice(start, start + ticks);
      if (hold.length === ticks && hold.every(Number.isFinite)) {
        spans.push(Math.max(...hold) - Math.min(...hold));
      }
    }
    return {span: spans.length ? Math.max(...spans) : null, count: spans.length};
  }
  return {
    meanError: scored ? totalError / scored : null, seconds: scored / INFERENCE_HZ,
    high: holdMovement(1), low: holdMovement(3),
  };
}
