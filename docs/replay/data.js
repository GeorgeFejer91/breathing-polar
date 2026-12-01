export const CONDITIONS = [
  ['normal', 'Normal · color', '1.0× gain · color cue'],
  ['deep', 'Deep · color', '0.5× gain · color cue'],
  ['shallow', 'Shallow · color', '1.5× gain · color cue'],
  ['normal_no_feedback', 'Normal · gray', '1.0× gain · gray dot'],
  ['deep_no_feedback', 'Deep · gray', '0.5× gain · gray dot'],
  ['shallow_no_feedback', 'Shallow · gray', '1.5× gain · gray dot'],
];

export const FORMAT = 'respyra-replay-v1';
export const STEP = 0.05;
export const DURATION = 40;
export const FRAME_COUNT = 1 + Math.round(DURATION / STEP);
export const MAX_FILE_BYTES = 16 * 1024 * 1024;

export function readReplay(value) {
  if (value?.format !== FORMAT || value.step_s !== STEP || value.duration_s !== DURATION) {
    throw new Error('Choose a Respyra replay JSON file.');
  }
  if (!Array.isArray(value.trials) || value.trials.length !== 36) {
    throw new Error('The replay file must contain all 36 condition and repeat combinations.');
  }
  const slots = new Map();
  for (const trial of value.trials) {
    const key = `${trial?.condition}:${trial?.repeat}`;
    if (!CONDITIONS.some(([condition]) => condition === trial?.condition)
        || ![1, 2, 3, 4, 5, 6].includes(trial?.repeat) || slots.has(key)
        || !Array.isArray(trial.tracks) || trial.tracks.length !== 2) {
      throw new Error('A condition or repeat in the replay is missing or duplicated.');
    }
    for (const frames of trial.tracks) {
      if (!Array.isArray(frames) || frames.length !== FRAME_COUNT || !frames.every(frame =>
        Array.isArray(frame) && frame.length === 4 && frame.every(sample =>
          sample === null || (Number.isFinite(sample) && sample >= 0 && sample <= 1)))) {
        throw new Error('Replay frames must contain four normalized values or missing samples.');
      }
    }
    slots.set(key, trial.tracks);
  }
  return slots;
}

export function averageTracks(first, second) {
  return first.map((frame, i) => frame.map((value, channel) => {
    const paired = second[i][channel];
    return value === null || paired === null ? null : (value + paired) / 2;
  }));
}

export function makeDemo() {
  const clip = value => Math.max(0, Math.min(1, value));
  const trials = CONDITIONS.flatMap(([condition], index) => Array.from({length: 6}, (_, i) => {
    const gainBias = [0, -.052, .045][index % 3];
    const tracks = [0, 1].map(pilot => Array.from({length: FRAME_COUNT}, (_, j) => {
      const time = j * STEP;
      const phase = 2 * Math.PI * time / 10;
      const target = 0.5 + 0.28 * Math.sin(phase);
      const belt = 0.5 + (0.28 + gainBias) * Math.sin(phase - 0.08 - pilot * 0.21)
        + 0.022 * Math.sin(phase * 2.4 + (i + pilot) * 0.7);
      return [target, belt, belt + 0.055 * Math.sin(phase - 1.18) + pilot * 0.025,
        0.5 + (belt - 0.5) * 1.15 - 0.035 * Math.cos(phase + pilot * 0.35)].map(clip);
    }));
    return {condition, repeat: i + 1, tracks};
  }));
  return readReplay({format: FORMAT, step_s: STEP, duration_s: DURATION, trials});
}
