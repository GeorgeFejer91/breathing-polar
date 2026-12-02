// The fourth field is the display gain recorded in the pilot trials.
export const CONDITIONS = [
  ['normal', 'Normal breathing', 'Color target', 1],
  ['deep', 'Deep breathing', 'Color target', 0.5],
  ['shallow', 'Shallow breathing', 'Color target', 1.5],
  ['normal_no_feedback', 'Normal breathing', 'Gray target', 1],
  ['deep_no_feedback', 'Deep breathing', 'Gray target', 0.5],
  ['shallow_no_feedback', 'Shallow breathing', 'Gray target', 1.5],
];

export const FORMAT = 'respyra-replay-v1';
export const ORIGINAL_FORMAT = 'respyra-original-replay-v1';
export const STEP = 0.05;
export const DURATION = 40;
export const FRAME_COUNT = 1 + Math.round(DURATION / STEP);
export const MAX_FILE_BYTES = 16 * 1024 * 1024;
export const MAX_FRAME_AGE_MS = 150;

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

export function atOrBefore(ordered, time, stamp) {
  let low = 0;
  let high = ordered.length;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (stamp(ordered[mid]) <= time) low = mid + 1;
    else high = mid;
  }
  return low - 1;
}

const keyFor = trial => `${trial.condition}:${trial.repeat}`;

export function readOriginal(value) {
  if (value?.format !== ORIGINAL_FORMAT || !Array.isArray(value.recordings) || value.recordings.length !== 2) {
    throw new Error('Choose a Respyra original replay JSON file.');
  }
  for (const recording of value.recordings) {
    if (!Array.isArray(recording) || recording.length !== 36) throw new Error('Expected 36 trials per recording.');
    const keys = new Set();
    let end = 0;
    for (const trial of recording) {
      const {condition, repeat, start_ms: start, end_ms: stop, frames} = trial;
      const key = keyFor(trial);
      if (!CONDITIONS.some(([id]) => id === condition) || ![1, 2, 3, 4, 5, 6].includes(repeat)
          || keys.has(key) || !Number.isInteger(start) || !Number.isInteger(stop) || start < end || stop <= start
          || !Array.isArray(frames) || !frames.length) throw new Error('Invalid original trial schedule.');
      let previous = -1;
      for (const frame of frames) {
        if (!Array.isArray(frame) || frame.length !== 6) throw new Error('Invalid original replay frame.');
        const [time, ...values] = frame;
        const hue = values.pop();
        if (!Number.isInteger(time) || time <= previous || time > stop - start + 1
            || (hue !== null && (!Number.isInteger(hue) || hue < 0 || hue > 120))
            || values.some(x => x !== null && (!Number.isFinite(x) || x < 0 || x > 1))) {
          throw new Error('Invalid original replay frame.');
        }
        previous = time;
      }
      keys.add(key);
      end = stop;
    }
  }
  return new Map(value.recordings[0].map(trial => {
    const key = keyFor(trial);
    return [key, [trial.frames, value.recordings[1].find(other => keyFor(other) === key).frames]];
  }));
}

export function timedGrid(slots) {
  return new Map([...slots].map(([key, tracks]) => [key, tracks.map(frames =>
    frames.map((frame, i) => [Math.round(i * STEP * 1000), ...frame, null]))]));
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
