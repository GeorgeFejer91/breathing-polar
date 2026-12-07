import assert from 'node:assert/strict';
import test from 'node:test';
import {boxPhaseAt, boxScores, scenarios} from '../docs/replay/live/scenarios.js';

test('paced and box scenarios retain their own cue shapes and durations', () => {
  const {paced, box} = scenarios;
  assert.equal(paced.duration, 40);
  const pacedExpected = [0.5, 0.5 + 2 / 7, 0.5, 0.5 - 2 / 7, 0.5];
  [0, 2.5, 5, 7.5, 10].forEach((time, i) => assert.ok(Math.abs(paced.level(time) - pacedExpected[i]) < 1e-12));
  assert.equal(box.duration, 32);
  const low = box.level(0);
  const high = box.level(4);
  assert.ok(low < high);
  assert.deepEqual([0, 4, 6, 8, 10, 12, 14, 16, 32].map(box.level),
    [low, high, high, high, 0.5, low, low, low, low]);
  assert.deepEqual([0, 4, 8, 12, 16, 32].map(t => boxPhaseAt(t).label),
    ['Inhale', 'Hold after inhale', 'Exhale', 'Hold after exhale', 'Inhale', 'Hold after exhale']);
  assert.equal(boxPhaseAt(7.5).remaining, 1);
  assert.equal(boxPhaseAt(32).remaining, 0);
});

test('box scores use display levels and require all ticks of a hold', () => {
  const levels = Array.from({length: 320}, (_, i) => scenarios.box.level(i / 10));
  assert.deepEqual(boxScores(levels), {
    meanError: 0, seconds: 32, high: {span: 0, count: 2}, low: {span: 0, count: 2},
  });
  levels[40] = 2;  // Clipped to the top of the display.
  levels[120] = null;
  const scores = boxScores(levels);
  assert.equal(scores.seconds, 31.9);
  assert.equal(scores.high.span, 1 - scenarios.box.level(4));
  assert.equal(scores.low.count, 1);
  assert.ok(scores.meanError > 0);
  assert.equal(boxScores(Array(320).fill(null)).meanError, null);
});
