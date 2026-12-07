import assert from 'node:assert/strict';
import test from 'node:test';
import {liveCandidates, topLiveCandidates} from '../docs/replay/live/candidates.js';

test('quick picks use default leaderboard order, excluding replay-only and later-trial entries', () => {
  const data = {methods: ['one', 'replay', 'three', 'four', 'five', 'later'].map(name => ['Polar', name])};
  const entries = liveCandidates(data, new Map(), [[0], [1], [2], [3], [4]], [5], {
    'benchmark-0': [], 'benchmark-2': [], 'benchmark-3': [], 'benchmark-4': [], 'benchmark-5': [],
  });
  const picks = topLiveCandidates(entries);
  assert.deepEqual(picks.map(([id, entry]) => [id, entry.label]), [
    ['benchmark-0', '#1 · Polar · one'], ['benchmark-2', '#3 · Polar · three'], ['benchmark-3', '#4 · Polar · four'],
  ]);
  assert.deepEqual(topLiveCandidates(new Map([['benchmark-5', entries.get('benchmark-5')]])), []);
});
