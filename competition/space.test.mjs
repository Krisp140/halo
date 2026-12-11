// node --test competition/space.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { trainingProgression } from './space/report.js';

const source = readFileSync(new URL('space/results.js', import.meta.url), 'utf8');
const results = JSON.parse(source.slice(source.indexOf('{'), source.lastIndexOf('}') + 1));

// Counts from the eight archived eval_summary.json reports in model order.
const expected = {
  unseen: { n: 6, strict: [33, 122, 88, 120], guarded: [32, 117, 88, 120], selected: [24, 48, 35, 40] },
  familiar: { n: 12, strict: [77, 253, 232, 246], guarded: [72, 253, 232, 246], selected: [40, 95, 88, 96] },
};
for (const [split, totals] of Object.entries(expected)) {
  test(split + ' counts include all three repeats and only the development pick for best of 3', () => {
    const models = results[split];
    assert.equal(models.length, 4);
    for (const [i, model] of models.entries()) {
      const rows = Object.values(model.tasks);
      assert.equal(rows.length, totals.n);
      assert.deepEqual(Object.keys(model.tasks), Object.keys(models[0].tasks));
      for (const key of ['strict', 'guarded']) {
        assert.ok(rows.every(row => row[key].length === 3));
        const count = rows.flatMap(row => row[key]).reduce((n, value) => n + value, 0);
        assert.equal(count, totals[key][i]);
      }
      assert.equal(rows.reduce((n, row) => n + row.guarded[row.selected], 0), totals.selected[i]);
    }
  });
}

test('the successful L-maze repair is distinct from the development pick', () => {
  const maze = results.unseen[3].tasks.unseen_l_maze;
  assert.deepEqual(maze.guarded, [0, 0, 8]);
  assert.equal(maze.selected, 0);
});

test('both RFT branches use the shared SFT checkpoint and unrounded counts', () => {
  const nodes = trainingProgression(expected.unseen.guarded, 144);
  assert.deepEqual(nodes.map(n => n.reference), ['', 'base', 'SFT', 'SFT']);
  assert.deepEqual(nodes.map(n => n.change), [null, 85, -29, 3]);
  assert.deepEqual(nodes.map(n => n.points), ['', '+59.0 pp', '-20.1 pp', '+2.1 pp']);
  assert.equal(trainingProgression(expected.familiar.guarded, 288)[2].points, '-7.3 pp');
});

test('the top checkpoint follows the active metric and task split', () => {
  for (const [split, leaders] of [['unseen', [3, 1, 1]], ['familiar', [1, 1, 3]]]) {
    const counts = expected[split];
    for (const [i, metric] of ['guarded', 'strict', 'selected'].entries()) {
      const nodes = trainingProgression(counts[metric], counts.n * (metric === 'selected' ? 8 : 24));
      assert.deepEqual(nodes.filter(n => n.best), [nodes[leaders[i]]]);
    }
  }
});

test('public results contain only scores and run labels', () => {
  assert.doesNotMatch(source, /https?:|\/data\/|session_id|api_key|messages|policy_code/i);
});
