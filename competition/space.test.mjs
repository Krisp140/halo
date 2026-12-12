// node --test competition/space.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { guideStep } from './space/guide.js';
import { balancePose } from './space/mark.js';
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

const evidenceSource = readFileSync(new URL('space/evidence.js', import.meta.url), 'utf8');
const evidence = JSON.parse(evidenceSource.slice(evidenceSource.indexOf('{'), evidenceSource.lastIndexOf('}') + 1));
const html = readFileSync(new URL('space/index.html', import.meta.url), 'utf8');

test('the browser tab uses the black tray while the header keeps its animated artwork', () => {
  const icon = readFileSync(new URL('space/mark.svg', import.meta.url), 'utf8');
  assert.match(html, /rel="icon"[^>]*href="mark\.svg\?v=\d+"/);
  assert.match(icon, /<g[^>]*stroke="#000"/);
  assert.match(icon, /<circle[^>]*fill="#ff813c"/);
  assert.match(html, /class="brand">\s*<svg[\s\S]*?id="tray"/);
});

test('the logo counter-tilts, overshoots and settles after a nudge from either side', () => {
  for (const direction of [-1, 1]) {
    const catchPose = balancePose(0.25, 0, direction);
    const returnPose = balancePose(0.8, 0, direction);
    assert.ok(catchPose.ball * direction > 5);
    assert.ok(catchPose.tilt * direction < 0);
    assert.ok(returnPose.ball * direction < 0);
    assert.ok(Math.abs(returnPose.ball) < Math.abs(catchPose.ball));
    assert.ok(Math.abs(balancePose(3.5, 0, direction).ball) < 0.25);
  }
});

test('work per episode distinguishes the supervised and guarded checkpoints', () => {
  assert.deepEqual(evidence.usage.map(u => u.mean_tokens), [161349, 49158, 64572, 43822]);
  assert.deepEqual(evidence.usage.map(u => u.mean_turns), [9.89, 5.67, 7.17, 5.89]);
  assert.ok(evidence.usage.every(u => u.episodes === 18));
  assert.equal((evidence.usage[0].mean_tokens / evidence.usage[1].mean_tokens).toFixed(1), '3.3');
});

test('student validation scores include the failed center-drop control and both maze runs', () => {
  assert.equal(evidence.students.length, 13);
  const scenarios = new Map(evidence.students.map(s => [s.id, s.randomized]));
  assert.equal(scenarios.get('tray_ball_center_drop_base'), 0);
  assert.equal(scenarios.get('tray_ball_14x11_real_maze_50hz'), 14);
  assert.equal(scenarios.get('tray_ball_14x11_real_maze_50hz_v2'), 24);
});

test('the maze comparison identifies simulation scores and links back to the physical demonstration', () => {
  const maze = html.slice(html.indexOf('id="vision"'), html.indexOf('id="delays"'));
  assert.deepEqual([...maze.matchAll(/<figure id="([^"]+)"/g)].map(m => m[1]), ['student_maze']);
  assert.doesNotMatch(maze, /class="tabs"/);
  assert.deepEqual([...maze.matchAll(/data-start="([\d.]+)"[^>]*>([^<]+)</g)].map(m => m.slice(1)), [
    ['0', 'Real maze'], ['2', '3D replica'], ['4.5', 'Simulated solve'],
  ]);
  assert.match(maze, /data-start="0" data-return="21\.25" aria-current="step"/);
  assert.match(maze, /data-start="2" data-cue="2\.9">3D replica/);
  assert.match(maze, /poster="media\/maze-start\.jpg\?v=overhead" src="media\/sim\.mp4\?v=overhead"/);
  assert.doesNotMatch(maze, /inset/i);
  assert.match(maze, /Maze validation in simulation/);
  assert.match(maze, /6\/24[\s\S]*24\/24[\s\S]*After DAgger/);
  assert.match(maze, /id="watch-maze" href="#player"/);
  assert.match(html, /data-clip="maze"/);
});

test('preliminary manipulation trials stay separate from three-repeat results', () => {
  const runs = evidence.manipulation.runs;
  assert.equal(runs.filter(r => r.repeats === 1).length, 30);
  const totals = runs.filter(r => r.repeats === 3).map(r => r.counts.reduce((a, b) => a + b));
  assert.deepEqual(totals.sort((a,b) => a-b), [0, 0, 2, 2, 8]);
});

test('every recording identifies its physical or simulated source', () => {
  const films = html.match(/<figure\b[\s\S]*?<\/figure>/g).filter(f => f.includes('<video'));
  assert.equal(films.length, 8);
  for (const film of films) {
    if (!film.includes('id="balance-video"')) assert.ok(film.includes('class="badge"'));
    if (film.includes('id="student_maze"')) {
      assert.equal(film.match(/<button class="badge" data-start=/g).length, 3);
    } else {
      assert.ok(film.includes(/id="(rig|balance-video)"/.test(film) ? 'Real robot' : 'Simulation'));
    }
  }
  assert.doesNotMatch(html, /all videos are simulation/i);
});

test('the repair tab leads to the interactive episode', () => {
  const comparison = html.slice(html.indexOf('<figure id="debug_attempt1_vs_attempt2"'), html.indexOf('<figure id="student_double_poke'));
  assert.match(comparison, /<figure id="debug_attempt1_vs_attempt2">/);
  assert.match(comparison, /src="media\/debug_attempt1_vs_attempt2\.mp4\?v=4s"/);
  assert.match(comparison, /poster="media\/debug_attempt1_vs_attempt2\.jpg\?v=4s"/);
  assert.match(comparison, /href="#viewer"/);
  assert.doesNotMatch(comparison, /<pre|class="terminal"/);
});

test('How the robot learns groups the repair and both student comparisons before the viewer', () => {
  const group = html.slice(html.indexOf('id="method"'), html.indexOf('id="viewer"'));
  assert.doesNotMatch(group, /rate_2hz/);
  const tabs = [...group.matchAll(/aria-controls="([^"]+)" aria-pressed="(\w+)"/g)];
  assert.deepEqual(tabs.map(m => m.slice(1)), [
    ['debug_attempt1_vs_attempt2', 'true'],
    ['student_double_poke_teacher_vs_student', 'false'],
    ['student_center_drop_base_vs_rft_wc', 'false'],
  ]);
  const panels = [...group.matchAll(/<figure id="([^"]+)"( hidden)?>/g)];
  assert.deepEqual(panels.map(m => m[1]), tabs.map(m => m[1]));
  assert.deepEqual(panels.map(m => Boolean(m[2])), [false, true, true]);
  assert.equal(group.match(/<video /g).length, 3);
});

test('Project facts links to the checkpoint, training datasets and source branch', () => {
  const facts = html.slice(html.indexOf('id="facts"'), html.indexOf('id="materials"'));
  assert.deepEqual([...facts.matchAll(/<a\b[^>]*href="([^"]+)"/g)].map(m => m[1]), [
    'https://huggingface.co/Kristian1/nemotron-3.5-lightning-tray-ball-rft-whitecircle',
    'https://huggingface.co/datasets/Kristian1/halo-tray-ball-datasets',
    'https://github.com/Krisp140/halo/tree/work/robotdev',
  ]);
});

test('the opening and results sections lead with their titles', () => {
  assert.match(html, /<div class="intro">\s*<h1 id="intro">/);
  assert.match(html, /<div class="progression"[^>]*>\s*<h2 id="benchmark">/);
  assert.doesNotMatch(html, /id="metric-name"|class="sigil"/);
  assert.match(html, /<dt>Track<\/dt><dd>White Circle Halo Competition · ft-nemotron/);
});

test('the results pair the interactive simulation tree with the balance recording', () => {
  const banner = html.slice(html.indexOf('id="results"'), html.indexOf('id="tasks"'));
  assert.match(banner, /id="sample"/);
  assert.match(banner, /id="checkpoints"/);
  assert.match(banner, /id="balance-video" src="media\/balance\.mp4"/);
  assert.match(banner, /aria-label="Real robot balancing a ball"/);
  assert.doesNotMatch(banner, /<figcaption/);
  assert.doesNotMatch(banner, /media\/(wide|maze)\.mp4/);
});

test('the wide edit opens muted and the tracked maze remains a separate choice', () => {
  assert.deepEqual([...html.matchAll(/data-clip="([^"]+)"/g)].map(m => m[1]), ['wide', 'maze', 'balance']);
  assert.match(html, /<video id="rig"[^>]* muted [^>]*src="media\/wide\.mp4"/);
  assert.match(html, /data-clip="wide" aria-pressed="true"/);
  assert.match(html, /data-clip="maze" aria-pressed="false"/);
  assert.match(html, /id="real-badge" hidden/);
  assert.match(html, /id="sim-badge">.*Simulation/);
  assert.match(html, /id="sound" aria-label="Unmute recording"/);
  assert.doesNotMatch(html, /id="clip-note"|aria-describedby="caption"/);
});

test('only the results and learning comparisons advance as playlists', () => {
  const groups = [...html.matchAll(/<div class="replays"[^>]* data-playlist>\s*<div class="tabs"[^>]*>(.*?)<\/div>/gs)];
  assert.equal(html.match(/\bdata-playlist\b/g).length, 2);
  assert.deepEqual(groups.map(group => [...group[1].matchAll(/aria-controls="([^"]+)"/g)].map(m => m[1])), [
    ['reel_heldout_grid', 'hero_base_vs_trained'],
    ['debug_attempt1_vs_attempt2', 'student_double_poke_teacher_vs_student', 'student_center_drop_base_vs_rft_wc'],
  ]);
  assert.match(html, /<video id="rig"[^>]* loop /);
});

test('the episode viewer opens at double speed independently of the videos', () => {
  assert.match(html, /id="episode-speed" aria-label="Replay speed, 2 times">2×<\/button>/);
  assert.match(html, /id="speed"[^>]*>1×<\/button>/);
});

test('the guide locates the repaired waypoint update in the recorded code', () => {
  const write = code => ({
    call: { function: { name: 'write_policy', arguments: JSON.stringify({ code }) } },
    result: '{}',
  });
  const episode = {
    scenario: 'unseen_l_maze', run: 'tray_ball_splitB_rft_wc',
    calls: [write('idx = int(np.argmin(dists))'), write('if reached:\n    self.wp_idx += 1')],
  };
  const first = guideStep(episode, 0);
  const repair = guideStep(episode, 1);
  assert.equal(first.lines[first.focus], 'idx = int(np.argmin(dists))');
  assert.equal(repair.lines[repair.focus], '    self.wp_idx += 1');
  assert.equal(repair.attempt, 2);
});

test('the guide distinguishes a runtime failure from a missed target', () => {
  const report = {
    per_world_metrics: [{ passed: false, xy_err_m: 0.224 }],
    failure_traces: [{ reasons: ['RUNTIME_ERROR: step() raised ValueError'] }],
  };
  const turn = { call: { function: { name: 'run_rollouts' } }, result: JSON.stringify(report) };
  const episode = { calls: [turn] };
  assert.match(guideStep(episode, 0).detail, /shape error/);
  report.failure_traces = [];
  turn.result = JSON.stringify(report);
  assert.match(guideStep(episode, 0).detail, /224 mm/);
});
