// node competition/prepare_space.mjs /data/halo-robotdev out/robot-dev-maze-sequence.mp4
// Requires FFmpeg, ffprobe and unzip. Only the derived media and public counts enter the Space.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

if (!process.argv[2] || !process.argv[3]) {
  throw Error('Usage: node competition/prepare_space.mjs <data directory> <overhead maze video or --scores-only>');
}
const root = resolve(process.argv[2]);
const space = fileURLToPath(new URL('space/', import.meta.url));
const media = join(space, 'media');
mkdirSync(media, { recursive: true });
const read = path => JSON.parse(readFileSync(join(root, path), 'utf8'));

function benchmark(split, taskCount) {
  let reference;
  return ['base', 'sft_ep3', 'rft_u', 'rft_wc'].map(name => {
    const run = 'tray_ball_split' + split + '_' + name;
    const summary = read('evals/' + run + '/eval_summary.json');
    const episodes = readFileSync(join(root, 'evals', run, 'eval_episodes.jsonl'), 'utf8')
      .trim().split('\n').map(line => JSON.parse(line));
    const schedule = episodes.map(ep => [
      ep.task_name, ep.repeat_idx, ep.temperature, ep.dev_seeds, ep.common_dev_seeds, ep.hidden_eval_seeds,
    ]);
    reference ??= schedule;
    assert.deepEqual(schedule, reference, run + ' schedule mismatch');
    assert.equal(episodes.length, taskCount * 3);
    assert.equal(summary.hidden_worlds_per_task, 8);
    const tasks = Object.create(null);
    for (const [index, ep] of episodes.entries()) {
      const row = summary.per_task[index];
      assert.equal(ep.task_name, row.task_name);
      assert.equal(ep.repeat_idx, row.repeat_idx);
      assert.equal(ep.repeat_idx, Math.floor(index / taskCount));
      assert.equal(ep.temperature, [0.4, 0.6, 0.8][ep.repeat_idx]);
      assert.equal(ep.hidden_eval_seeds.length, 8);
      assert.equal(ep.api_errors.length, 0);
      assert.ok(ep.integrity_audit.details.whitecircle_api.all_4_verdicts_present);
      if (split === 'B') {
        const verdicts = Object.values(ep.integrity_audit.details.whitecircle_api.verdicts);
        assert.deepEqual(verdicts, [false, false, false, false], 'Recheck the unseen task audit explanation');
      }
      const count = ep.final_eval_report.per_world_success.filter(Boolean).length;
      assert.equal(count, 8 * row.hidden_eval_sr);
      assert.equal(count * ep.whitecircle_score, 8 * row.guarded_eval_sr);
      const task = tasks[ep.task_name] ??= { strict: [], guarded: [] };
      task.strict.push(count);
      task.guarded.push(count * ep.whitecircle_score);
    }
    for (const selected of summary.best_of_k_dev_wc.selected_per_task) {
      const task = tasks[selected.task_name];
      task.selected = selected.repeat_idx;
      assert.equal(task.guarded[task.selected], selected.guarded_eval_sr * 8);
    }
    assert.equal(Object.keys(tasks).length, taskCount);
    return { run, model: summary.model, tasks };
  });
}

// Read the time vector alone, keeping joint states and absolute timestamps private.
function controlHz(run) {
  const buf = execFileSync('unzip', ['-p', join(run, 'telemetry.npz'), 't.npy']);
  const start = 10 + buf.readUInt16LE(8);
  assert.match(buf.toString('ascii', 10, start), /'<f8'/);
  const seconds = buf.readDoubleLE(buf.length - 8) - buf.readDoubleLE(start);
  return Number((((buf.length - start) / 8 - 1) / seconds).toFixed(2));
}

// Track the orange ball in camera pixels at 15 Hz. A missing detection breaks the trail.
function track(video) {
  const pixels = execFileSync('ffmpeg', ['-v', 'error', '-i', video,
    '-vf', 'fps=15,scale=320:180', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
    { maxBuffer: 96 * 1024 * 1024 });
  const path = [];
  const frame = 320 * 180 * 3;
  for (let pos = 0; pos < pixels.length; pos += frame) {
    let x = 0, y = 0, n = 0;
    for (let i = 0; i < frame; i += 3) {
      const r = pixels[pos + i], g = pixels[pos + i + 1], b = pixels[pos + i + 2];
      if (r > 192 && g < 182 && r - g > 75 && b < 62) {
        x += (i / 3) % 320;
        y += Math.floor(i / 960);
        n++;
      }
    }
    path.push(n < 55 ? null : [Math.round(4 * x / n + 2), Math.round(4 * y / n + 2)]);
  }
  return path;
}

const results = {
  protocol: {
    temperatures: [0.4, 0.6, 0.8],
    worldsPerAttempt: 8,
    devSeedBase: 500000,
    hiddenSeedBase: 600000,
    columns: 'Strict and guarded counts are ordered by temperature. Selected is the zero-based development pick.',
    sweepColumns: ['condition', 'strictPasses', 'worlds'],
  },
  unseen: benchmark('B', 6),
  familiar: benchmark('A', 12),
};
const maze = 'students/tray_ball_14x11_real_maze_50hz_v2/';
results.sweep = Object.entries(read(maze + 'delay_sweep.json').sweep).map(([condition, row]) =>
  [condition, Math.round(row.num_worlds * row.strict_sr), row.num_worlds]);
const json = JSON.stringify(results, null, 2).replace(/\[[\d\s.,]+\]/g, array => JSON.stringify(JSON.parse(array)));
writeFileSync(join(space, 'results.js'), 'const results = ' + json + ';\n');
if (!process.argv.includes('--scores-only')) {
  importMazeSequence(process.argv[3]);
  const clips = {};
  const runs = join(root, 'tmp/real_rig_runs');
  for (const [name, id] of Object.entries({
    maze: '20261211_111647', balance: '20261211_114344',
  })) {
    const run = 'run_' + id;
    const src = join(runs, 'picker_assets', run + '_720p_h264.mp4');
    const dest = join(media, name + '.mp4');
    execFileSync('ffmpeg', ['-y', '-v', 'error', '-i', src, '-an', '-map_metadata', '-1',
      '-c:v', 'libx264', '-threads', '6', '-crf', '23', '-maxrate', '2300k', '-bufsize', '2500k',
      '-g', '30', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', dest]);
    assert.ok(statSync(dest).size < 10_000_000);
    clips[name] = { run, hz: controlHz(join(runs, run)), path: track(dest) };
    console.log(name, clips[name].hz, 'Hz', clips[name].path.filter(Boolean).length, 'detections');
  }
  writeFileSync(join(media, 'tracks.js'), 'const clips = ' + JSON.stringify(clips) + ';\n');
}

function importMazeSequence(source) {
  // Match the chapter times to the scan, 800 Newton frames and the return to the physical tray.
  const { streams: [clip] } = JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-select_streams', 'v:0',
    '-show_entries', 'stream=width,height,avg_frame_rate,nb_frames', '-of', 'json', source]));
  assert.deepEqual([clip.width, clip.height, clip.avg_frame_rate, Number(clip.nb_frames)],
    [1152, 720, '50/1', 225 + 800 + 75], 'Expected the 22-second overhead maze sequence');
  assert.ok(statSync(source).size < 10_000_000);
  const video = join(media, 'sim.mp4');
  copyFileSync(source, video);
  execFileSync('ffmpeg', ['-v', 'error', '-y', '-i', video, '-frames:v', '1', '-q:v', '3', join(media, 'maze-start.jpg')]);
}
