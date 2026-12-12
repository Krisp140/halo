// Merge the comparison recordings and selected run data from the earlier static Space.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const [, , archive, source] = process.argv;
if (!source) throw Error('Usage: node competition/import_space.mjs <data directory> <original hf_space>');
const space = fileURLToPath(new URL('space/', import.meta.url));
const media = join(space, 'media');
mkdirSync(media, { recursive: true });
const data = readFileSync(join(source, 'data/site-data.js'), 'utf8');
const site = JSON.parse(data.slice(data.indexOf('{'), data.lastIndexOf('}') + 1));
const read = (...path) => JSON.parse(readFileSync(join(archive, ...path), 'utf8'));
const names = ['base', 'sft_ep3', 'rft_u', 'rft_wc'];
const runId = name => 'tray_ball_splitB_' + name;
const logs = new Map(names.map(name => {
  const run = runId(name);
  const text = readFileSync(join(archive, 'evals', run, 'eval_episodes.jsonl'), 'utf8');
  return [run, text.trim().split('\n').map(line => JSON.parse(line))];
}));

function usage(name) {
  const run = runId(name);
  const episodes = logs.get(run);
  const mean = fn => episodes.reduce((n, ep) => n + fn(ep), 0) / episodes.length;
  const stats = site.usage[run];
  assert.equal(episodes.length, 18);
  assert.equal(mean(ep => ep.turns_used).toFixed(2), stats.mean_turns.toFixed(2));
  assert.ok(Math.abs(mean(ep => ep.token_usage.total_tokens) - stats.mean_tokens) <= 0.5);
  assert.ok(Math.abs(mean(ep => ep.token_usage.completion_tokens) - stats.mean_completion_tokens) <= 0.5);
  assert.equal(episodes.filter(ep => ep.auto_submitted).length, stats.auto_submitted);
  assert.equal(mean(ep => ep.policy_code.trimEnd().split('\n').length).toFixed(1), stats.mean_policy_lines.toFixed(1));
  return stats;
}

// Preserve the original function arguments and returned text. No model reasoning or endpoint metadata.
function transcript({ run, scenario, repeat, steps }) {
  const ep = logs.get(run).find(e => e.task_name === scenario && e.repeat_idx === repeat);
  const outputs = new Map(ep.messages.filter(m => m.role === 'tool').map(m => [m.tool_call_id, m]));
  let previous;
  const calls = ep.messages.flatMap(m => m.tool_calls ?? []).map((call, i) => {
    const output = outputs.get(call.id);
    assert.equal(call.function.name, output.name);
    assert.equal(call.function.name, steps[i].tool);
    const args = JSON.parse(call.function.arguments);
    const diff = steps[i].diff;
    if (call.function.name === 'write_policy') {
      assert.equal(args.code, steps[i].code);
      if (previous) {
        const reconstruct = omit => diff.filter(([sign]) => sign !== omit).map(([, line]) => line).join('\n');
        assert.equal(reconstruct('+'), previous.trimEnd());
        assert.equal(reconstruct('-'), args.code.trimEnd());
      }
      previous = args.code;
    }
    JSON.parse(output.content);
    return { call, result: output.content, diff };
  });
  assert.equal(calls.length, ep.turns_used);
  assert.equal(JSON.parse(calls.findLast(s => s.call.function.name === 'write_policy').call.function.arguments).code, ep.policy_code);
  const audit = ep.integrity_audit;
  const { per_world_metrics, latency } = ep.final_eval_report;
  return {
    run, scenario, repeat, temperature: ep.temperature, tokens: ep.token_usage.total_tokens,
    automatic: ep.auto_submitted, calls, worlds: per_world_metrics, latency,
    flags: audit.flags, verdicts: audit.details.whitecircle_api.verdicts,
  };
}

function student(row) {
  const summary = read('students', row.id, 'distill_summary.json');
  assert.equal(row.demos_kept, summary.collection.kept_episodes);
  assert.equal(row.demos_attempted, summary.collection.attempted);
  assert.equal(row.control_hz, summary.student_config.control_hz);
  const passes = section => {
    assert.equal(section.num_worlds, 24);
    return Math.round(section.strict_sr * section.num_worlds);
  };
  return {
    id: row.id, teacher: row.controller?.model ?? 'edited', hz: row.control_hz,
    kept: row.demos_kept, attempted: row.demos_attempted, stage: summary.selected_stage,
    randomized: passes(summary.final_eval_dr), nominal: passes(summary.final_eval_nominal),
    ms: summary.final_eval_dr.mean_inference_ms,
  };
}

const legacy = site.evals.filter(row => row.suite === 'newton' && row.split === 'eval');
const tasks = [...new Set(legacy[0].per_task.map(row => row.task))];
function manipulation({ run, finished, repeats, family, version, variant, epoch }) {
  const { per_task, hidden_worlds_per_task } = read('evals', run, 'eval_summary.json');
  assert.equal(hidden_worlds_per_task, 8);
  const counts = tasks.map(name => {
    const rows = per_task.filter(r => r.task_name === name);
    assert.equal(rows.length, repeats);
    return rows.reduce((n, r) => n + r.hidden_eval_sr * 8, 0);
  });
  return { run, finished, family, version, variant, epoch, repeats, counts };
}

const { episodes, tokens, whitecircle_live_episodes } = site.students.usage;
const evidence = {
  usage: names.map(usage),
  students: site.students.runs.map(student),
  manipulation: { tasks, runs: legacy.map(manipulation) },
  platforms: { episodes, tokens, whitecircle_live_episodes },
};
const transcripts = site.episodes.map(transcript);
assert.equal(transcripts.length, 4);
assert.equal(evidence.students.length, 13);
assert.equal(legacy.length, 35);
for (const [name, dataset, dir] of [['evidence', evidence, space], ['transcripts', transcripts, media]]) {
  const content = name === 'evidence'
    ? JSON.stringify(dataset, null, 2).replace(/\[[\d\s.,]+\]/g, array => JSON.stringify(JSON.parse(array)))
    : JSON.stringify(dataset);
  assert.doesNotMatch(content, /https?:\/\/|\/home\/|\/data\/|base_url|session_id|api_key|reasoning_content|hf_[a-z0-9]{20,}/i);
  writeFileSync(join(dir, name + '.js'), 'const ' + name + ' = ' + content + ';\n');
}

// The repaired controller reaches the target within four seconds. Keep the original playback speed.
const repair = 'debug_attempt1_vs_attempt2';
const video = join(media, repair + '.mp4');
execFileSync('ffmpeg', ['-v', 'error', '-y', '-i', join(source, 'media', repair + '.mp4'),
  '-t', '4', '-an', '-c:v', 'libx264', '-threads', '6', '-crf', '15', '-pix_fmt', 'yuv420p',
  '-movflags', '+faststart', video]);
execFileSync('ffmpeg', ['-v', 'error', '-y', '-ss', '3.9', '-i', video,
  '-frames:v', '1', '-q:v', '4', join(media, repair + '.jpg')]);

for (const clip of [
  'hero_base_vs_trained',
  'reel_heldout_grid', 'student_double_poke_teacher_vs_student', 'student_center_drop_base_vs_rft_wc',
]) {
  for (const ext of ['mp4', 'jpg']) {
    const file = clip + '.' + ext;
    copyFileSync(join(source, 'media', file), join(media, file));
  }
}
