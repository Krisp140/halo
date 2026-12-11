'use strict';

const checkpointNames = ['Base Nemotron', 'Frozen-Mamba SFT', 'Unguarded RFT', 'Guarded RFT + WC'];

function trainingProgression(scores, total) {
  const parents = [undefined, 0, 1, 1];
  const highest = Math.max(...scores);
  return checkpointNames.map((name, i) => {
    const parent = parents[i];
    const change = parent === undefined ? null : scores[i] - scores[parent];
    const points = change === null ? '' : (100 * change / total).toLocaleString('en-US', {
      minimumFractionDigits: 1, maximumFractionDigits: 1, signDisplay: 'exceptZero',
    }) + ' pp';
    const reference = parent === undefined ? '' : parent === 0 ? 'base' : 'SFT';
    return { name, change, points, reference, best: scores[i] === highest };
  });
}

function initReport() {
  const $ = selector => document.querySelector(selector);
  const metrics = {
    guarded: ['Guarded pass@1', 'Success after physics, timing and integrity checks.'],
    strict: ['Strict pass@1', 'Success after physics and timing checks, before the integrity audit.'],
    best: ['Guarded best of 3', 'One controller per task, chosen on shared development worlds.'],
  };
  const labels = {
    unseen_l_maze: 'L-maze',
    unseen_double_poke_edge_save: 'Double push at the edge',
    unseen_moving_bullseye_track: 'Moving target',
    unseen_asymmetric_mass_low_mu: 'Uneven mass, low friction',
    unseen_narrow_gate_slalom: 'Narrow gate slalom',
    unseen_high_speed_catch_park: 'High-speed catch and park',
    center_drop_stabilize: 'Center drop',
    edge_save_recovery: 'Edge recovery',
    offset_target_park: 'Off-center target',
    live_poke_recovery: 'Push recovery',
    mass_friction_dr_balance: 'Variable mass and friction',
    two_point_shuttle: 'Two-point shuttle',
    tilted_start_recovery: 'Tilted start',
    low_friction_ice_tray: 'Slippery tray',
    center_post_avoid: 'Center post',
    single_wall_maze: 'Single-wall maze',
    circle_orbit_track: 'Circular orbit',
    dual_ball_balance: 'Two-ball balance',
  };
  const split = $('#split');
  const { temperatures, worldsPerAttempt } = results.protocol;
  const buttons = document.querySelectorAll('[data-metric]');
  const units = document.querySelectorAll('[data-unit]');
  const sum = values => values.reduce((a, b) => a + b, 0);
  const percent = (v, n) => (100 * v / n).toLocaleString('en-US', {
    minimumFractionDigits: 1, maximumFractionDigits: 1, roundingMode: 'halfEven',
  }) + '%';
  let metric = 'guarded';
  let unit = 'counts';

  function aggregate(model, key) {
    return sum(Object.values(model.tasks).flatMap(task => task[key]));
  }

  const unseenTotal = Object.keys(results.unseen[0].tasks).length * worldsPerAttempt * temperatures.length;
  $('#base-score').textContent = percent(aggregate(results.unseen[0], 'guarded'), unseenTotal);
  $('#guarded-score').textContent = percent(aggregate(results.unseen[3], 'guarded'), unseenTotal);

  function renderProgression(scores, total) {
    const stages = trainingProgression(scores, total);
    const [, sft, unguarded, guarded] = stages;
    const passes = n => Math.abs(n) + (Math.abs(n) === 1 ? ' pass' : ' passes');
    const compare = n => n === 0 ? 'kept the same score' : (n < 0 ? 'lost ' : 'added ') + passes(n);
    $('#metric-name').textContent = metrics[metric][0] + ' · Training progression';
    $('#headline').textContent = 'SFT ' + compare(sft.change);
    $('#explanation').textContent = 'Both rejection fine-tuning (RFT) runs started from the same supervised checkpoint. '
      + 'Unguarded RFT ' + compare(unguarded.change) + '. Guarded RFT with White Circle (WC) '
      + compare(guarded.change) + '.';
    $('#checkpoints').innerHTML = stages.map(({ name, change, points, reference, best }, i) => {
      const delta = change === null ? '' :
        '<span class="delta" data-direction="' + Math.sign(change) + '">' + points +
        ' vs ' + reference + '</span>';
      const rank = best ? '<span class="winner" title="Highest score of these four checkpoints">#1</span>' : '';
      const secondary = i === 1 && metric === 'guarded'
        ? '<span class="strict-score">' + percent(aggregate(results[split.value][1], 'strict'), total) + ' strict</span>'
        : '';
      return '<div class="checkpoint' + (best ? ' leading' : '') + '">' +
        '<div class="stage-name">' + name + rank + '</div>' +
        '<div class="score"><strong>' + percent(scores[i], total) + '</strong>' +
        '<span class="count">' + scores[i] + '/' + total + '</span></div>' +
        '<div class="changes">' + delta + secondary + '</div></div>';
    }).join('');
  }

  function render() {
    const data = results[split.value];
    const tasks = Object.keys(data[0].tasks);
    const best = metric === 'best';
    const count = task => best ? task.guarded[task.selected] : sum(task[metric]);
    const size = worldsPerAttempt * (best ? 1 : temperatures.length);
    const total = tasks.length * size;
    const scores = data.map(model => sum(tasks.map(key => count(model.tasks[key]))));
    buttons.forEach(button => button.ariaPressed = String(button.dataset.metric === metric));
    renderProgression(scores, total);
    const tag = split.value === 'unseen' ? 'unseen tasks' : 'training tasks';
    $('#sample').textContent = tasks.length + ' ' + tag + (best ? ' × 1 selection' : ' × 3 attempts') +
      ' × 8 hidden worlds per checkpoint';
    $('#task-count').textContent = tasks.length;
    $('#heat-label').textContent = 'Figure 3 · ' + metrics[metric][0] + ' · ' + tag;
    units.forEach(button => button.ariaPressed = String(button.dataset.unit === unit));
    $('#table-label').textContent = metrics[metric][1];
    $('#cell-info').textContent = 'Select a cell to see the three attempts on that task.';
    $('#breakdown tbody').innerHTML = tasks.map(key => {
      const cells = data.map((model, i) => {
        const n = count(model.tasks[key]);
        const value = unit === 'rates' ? percent(n, size) : n + '/' + size;
        return '<td style="--heat:' + n / size + '"><button aria-pressed="false" data-task="' + key +
          '" data-index="' + i + '" aria-label="' + labels[key] + ', ' + checkpointNames[i] + ', ' + value +
          '">' + value + '</button></td>';
      });
      return '<tr><th scope="row">' + labels[key] + '</th>' +
        cells.join('') + '</tr>';
    }).join('');
    $('#spread').textContent = best
      ? 'Each task uses the selected attempt’s hidden worlds. Selections can differ across models.'
      : 'RFT + WC success at temperatures 0.4, 0.6 and 0.8 was ' +
        temperatures.map((_, i) => percent(sum(tasks.map(key => data[3].tasks[key][metric][i])),
          tasks.length * worldsPerAttempt)).join(' / ') + '.';
  }

  $('#breakdown').onclick = event => {
    const button = event.target.closest('[data-task]');
    if (!button) return;
    $('#breakdown [aria-pressed=true]')?.setAttribute('aria-pressed', 'false');
    button.ariaPressed = 'true';
    const { task, index } = button.dataset;
    const row = results[split.value][index].tasks[task];
    const scores = metric === 'strict' ? row.strict : row.guarded;
    const trace = scores.map((n, i) => 'T ' + temperatures[i] + ' · ' + n + '/' + worldsPerAttempt +
      (metric === 'best' && row.selected === i ? ' (selected)' : ''));
    $('#cell-info').textContent = [labels[task], checkpointNames[index], ...trace].join('   /   ');
  };
  units.forEach(button => button.onclick = () => {
    unit = button.dataset.unit;
    render();
  });

  function download(name, text, type) {
    const url = URL.createObjectURL(new Blob([text], { type }));
    const link = document.createElement('a');
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }

  $('#json').onclick = () => download('robot-dev-results.json', JSON.stringify({ ...results, ...evidence }, null, 2), 'application/json');
  $('#csv').onclick = () => {
    const rows = ['split,run,checkpoint,task,attempt,temperature,worlds,strict,guarded,selected_on_dev'];
    for (const group of ['unseen', 'familiar']) {
      for (const model of results[group]) {
        for (const [key, task] of Object.entries(model.tasks)) {
          task.strict.forEach((wins, i) => rows.push([group, model.run, model.model, key, i + 1,
            temperatures[i], worldsPerAttempt, wins, task.guarded[i], task.selected === i].join(',')));
        }
      }
    }
    download('tray-ball-trials.csv', rows.join('\n') + '\n', 'text/csv');
  };
  $('#copy-button').onclick = async () => {
    const label = $('#copy-button span');
    try {
      await navigator.clipboard.writeText($('#command').textContent);
      label.textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents($('#command'));
      getSelection().removeAllRanges();
      getSelection().addRange(range);
      label.textContent = 'Text selected';
    }
    setTimeout(() => label.textContent = 'Copy', 2000);
  };
  const conditions = {
    slick_nominal: 'Slippery surface',
    wood_rail_high_drag: 'High drag',
    heavy_dr: 'Wider randomization',
  };
  $('#delays').innerHTML = Object.entries(conditions).map(([key, name]) =>
    '<tr><th scope="row">' + name + '</th>' + [60, 80, 100].map(delay => {
      const [, passes, worlds] = results.sweep.find(row => row[0] === key + '_' + delay + 'ms');
      return '<td>' + passes + '/' + worlds + '</td>';
    }).join('') + '</tr>').join('');

  const format = value => value.toLocaleString('en-US');
  function tableRow(label, values) {
    return '<tr><th scope="row">' + label + '</th>' + values.map(v => '<td>' + v + '</td>').join('') + '</tr>';
  }
  $('#usage-rows').innerHTML = evidence.usage.map((row, i) => tableRow(checkpointNames[i], [
    row.mean_turns.toFixed(1), format(row.mean_tokens), format(row.mean_completion_tokens),
    row.mean_policy_lines, row.auto_submitted + '/' + row.episodes,
  ])).join('');

  const students = [
    'Push recovery', 'Double push', 'Center drop', 'Center drop', 'Center drop',
    'Rig push v1', 'Rig push v2', 'Rig push v3', 'Rig push v4', 'Rig push v5',
    'Circular orbit', 'Maze v1', 'Maze v2',
  ];
  const teachers = new Map(results.unseen.map((row, i) => [row.model, checkpointNames[i]]));
  teachers.set('edited', 'Guarded RFT + WC (edited)');
  $('#student-rows').innerHTML = evidence.students.map((row, i) => tableRow(students[i], [
    teachers.get(row.teacher), row.hz + ' Hz', row.kept + '/' + row.attempted,
    row.randomized + '/24', row.nominal + '/24', row.ms.toFixed(3) + ' ms', row.stage === 'bc' ? 'BC' : 'DAgger',
  ])).join('');

  for (const repeats of [3, 1]) {
    const n = worldsPerAttempt * repeats;
    const body = $('#legacy').createTBody();
    const rows = evidence.manipulation.runs.filter(row => row.repeats === repeats);
    body.innerHTML = '<tr class="group"><th colspan="8">' + (repeats === 3 ? 'Final evaluations' : 'Single runs') +
      ' · ' + n + ' worlds per task</th></tr>' + rows.map(row => {
        const model = row.family === 'frontier' ? 'Kimi K3.1 Pro' : row.family.toUpperCase();
        const name = [model, row.version, row.variant === 'wc' ? 'WC' : row.variant,
          row.epoch && 'epoch ' + row.epoch].filter(Boolean).join(' ');
        const heat = (wins, total) => '<td style="--heat:' + wins / total + '">' + wins + '/' + total + '</td>';
        return '<tr><th scope="row">' + name + '<small>' + row.finished + '</small></th>' +
          row.counts.map(v => heat(v, n)).join('') + heat(sum(row.counts), n * row.counts.length) + '</tr>';
      }).join('');
  }
  const platforms = evidence.platforms;
  for (const id of ['modal', 'nebius', 'openrouter']) {
    $('#' + id + '-count').textContent = format(platforms.episodes[id]) + ' episodes · ' +
      format(platforms.tokens[id]) + ' tokens';
  }
  $('#audit-count').textContent = format(platforms.whitecircle_live_episodes) + ' episodes with live verdicts';
  for (const table of document.querySelectorAll('.text-table')) {
    const headings = table.tHead.rows[0].cells;
    for (const cell of table.querySelectorAll('td[colspan="1"],td:not([colspan])')) {
      cell.dataset.heading = headings[cell.cellIndex].textContent;
    }
  }
  split.onchange = render;
  buttons.forEach(button => button.onclick = () => {
    metric = button.dataset.metric;
    render();
  });
  render();
}

if (typeof module !== 'undefined') module.exports = { trainingProgression };
else initReport();
