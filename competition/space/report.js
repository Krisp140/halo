'use strict';

function trainingProgression(scores, total) {
  const stages = [
    { name: 'Base Nemotron' },
    { name: 'Frozen-Mamba SFT', parent: 0 },
    { name: 'Unguarded RFT', parent: 1 },
    { name: 'Guarded RFT + WC', parent: 1 },
  ];
  const highest = Math.max(...scores);
  return stages.map(({ name, parent }, i) => {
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
  const sum = values => values.reduce((a, b) => a + b, 0);
  const percent = (v, n) => (100 * v / n).toLocaleString('en-US', {
    minimumFractionDigits: 1, maximumFractionDigits: 1, roundingMode: 'halfEven',
  }) + '%';
  let metric = 'guarded';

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
      return '<div class="checkpoint' + (best ? ' leading' : '') + '">' +
        '<div class="stage-name">' + name + rank + '</div>' +
        '<div class="score"><strong>' + percent(scores[i], total) + '</strong>' +
        '<span class="count">' + scores[i] + '/' + total + '</span></div>' + delta + '</div>';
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
    $('#table-label').textContent = metrics[metric][1];
    $('#breakdown tbody').innerHTML = tasks.map(key => {
      const cells = data.map(model => count(model.tasks[key]));
      return '<tr><th scope="row">' + labels[key] + '</th>' +
        cells.map(n => '<td>' + n + '/' + size + '</td>').join('') + '</tr>';
    }).join('');
    $('#spread').textContent = best
      ? 'Each task uses the selected attempt’s hidden worlds. Selections can differ across models.'
      : 'RFT + WC success at temperatures 0.4, 0.6 and 0.8 was ' +
        temperatures.map((_, i) => percent(sum(tasks.map(key => data[3].tasks[key][metric][i])),
          tasks.length * worldsPerAttempt)).join(' / ') + '.';
  }

  function download(name, text, type) {
    const url = URL.createObjectURL(new Blob([text], { type }));
    const link = document.createElement('a');
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }

  $('#json').onclick = () => download('robot-dev-results.json', JSON.stringify(results, null, 2), 'application/json');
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
  split.onchange = render;
  buttons.forEach(button => button.onclick = () => {
    metric = button.dataset.metric;
    render();
  });
  render();
}

if (typeof module !== 'undefined') module.exports = { trainingProgression };
else initReport();
