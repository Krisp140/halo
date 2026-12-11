'use strict';

(() => {
  const $ = selector => document.querySelector(selector);
  const names = ['Base Nemotron', 'SFT', 'RFT unguarded', 'RFT + WC'];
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

  function render() {
    const data = results[split.value];
    const tasks = Object.keys(data[0].tasks);
    const best = metric === 'best';
    const count = task => best ? task.guarded[task.selected] : sum(task[metric]);
    const size = worldsPerAttempt * (best ? 1 : temperatures.length);
    const total = tasks.length * size;
    const scores = data.map(model => sum(tasks.map(key => count(model.tasks[key]))));
    buttons.forEach(button => button.ariaPressed = String(button.dataset.metric === metric));
    $('#metric-name').textContent = metrics[metric][0] + ' · Base vs. RFT + WC';
    $('#base').textContent = percent(scores[0], total);
    $('#after').textContent = percent(scores[3], total);
    $('#explanation').textContent = '+' + ((scores[3] - scores[0]) * 100 / total).toFixed(1)
      + ' percentage points over the base model after supervised and rejection fine-tuning with White Circle checks.';
    $('#bars').innerHTML = scores.map((value, i) =>
      '<div role="listitem" class="bar-row"><span>' + names[i] + '</span>' +
      '<div class="track"><i style="width:' + (100 * value / total) + '%"></i></div>' +
      '<span class="count">' + value + '/' + total + '</span>' +
      '<strong>' + percent(value, total) + '</strong></div>'
    ).join('');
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
})();
