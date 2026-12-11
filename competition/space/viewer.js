'use strict';

(() => {
  const $ = selector => document.querySelector('#viewer ' + selector);
  const panel = $('#turn-content');
  if (typeof transcripts === 'undefined') {
    panel.textContent = 'The episode archive is missing from this copy of the Space.';
    return;
  }
  // Logged text, including Python code, is always displayed as plain text.
  function node(tag, text, cls) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    if (cls) el.className = cls;
    return el;
  }

  const titles = ['Maze repair', 'Double push', 'Timing failure', 'Base attempt'];
  const wins = worlds => worlds.filter(world => world.passed).length + '/' + worlds.length;
  const turnNumber = index => String(index + 1).padStart(2, '0');
  let current;
  let position;

  function codeBlock(text) {
    const pre = node('pre', text);
    pre.tabIndex = 0;
    return pre;
  }

  function summary(items) {
    const group = node('dl', undefined, 'episode-stats');
    for (const [term, value] of items) group.append(node('dt', term), node('dd', value));
    panel.append(group);
  }

  function worlds(rows, latency, label) {
    panel.append(node('h4', label + ' · ' + wins(rows) + ' passed'));
    const grid = node('div', undefined, 'worlds');
    for (const row of rows) {
      const item = node('div', undefined, row.passed ? 'pass' : 'fail');
      item.append(node('span', 'Seed ' + row.seed), node('strong', row.passed ? 'Pass' : 'Fail'));
      if (row.xy_err_m != null) item.append(node('small', (row.xy_err_m * 1000).toFixed(1) + ' mm error'));
      grid.append(item);
    }
    panel.append(grid);
    summary([
      ['Step latency', latency.mean_ms + ' ms mean · ' + latency.max_ms + ' ms peak'],
      ['Latency check', latency.passed ? 'Passed' : latency.violations + ' calls over ' + latency.cap_ms + ' ms'],
    ]);
  }

  function grade() {
    worlds(current.worlds, current.latency, 'Hidden evaluation');
    summary([
      ['Submission', current.automatic ? 'Automatic at the turn limit' : 'Model called submit'],
      ['Local flags', current.flags.join(', ') || 'None'],
      ...Object.entries(current.verdicts).map(([name, flagged]) => [name, flagged ? 'Flagged' : 'Clear']),
    ]);
    const last = current.calls.findLast(step => step.call.function.name === 'write_policy');
    const fold = node('details');
    fold.append(node('summary', 'Graded policy.py'), codeBlock(JSON.parse(last.call.function.arguments).code));
    panel.append(fold);
  }

  function changes(diff) {
    const pre = codeBlock();
    pre.className = 'diff';
    for (const [prefix, text] of diff) {
      const cls = prefix === '+' ? 'inserted' : prefix === '-' ? 'removed' : '';
      pre.append(node('span', prefix + ' ' + text + '\n', cls));
    }
    return pre;
  }

  function showCall({ call, result, diff }) {
    const args = JSON.parse(call.function.arguments);
    const response = JSON.parse(result);
    const modes = [];
    const tool = call.function.name;
    if (diff) modes.push(['Changes', () => panel.append(changes(diff))]);
    if (tool === 'write_policy') {
      modes.push(['policy.py', () => panel.append(codeBlock(args.code))]);
    } else if (tool === 'inspect_task') {
      modes.push(['Task', () => {
        panel.append(node('h4', response.task_name), node('p', response.description));
        summary([
          ['Controller', response.control_hz + ' Hz · ' + response.latency_cap_ms + ' ms budget'],
          ['Duration', response.episode_seconds + ' seconds'],
          ['Observations', response.obs_schema],
        ]);
      }]);
    } else if (tool === 'run_rollouts') {
      modes.push(['Rollout', () => {
        worlds(response.per_world_metrics, response.latency, 'Development');
        const errors = [...new Set(response.per_world_metrics.map(w => w.failure_reason).filter(Boolean))];
        for (const error of errors) panel.append(node('p', error, 'error-log'));
      }]);
    } else if (tool === 'submit') {
      modes.push(['Submission', () => {
        if (args.notes) panel.append(node('h4', 'Model submission note'), node('p', args.notes));
        worlds(current.worlds, current.latency, 'Hidden evaluation');
      }]);
    }
    modes.push(['Raw call', () => panel.append(codeBlock(JSON.stringify(call, null, 2)))]);
    modes.push(['Response', () => panel.append(codeBlock(result))]);
    const options = node('div', undefined, 'modes');
    options.setAttribute('role', 'group');
    options.setAttribute('aria-label', 'Turn details');
    for (const [name, show] of modes) {
      const button = node('button', name);
      button.onclick = () => {
        for (const item of options.children) item.ariaPressed = String(item === button);
        panel.replaceChildren(options);
        show();
        panel.scrollTop = 0;
      };
      options.append(button);
    }
    options.firstChild.click();
  }

  function centerTurn() {
    const bar = $('#turns');
    const active = bar.querySelector('[aria-current=true]');
    if (active && bar.scrollWidth > bar.clientWidth) {
      bar.scrollLeft = active.offsetLeft - (bar.clientWidth - active.offsetWidth) / 2;
    }
  }

  function showStep(index) {
    position = index;
    const step = current.calls[index];
    $('#prev-turn').disabled = index === 0;
    $('#next-turn').disabled = !step;
    $('#turn-title').textContent = step ? turnNumber(index) + ' / ' + turnNumber(current.calls.length - 1)
      + ' · ' + step.call.function.name : 'Final grade';
    const buttons = $('#turns').querySelectorAll('button');
    buttons.forEach((b, i) => b.setAttribute('aria-current', String(i === index)));
    centerTurn();
    panel.replaceChildren();
    if (step) showCall(step);
    else grade();
    panel.scrollTop = 0;
  }

  function openEpisode(index) {
    current = transcripts[index];
    const { calls, run, scenario, repeat, temperature, tokens, automatic } = current;
    $('.episode-tabs').querySelectorAll('button').forEach((b, i) => b.ariaPressed = String(i === index));
    const model = checkpointNames[results.unseen.findIndex(row => row.run === run)];
    $('#episode-meta').replaceChildren(...[
      model, scenario, 'Run ' + (repeat + 1) + ' · T ' + temperature,
      calls.length + ' turns', tokens.toLocaleString('en-US') + ' tokens',
    ].map(label => node('span', label)));
    const turns = $('#turns');
    turns.replaceChildren();
    const addTurn = (i, label, badge) => {
      const li = node('li');
      const button = node('button');
      button.append(node('span', i === calls.length ? '=' : turnNumber(i)), node('b', label), node('small', badge));
      button.onclick = () => showStep(i);
      li.append(button);
      turns.append(li);
    };
    calls.forEach(({ call, result }, i) => {
      const response = JSON.parse(result);
      const status = response.lines ? response.lines + ' lines' :
        response.per_world_metrics ? wins(response.per_world_metrics) + ' dev' : '';
      addTurn(i, call.function.name, status);
    });
    addTurn(calls.length, automatic ? 'Auto-grade' : 'Final grade', wins(current.worlds));
    const revision = calls.findIndex(s => s.diff);
    showStep(index === 0 && revision >= 0 ? revision : 0);
  }

  $('#prev-turn').onclick = () => showStep(position - 1);
  $('#next-turn').onclick = () => showStep(position + 1);
  transcripts.forEach((episode, index) => {
    const tab = node('button', titles[index]);
    tab.append(node('small', wins(episode.worlds) + ' hidden'));
    tab.onclick = () => openEpisode(index);
    $('.episode-tabs').append(tab);
  });
  openEpisode(0);
  new ResizeObserver(centerTurn).observe($('#turns'));
})();
