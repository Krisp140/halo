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
  const playButton = $('#play-episode');
  const progress = $('#episode-progress');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const speeds = [2, 0.5, 1, 1.5];
  let speed = 0;
  let visible = false;
  let requested = false;
  let timer;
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

  function worldGrid(rows) {
    const grid = node('div', undefined, 'worlds');
    for (const [index, row] of rows.entries()) {
      const item = node('div', undefined, row.passed ? 'pass' : 'fail');
      item.style.setProperty('--index', index);
      const seed = node('span');
      seed.append(node('span', 'Seed ', 'seed-label'), String(row.seed));
      item.append(seed, node('strong', row.passed ? 'Pass' : 'Fail'));
      if (row.xy_err_m != null) item.append(node('small', (row.xy_err_m * 1000).toFixed(1) + ' mm error'));
      grid.append(item);
    }
    return grid;
  }

  function worlds(rows, latency, label) {
    panel.append(node('h4', label + ' · ' + wins(rows) + ' passed'), worldGrid(rows));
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

  function showGuide() {
    const guide = guideStep(current, position);
    const content = node('div', undefined, 'guide');
    const copy = node('div');
    copy.append(node('h4', guide.title), node('p', guide.detail));
    content.append(copy);
    if (guide.task) {
      content.classList.add('task-guide');
      const { control_hz, latency_cap_ms } = guide.task;
      copy.append(node('span', control_hz + ' Hz controller · ' + latency_cap_ms + ' ms per step', 'guide-label'));
      const diagram = node('div', undefined, 'diagram');
      diagram.append(taskDiagram(guide.task), node('small', 'Task layout · Planned route'));
      content.append(diagram);
    } else if (guide.lines) {
      const excerpt = node('div', undefined, 'excerpt');
      excerpt.append(node('div', 'policy.py · Draft ' + guide.attempt, 'guide-label'));
      const start = Math.max(0, guide.focus - 1);
      const lines = guide.lines.slice(start, guide.focus + 2);
      const indent = Math.min(...lines.filter(line => line.trim()).map(line => line.search(/\S/)));
      lines.forEach((line, i) => {
        const row = node('div', undefined, i + start === guide.focus ? 'focus-line' : '');
        row.style.setProperty('--index', i);
        row.append(node('span', String(i + start + 1)), node('code', line.slice(indent)));
        excerpt.append(row);
      });
      content.append(excerpt);
    } else if (guide.rows) {
      content.append(worldGrid(guide.rows));
    } else if (current.calls[position]) {
      const flow = node('div', undefined, 'handoff');
      const report = JSON.parse(current.calls[position - 1].result);
      flow.append(node('span', wins(report.per_world_metrics) + ' development'), node('span', '→'),
        node('span', current.worlds.length + ' hidden worlds'));
      content.append(flow);
    } else {
      content.append(worldGrid(current.worlds));
    }
    panel.append(content);
  }

  function showCall(step) {
    const modes = [['Guide', showGuide]];
    if (step) {
      addToolModes(step, modes);
    } else {
      modes.push(['Full grade', grade]);
    }
    const options = node('div', undefined, 'modes');
    options.setAttribute('role', 'group');
    options.setAttribute('aria-label', 'Turn details');
    function select(button, show) {
      for (const item of options.children) item.ariaPressed = String(item === button);
      panel.replaceChildren(options);
      show();
      panel.scrollTop = 0;
    }
    for (const [name, show] of modes) {
      const button = node('button', name);
      button.onclick = () => {
        pause();
        select(button, show);
      };
      options.append(button);
    }
    select(options.firstChild, showGuide);
  }

  function addToolModes({ call, result, diff }, modes) {
    const args = JSON.parse(call.function.arguments);
    const response = JSON.parse(result);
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
  }

  function centerTurn() {
    const bar = $('#turns');
    const active = bar.querySelector('[aria-current=true]');
    if (active && bar.scrollWidth > bar.clientWidth) {
      bar.scrollLeft = active.offsetLeft - (bar.clientWidth - active.offsetWidth) / 2;
    }
  }

  function syncPlayback() {
    const ended = position === current.calls.length;
    const running = !ended && requested && visible && !document.hidden;
    playButton.querySelector('use').setAttribute('href', ended ? '#restart' : running ? '#pause' : '#play');
    playButton.querySelector('span').textContent = ended ? 'Replay' : running ? 'Pause' : 'Play';
    panel.classList.toggle('running', running);
    if (ended) return;
    timer.playbackRate = speeds[speed];
    for (const animation of panel.getAnimations({ subtree: true })) animation.playbackRate = speeds[speed];
    if (running) timer.play();
    else timer.pause();
  }

  function pause() {
    requested = false;
    syncPlayback();
  }

  function showStep(index, manual = false) {
    if (manual) requested = false;
    timer?.cancel();
    position = index;
    const step = current.calls[index];
    $('#prev-turn').disabled = index === 0;
    $('#next-turn').disabled = !step;
    $('#turn-title').textContent = step ? turnNumber(index) + ' / ' + turnNumber(current.calls.length - 1)
      + ' · ' + step.call.function.name : 'Final grade';
    const buttons = $('#turns').querySelectorAll('button');
    buttons.forEach((b, i) => {
      b.setAttribute('aria-current', String(i === index));
      b.classList.toggle('completed', i < index);
      progress.children[i].classList.toggle('complete', i < index || !step);
    });
    centerTurn();
    showCall(step);
    if (step) {
      const durations = { inspect_task: 5500, write_policy: 7000, run_rollouts: 5500, submit: 4500 };
      timer = progress.children[index].firstChild.animate(
        [{ transform: 'scaleX(0)' }, { transform: 'scaleX(1)' }],
        { duration: durations[step.call.function.name], fill: 'forwards' },
      );
      timer.onfinish = event => {
        if (event.target === timer && requested) showStep(index + 1);
      };
    }
    syncPlayback();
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
    progress.replaceChildren();
    const addTurn = (i, label, badge) => {
      const li = node('li');
      const button = node('button');
      button.append(node('span', i === calls.length ? '=' : turnNumber(i)), node('b', label), node('small', badge));
      button.onclick = () => showStep(i, true);
      li.append(button);
      turns.append(li);
      const segment = node('span');
      segment.append(node('i'));
      progress.append(segment);
    };
    calls.forEach(({ call, result }, i) => {
      const response = JSON.parse(result);
      const status = response.lines ? response.lines + ' lines' :
        response.per_world_metrics ? wins(response.per_world_metrics) + ' dev' : '';
      addTurn(i, call.function.name, status);
    });
    addTurn(calls.length, automatic ? 'Auto-grade' : 'Final grade', wins(current.worlds));
    requested = !motion.matches;
    showStep(0);
  }

  $('#prev-turn').onclick = () => showStep(position - 1, true);
  $('#next-turn').onclick = () => showStep(position + 1, true);
  playButton.onclick = () => {
    if (requested && visible && position < current.calls.length) return pause();
    if (!visible) $('.turn-panel').scrollIntoView({ block: 'center' });
    requested = true;
    if (position === current.calls.length) showStep(0);
    else if (!panel.querySelector('.guide')) showStep(position);
    else syncPlayback();
  };
  $('#episode-speed').onclick = event => {
    speed = (speed + 1) % speeds.length;
    event.currentTarget.textContent = speeds[speed] + '×';
    event.currentTarget.setAttribute('aria-label', 'Replay speed, ' + speeds[speed] + ' times');
    syncPlayback();
  };
  transcripts.forEach((episode, index) => {
    const tab = node('button', titles[index]);
    tab.append(node('small', wins(episode.worlds) + ' hidden'));
    tab.onclick = () => openEpisode(index);
    $('.episode-tabs').append(tab);
  });
  openEpisode(0);
  document.querySelector('#debug_attempt1_vs_attempt2 a').onclick = () => openEpisode(0);
  new ResizeObserver(centerTurn).observe($('#turns'));
  new IntersectionObserver(([entry]) => {
    visible = entry.intersectionRatio >= 0.5;
    syncPlayback();
  }, { threshold: 0.5 }).observe($('.turn-panel'));
  document.addEventListener('visibilitychange', syncPlayback);
  motion.addEventListener('change', pause);
})();
