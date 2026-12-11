'use strict';

// Captions refer to specific edits in the archived policies. The displayed lines come from the calls.
const policyEdits = {
  repair: [
    ['Aim for the closest waypoint', 'The first controller picks the nearest point on every step. It has no memory of which points it has already reached.', 'idx = int(np.argmin(dists))'],
    ['Remember the next waypoint', 'The repair stores a waypoint index. Once the ball gets within 40 mm, the controller advances to the next point.', 'self.wp_idx += 1'],
  ],
  push: [
    ['Steer against the motion', 'The controller uses position to aim for the center and velocity to slow the ball as it approaches.', 'pitch_des ='],
  ],
  timing: [
    ['Read the waypoint index', 'The first policy looks for an index in the observation. If it is missing, the policy starts at waypoint zero.', 'wp_idx = int(obs.get'],
    ['Push harder', 'The second policy raises the gains and allows a larger change in tray angle per step.', 'self.kp = 6.0'],
    ['Keep track of the route', 'The policy now stores its own waypoint index and increases the gains again.', 'self.wp_idx = 0'],
    ['Soften the corrections', 'The next edit reduces the gains and limits the change in tray angle to 0.14 radians per step.', 'self.kp = 2.5'],
    ['Make one last adjustment', 'The agent raises the gains again. It has used all ten turns, so the grader tests this version without another development run.', 'self.kp = 6.0'],
  ],
  base: [
    ['Convert the goal coordinates', 'The controller passes a two-coordinate target to a function that expects a three-coordinate position.', 'goal_target_world = np.asarray'],
    ['Add the missing coordinate', 'The revision fills a three-coordinate vector with the two target coordinates. The next test can run.', 'goal_target_world[:2] ='],
    ['Add waypoint tracking', 'The controller now follows intermediate waypoints before aiming for the goal.', 'self.wp_idx += 1'],
    ['Try the waypoint route again', 'The fourth policy still switches targets when the ball gets close to a waypoint.', 'if np.linalg.norm(err) < self.wp_threshold'],
    ['Return to direct steering', 'The last version aims at the goal. With no turns left, the grader tests it automatically.', 'err = ball_local[:2] - goal_local'],
  ],
};

function guideStep(episode, index) {
  const step = episode.calls[index];
  const maze = episode.scenario === 'unseen_l_maze';
  if (!step) {
    const passed = episode.worlds.filter(w => w.passed).length;
    const outcome = episode.latency.violations
      ? 'The slowest step took ' + episode.latency.max_ms + ' ms, over the 5 ms limit. The speed check also failed.'
      : passed ? 'The controller met the task, timing and physics checks on every hidden seed.'
        : 'The ball left the tray in every hidden world.';
    return { title: 'Hidden evaluation · ' + passed + '/' + episode.worlds.length + ' passed', detail: outcome };
  }
  const result = JSON.parse(step.result);
  switch (step.call.function.name) {
    case 'inspect_task':
      return {
        title: maze ? 'Find a route around two walls' : 'Keep the ball on the tray',
        detail: maze ? 'The ball starts near one end of the tray. Four waypoints lead through the gaps to the target pocket.'
          : 'Catch the moving ball near the edge, recover from two pushes and bring it back to the center.',
        task: result,
      };
    case 'write_policy': {
      const story = !maze ? 'push' : episode.run.endsWith('_base') ? 'base' : episode.automatic ? 'timing' : 'repair';
      const attempt = episode.calls.slice(0, index).filter(s => s.call.function.name === 'write_policy').length;
      const [title, detail, match] = policyEdits[story][attempt];
      const lines = JSON.parse(step.call.function.arguments).code.split('\n');
      const focus = lines.findIndex(line => line.includes(match));
      return { title, detail, lines, focus, attempt: attempt + 1 };
    }
    case 'run_rollouts': {
      const rows = result.per_world_metrics;
      const passed = rows.filter(w => w.passed).length;
      const errors = rows.map(w => Number((w.xy_err_m * 1000).toFixed(1)));
      let detail;
      if (result.failure_traces?.[0]?.reasons?.some(reason => reason.startsWith('RUNTIME_ERROR'))) {
        detail = 'The first step raises a shape error. The code tried to combine two coordinates with three.';
      } else if (rows.every(w => w.failure_reason?.startsWith('BALL_DROPPED_OFF_TRAY'))) {
        detail = 'The ball fell off the tray in all four tests.';
      } else if (passed && errors.every(n => n === 0)) {
        detail = 'The ball finishes at the center in all four tests.';
      } else if (new Set(errors).size === 1) {
        detail = passed ? 'All four runs finish within ' + errors[0] + ' mm of the target.'
          : 'The ball stalls ' + errors[0] + ' mm from the goal in every test. The allowed error is 40 mm.';
      } else {
        detail = 'The closest finish is ' + Math.min(...errors) + ' mm from the target. The limit is 40 mm.';
      }
      return { title: 'Development tests · ' + passed + '/' + rows.length + ' passed', detail, rows };
    }
    case 'submit':
      return { title: 'Submit the tested controller', detail: 'The agent hands over the policy that passed all four development tests. The grader now runs it on eight new seeds.' };
  }
}

if (typeof module !== 'undefined') module.exports = { guideStep };

// Rotate the task's tray coordinates for the landscape diagram. This is the requested route.
function taskDiagram(task) {
  const { tray, ball, obstacle_wall_1, obstacle_wall_2 } = task.sample_scene_objects;
  const { waypoints = [], target_xy, target_radius_m } = task.sample_goal;
  const [h, w] = tray.half_extents.map(v => v * 1000);
  const xy = ([x, y]) => [w - y * 1000, h + x * 1000];
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 ' + 2*w + ' ' + 2*h);
  svg.setAttribute('aria-hidden', 'true');
  function draw(tag, props) {
    const part = document.createElementNS(svg.namespaceURI, tag);
    for (const [key, value] of Object.entries(props)) part.setAttribute(key, value);
    svg.append(part);
  }
  for (const wall of [obstacle_wall_1, obstacle_wall_2].filter(Boolean)) {
    const [x, y] = xy(wall.local_xy);
    const [dy, dx] = wall.size.map(v => v * 1000);
    draw('rect', { x: x-dx, y: y-dy, width: 2*dx, height: 2*dy, rx: 4, fill: '#c6c9cd' });
  }
  const [cx, cy] = xy(target_xy);
  draw('circle', { cx, cy, r: 1000*target_radius_m, stroke: '#8ce99a', fill: '#193728', 'stroke-width': 3 });
  const route = [ball.sample_local_xy, ...waypoints, target_xy].map(xy);
  draw('polyline', { points: route.join(' '), pathLength: 1, stroke: '#ff8845', 'stroke-width': 3 });
  for (const [x, y] of route.slice(1, -1)) draw('circle', { cx: x, cy: y, r: 6, fill: '#ffb68d' });
  draw('circle', { cx: route[0][0], cy: route[0][1], r: ball.radius_m*1000, fill: '#ff8845' });
  return svg;
}
