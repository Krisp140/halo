'use strict';

const trayTravel = 7.6;

// A damped swing along the tray. Start each nudge at the ball's current position.
function balancePose(time, from, direction) {
  const phase = Math.asin(from) + direction * 5.6 * time;
  const roll = Math.sin(phase) * Math.exp(-time);
  return {
    ball: trayTravel * roll,
    tilt: -26 * roll,
    shift: 5 * roll,
    dip: 3.3 * roll * roll,
  };
}

function animateMark() {
  const brand = document.querySelector('.brand');
  const grip = brand.querySelector('#grip');
  const arms = brand.querySelector('#arms');
  const tray = brand.querySelector('#tray');
  const ball = brand.querySelector('#ball');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let visible = false;
  let direction = -1;
  let frame, rest;

  function draw({ ball: x, tilt, shift, dip }) {
    grip.setAttribute('transform', 'translate(' + shift + ' 0)');
    arms.setAttribute('transform', 'rotate(' + tilt * 0.42 + ' 0 -2.5)');
    tray.setAttribute('transform', 'translate(0 ' + dip + ') rotate(' + tilt + ')');
    ball.setAttribute('cx', x);
  }

  function stop() {
    clearTimeout(rest);
    cancelAnimationFrame(frame);
  }

  function nudge() {
    if (!visible || document.hidden || motion.matches) return;
    stop();
    const from = Number(ball.getAttribute('cx')) / trayTravel;
    direction = Math.abs(from) > 0.1 ? -Math.sign(from) : -direction;
    const start = performance.now();
    function move(now) {
      const t = Math.max(0, now - start) / 1000;
      draw(balancePose(t, from, direction));
      if (t < 3.5) frame = requestAnimationFrame(move);
      else rest = setTimeout(nudge, 2000);
    }
    frame = requestAnimationFrame(move);
  }

  function sync() {
    stop();
    draw({ ball: 0.55, tilt: -12, shift: 0, dip: 0 });
    nudge();
  }

  brand.addEventListener('pointerenter', nudge);
  brand.addEventListener('focus', nudge);
  motion.addEventListener('change', sync);
  document.addEventListener('visibilitychange', sync);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  }).observe(brand);
}

if (typeof module !== 'undefined') module.exports = { balancePose };
else animateMark();
