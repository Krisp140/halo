'use strict';

(() => {
  const byId = id => document.getElementById(id);
  const video = byId('rig');
  const player = byId('player');
  const scrub = byId('scrub');
  const toggle = byId('toggle');
  const trace = byId('path');
  const speed = byId('speed');
  const full = byId('full');
  const tabs = document.querySelectorAll('[data-clip]');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const notes = {
    maze: 'Blue-tape maze · Selected run',
    balance: 'Balance after two pushes · Selected run',
    orbit: 'Counterclockwise orbit · Ball exits at the end',
  };
  const rates = [1, 1.5, 2, 0.5];
  let rate = 0;
  let clip = 'maze';
  let lastPoint = -1;
  let frame;

  function clock(seconds) {
    return Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0');
  }

  function drawTrace() {
    const path = clips[clip].path;
    const idx = Math.min(Math.floor(video.currentTime * 15), path.length - 1);
    if (idx === lastPoint) return;
    lastPoint = idx;
    const point = path[idx];
    const tracker = byId('tracker');
    tracker.setAttribute('visibility', point ? 'visible' : 'hidden');
    if (point) {
      tracker.setAttribute('cx', point[0]);
      tracker.setAttribute('cy', point[1]);
    }
    const start = clip === 'maze' ? 0 : Math.max(0, idx - 75);
    let d = '';
    for (let i = start; i <= idx; i++) {
      if (path[i]) d += (i === start || !path[i-1] ? 'M' : 'L') + path[i].join(' ');
    }
    byId('trail').setAttribute('d', d);
  }

  function paint() {
    const length = video.duration || 0;
    byId('clock').textContent = clock(video.currentTime);
    byId('duration').textContent = clock(length);
    scrub.max = length || 1;
    scrub.value = video.currentTime;
    scrub.style.setProperty('--position', (length ? video.currentTime / length * 100 : 0) + '%');
    scrub.setAttribute('aria-valuetext', clock(video.currentTime) + ' of ' + clock(length));
    if (trace.ariaPressed === 'true') drawTrace();
  }

  function tick() {
    paint();
    if (!video.paused) frame = requestAnimationFrame(tick);
  }

  function playback() {
    toggle.setAttribute('aria-label', video.paused ? 'Play recording' : 'Pause recording');
    toggle.querySelector('use').setAttribute('href', video.paused ? '#play' : '#pause');
    cancelAnimationFrame(frame);
    tick();
  }

  function play() {
    video.play().catch(error => {
      if (error.name === 'NotSupportedError') byId('missing').hidden = false;
      playback();
    });
  }

  // A static host without byte ranges can play MP4 but cannot seek within it.
  async function allowSeeking(event) {
    const media = event.target;
    const url = media.currentSrc;
    if (!url.startsWith('http') || (media.seekable.length && media.seekable.end(0) > 0)) return;
    try {
      const response = await fetch(url, { cache: 'force-cache' });
      if (!response.ok) throw Error('Could not buffer the video');
      const blob = await response.blob();
      if (media.currentSrc !== url || media.src !== url) return;
      const running = !media.paused;
      const time = media.currentTime;
      media.src = URL.createObjectURL(blob);
      media.currentTime = time;
      if (media === video) media.playbackRate = rates[rate];
      if (running) await media.play();
    } catch (error) {
      console.warn('Video seeking unavailable', error);
    }
  }

  function select(name) {
    const shouldPlay = !video.paused;
    if (name !== clip) {
      clip = name;
      if (video.src.startsWith('blob:')) URL.revokeObjectURL(video.src);
      video.src = 'media/' + clip + '.mp4';
      video.playbackRate = rates[rate];
      if (shouldPlay) play();
    }
    tabs.forEach(tab => tab.ariaPressed = String(tab.dataset.clip === name));
    byId('clip-note').textContent = notes[name];
    byId('rate').textContent = clips[name].hz.toFixed(2) + ' Hz';
    byId('rate').title = 'Mean control rate · ' + clips[name].run;
    video.setAttribute('aria-label', 'Two physical YAM arms, overhead view. ' + notes[name]);
    lastPoint = -1;
    paint();
  }

  video.addEventListener('play', playback);
  document.querySelectorAll('video').forEach(media => {
    media.addEventListener('loadedmetadata', allowSeeking);
    if (media.readyState >= 1) allowSeeking({ target: media });
  });
  video.addEventListener('pause', playback);
  video.addEventListener('loadedmetadata', paint);
  video.addEventListener('seeked', paint);
  video.addEventListener('error', () => byId('missing').hidden = false);
  video.addEventListener('loadeddata', () => byId('missing').hidden = true);
  video.addEventListener('click', () => toggle.click());
  toggle.onclick = () => video.paused ? play() : video.pause();
  tabs.forEach(tab => tab.onclick = () => select(tab.dataset.clip));
  scrub.oninput = () => {
    video.currentTime = Number(scrub.value);
    paint();
  };
  trace.onclick = () => {
    trace.ariaPressed = String(trace.ariaPressed !== 'true');
    player.querySelector('.overlay').style.display = trace.ariaPressed === 'true' ? '' : 'none';
    paint();
  };
  speed.onclick = () => {
    rate = (rate + 1) % rates.length;
    video.playbackRate = rates[rate];
    speed.textContent = rates[rate] + '×';
    speed.setAttribute('aria-label', 'Playback speed, ' + rates[rate] + ' times');
  };
  full.onclick = async () => {
    if (document.fullscreenElement) return document.exitFullscreen();
    if (document.fullscreenEnabled) return player.requestFullscreen();
    if (video.webkitEnterFullscreen) return video.webkitEnterFullscreen();
    player.classList.toggle('theater');
    full.setAttribute('aria-label', player.classList.contains('theater') ? 'Exit full screen' : 'Full screen');
  };
  document.addEventListener('fullscreenchange', () => {
    full.setAttribute('aria-label', document.fullscreenElement ? 'Exit full screen' : 'Full screen');
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && player.classList.contains('theater')) full.click();
  });
  if (typeof clips === 'undefined') {
    byId('missing').hidden = false;
    player.parentElement.querySelectorAll('button,input').forEach(el => el.disabled = true);
    return;
  }
  select(clip);
  if (!motion.matches) play();
  document.querySelector('.sim video').addEventListener('play', () => video.pause());
})();
