'use strict';

(() => {
  const byId = id => document.getElementById(id);
  const video = byId('rig');
  const player = byId('player');
  const trace = byId('path');
  const overlay = player.querySelector('.overlay');
  const sound = byId('sound');
  const realBadge = byId('real-badge');
  const simBadge = byId('sim-badge');
  const tabs = document.querySelectorAll('[data-clip]');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const descriptions = {
    wide: 'Simulated maze, then the real robot on the left and simulation on the right',
    maze: 'Overhead view of two YAM arms guiding a ball through the blue-tape maze',
    balance: 'Overhead view of two YAM arms recovering balance as a dowel nudges the ball',
  };
  const rates = [1, 1.5, 2, 0.5];
  const players = new Map();
  const drawHeroTrace = traceRenderer(video, overlay);
  let active = null;
  let clip = 'wide';

  function clock(seconds) {
    return Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0');
  }

  function paintSource() {
    // The 30 fps wide edit reveals the real rig, then adds the simulation on the right.
    const frame = Math.floor(video.currentTime * 30);
    const wide = clip === 'wide';
    realBadge.hidden = wide && frame < 124;
    simBadge.hidden = !wide || (frame >= 140 && frame < 201);
    if (!wide && trace.ariaPressed === 'true') drawHeroTrace(clip);
  }

  // Only the most visible player runs. A visitor's pause survives scrolling away and back.
  function followViewport() {
    let next = null;
    let priority = -Infinity;
    for (const media of players.keys()) {
      const box = media.getBoundingClientRect();
      const visible = Math.min(innerHeight, box.bottom) - Math.max(0, box.top);
      if (!box.height || visible < Math.min(box.height, innerHeight) * 0.45) continue;
      const score = visible / box.height - Math.abs(box.top + box.height / 2 - innerHeight / 2) / innerHeight;
      if (score > priority) {
        next = media;
        priority = score;
      }
    }
    if (document.hidden) next = null;
    if (next === active) return;
    active?.pause();
    active = next;
    if (!next || motion.matches || players.get(next).pausedByUser) return;
    next.muted = true;
    players.get(next).play();
  }

  const observer = new IntersectionObserver(followViewport, {
    threshold: [0, 0.25, 0.45, 0.6, 0.75, 0.9, 1],
  });
  document.addEventListener('visibilitychange', followViewport);
  motion.addEventListener('change', () => {
    active?.pause();
    active = null;
    followViewport();
  });

  function traceRenderer(media, svg, tailSamples = 75) {
    const trail = svg.querySelector('.trail');
    const circles = svg.querySelectorAll('circle');
    let lastPath, lastPoint;
    return name => {
      const path = clips[name].path;
      const idx = Math.min(Math.floor(media.currentTime * 15), path.length - 1);
      if (path === lastPath && idx === lastPoint) return;
      lastPath = path;
      lastPoint = idx;
      const point = path[idx];
      for (const circle of circles) {
        circle.setAttribute('visibility', point ? 'visible' : 'hidden');
        if (point) {
          circle.setAttribute('cx', point[0]);
          circle.setAttribute('cy', point[1]);
        }
      }
      const start = name === 'maze' ? 0 : Math.max(0, idx - tailSamples);
      let d = '';
      for (let i = start; i <= idx; i++) {
        if (path[i]) d += (i === start || !path[i-1] ? 'M' : 'L') + path[i].join(' ');
      }
      trail.setAttribute('d', d);
    };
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
      media.playbackRate = media.defaultPlaybackRate;
      if (running) await media.play();
    } catch (error) {
      console.warn('Video seeking unavailable', error);
    }
  }

  function bindControls(video, frameBox, paintOverlay) {
    const controls = frameBox.querySelector('.controls');
    const playlist = video.closest('[data-playlist]');
    const screen = playlist || frameBox;
    const [toggle, elapsed, scrub, duration, speed, full] = controls.children;
    let rate = 0;
    let frame;
    function paint() {
      const length = video.duration || 0;
      elapsed.textContent = clock(video.currentTime);
      duration.textContent = length ? clock(length) : '–:––';
      scrub.disabled = !length;
      scrub.max = length || 1;
      scrub.value = video.currentTime;
      scrub.style.setProperty('--position', (length ? video.currentTime / length * 100 : 0) + '%');
      scrub.setAttribute('aria-valuetext', clock(video.currentTime) + ' of ' + clock(length));
      paintOverlay?.();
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
        if (error.name === 'NotSupportedError') unavailable();
        playback();
      });
    }

    function unavailable() {
      if (frameBox === player) byId('missing').hidden = false;
      else duration.textContent = 'Unavailable';
    }
    const state = { play, pausedByUser: false };
    players.set(video, state);
    video.controls = false;
    video.loop = !playlist;
    observer.observe(video);
    video.addEventListener('error', unavailable);
    video.addEventListener('play', () => {
      if (video.paused) return;
      active = video;
      for (const other of document.querySelectorAll('video')) {
        if (other !== video && !other.paused) other.pause();
      }
      playback();
    });
    video.addEventListener('loadedmetadata', allowSeeking);
    if (video.readyState >= 1) allowSeeking({ target: video });
    video.addEventListener('loadedmetadata', paint);
    video.addEventListener('durationchange', paint);
    video.addEventListener('pause', playback);
    video.addEventListener('seeked', paint);
    video.addEventListener('click', () => toggle.click());
    toggle.onclick = () => {
      state.pausedByUser = !video.paused;
      if (state.pausedByUser) video.pause();
      else play();
    };
    scrub.oninput = () => {
      video.currentTime = Number(scrub.value);
      paint();
    };
    speed.onclick = () => {
      rate = (rate + 1) % rates.length;
      video.defaultPlaybackRate = video.playbackRate = rates[rate];
      speed.textContent = rates[rate] + '×';
      speed.setAttribute('aria-label', 'Playback speed, ' + rates[rate] + ' times');
    };
    full.onclick = async () => {
      if (document.fullscreenElement) return document.exitFullscreen();
      if (document.fullscreenEnabled) return screen.requestFullscreen();
      if (video.webkitEnterFullscreen) return video.webkitEnterFullscreen();
      screen.classList.toggle('theater');
      full.setAttribute('aria-label', screen.classList.contains('theater') ? 'Exit full screen' : 'Full screen');
    };
    document.addEventListener('fullscreenchange', () => {
      full.setAttribute('aria-label', document.fullscreenElement === screen ? 'Exit full screen' : 'Full screen');
    });
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && screen.classList.contains('theater')) full.click();
    });
    playback();
    return { paint, play };
  }

  function bindChapters(media, chapters) {
    const first = chapters[0];
    const returnTime = Number(first.dataset.return);
    let current = first;
    // Hold the previous frame while seeking so chapter clicks also dissolve in place.
    const still = document.createElement('canvas');
    still.setAttribute('aria-hidden', 'true');
    let fade;
    media.addEventListener('seeked', () => {
      if (!still.isConnected || fade) return;
      fade = still.animate({ opacity: [1, 0] }, { duration: 360, easing: 'ease-in-out' });
      fade.onfinish = () => {
        still.remove();
        fade = null;
      };
    });
    for (const button of chapters) {
      button.onclick = () => {
        const time = Number(button.dataset.cue ?? button.dataset.start);
        if (media.currentTime === time) return;
        if (!motion.matches && media.readyState >= 2 && !still.isConnected) {
          still.width = media.videoWidth;
          still.height = media.videoHeight;
          still.getContext('2d').drawImage(media, 0, 0);
          media.after(still);
        }
        media.currentTime = time;
      };
    }
    return () => {
      const time = media.currentTime;
      const next = time >= returnTime ? first : chapters.findLast(button => time >= Number(button.dataset.start));
      if (next === current) return;
      current?.removeAttribute('aria-current');
      next.setAttribute('aria-current', 'step');
      current = next;
    };
  }

  const template = player.querySelector('.controls');
  for (const media of document.querySelectorAll('figure:not(.showcase) video')) {
    const balance = media.closest('.balance-film');
    const container = balance || document.createElement('div');
    if (!balance) {
      container.className = 'film';
      media.before(container);
      container.append(media);
    }
    const controls = template.cloneNode(true);
    controls.querySelector('#sound').remove();
    for (const child of controls.children) {
      child.className = child.id;
      child.removeAttribute('id');
    }
    container.append(controls);
    const chapters = [...media.closest('figure').querySelectorAll('[data-start]')];
    if (chapters.length) {
      bindControls(media, container, bindChapters(media, chapters));
    } else if (balance && typeof clips !== 'undefined') {
      const drawBalance = traceRenderer(media, balance.querySelector('.overlay'), 23);
      bindControls(media, container, () => drawBalance('balance'));
    } else {
      bindControls(media, container);
    }
  }
  const { paint, play } = bindControls(video, player, paintSource);
  sound.onclick = () => { video.muted = !video.muted; };
  video.addEventListener('volumechange', () => {
    sound.title = video.muted ? 'Unmute recording' : 'Mute recording';
    sound.setAttribute('aria-label', sound.title);
    sound.querySelector('use').setAttribute('href', video.muted ? '#muted' : '#audible');
  });
  video.addEventListener('loadeddata', () => byId('missing').hidden = true);
  tabs.forEach(tab => tab.onclick = () => select(tab.dataset.clip));
  function select(name) {
    if (name !== clip) {
      const shouldPlay = !video.paused || (!motion.matches && active === video);
      players.get(video).pausedByUser = false;
      clip = name;
      if (video.src.startsWith('blob:')) URL.revokeObjectURL(video.src);
      video.src = 'media/' + clip + '.mp4';
      video.playbackRate = video.defaultPlaybackRate;
      if (shouldPlay) play();
    }
    tabs.forEach(tab => tab.ariaPressed = String(tab.dataset.clip === name));
    const wide = name === 'wide';
    sound.hidden = !wide;
    trace.hidden = wide;
    overlay.toggleAttribute('hidden', wide || trace.ariaPressed !== 'true');
    const rate = byId('rate');
    rate.hidden = wide;
    rate.textContent = wide ? '' : clips[name].hz.toFixed(2) + ' Hz';
    rate.title = wide ? '' : 'Mean control rate · ' + clips[name].run;
    video.setAttribute('aria-label', descriptions[name]);
    paint();
  }

  for (const group of document.querySelectorAll('[data-playlist]')) {
    const items = [...group.querySelectorAll('button[aria-controls]')].map(button => {
      const figure = byId(button.getAttribute('aria-controls'));
      return { button, figure, media: figure.querySelector('video') };
    });
    function show(selected) {
      for (const item of items) {
        item.button.ariaPressed = String(item === selected);
        item.figure.hidden = item !== selected;
        if (item.figure.hidden) item.media.pause();
      }
      followViewport();
    }
    for (const [index, item] of items.entries()) {
      item.button.onclick = () => show(item);
      item.media.addEventListener('ended', () => {
        if (item.media !== active || motion.matches || document.hidden || players.get(item.media).pausedByUser) return;
        const next = items[(index + 1) % items.length];
        next.media.currentTime = 0;
        players.get(next.media).pausedByUser = false;
        show(next);
      });
    }
  }
  trace.onclick = () => {
    trace.ariaPressed = String(trace.ariaPressed !== 'true');
    overlay.toggleAttribute('hidden', trace.ariaPressed !== 'true');
    paint();
  };
  if (typeof clips === 'undefined') {
    tabs.forEach(tab => tab.disabled = tab.dataset.clip !== 'wide');
    byId('watch-maze').hidden = true;
  } else {
    byId('watch-maze').onclick = event => {
      event.preventDefault();
      select('maze');
      player.scrollIntoView({ block: 'center' });
    };
  }
  select(clip);
  followViewport();
})();
