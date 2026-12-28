// Sera says her lines aloud: picks one that fits what the pointer does, plays it and opens the mouth to the sound.
const Talk = (() => {
  const CLOSED = { shape: '.', chin: 0, stress: 0 };
  let button, hint, caption, text, fps, mouths, front, shapes, lines, ctx, playing, on = false, loading;
  let roam = false, bag = [], latest = -1, used = new Set(), wait = 0, trail = [], held = {};

  async function load() {
    await App.script('data/talk.js');
    ({ fps, mouths, front, shapes, lines } = window.TALK); delete window.TALK;
    await Promise.all(lines.map(async l => {
      const bin = Uint8Array.from(atob(l.mp3), c => c.charCodeAt(0)); delete l.mp3;
      l.sound = await new Promise((ok, no) => ctx.decodeAudioData(bin.buffer, ok, no));
    }));
  }

  function init(root) {
    button = root.querySelector('[data-act=talk]'); hint = root.querySelector('.bar p'); caption = root.querySelector('.caption p'); text = hint.textContent;
    button.onclick = async () => {
      on = !on; button.setAttribute('aria-pressed', on);
      if (!on) { stop(); hint.textContent = text; return; }
      hint.textContent = 'Sera’s voice is AI-generated.';
      try {
        ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
        ctx.resume();
        await (loading = loading || load());
        wait = 0.3;
      } catch (err) {
        console.error(err); loading = null; on = false; button.setAttribute('aria-pressed', false); hint.textContent = 'The voice did not load. Please try again.';
      }
    };
    document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
  }

  function stop() {
    if (playing) { playing.source.onended = null; playing.source.stop(); playing = null; }
    if (caption) caption.hidden = true;
    wait = 1.5;
  }

  function say(i) {
    const l = lines[i], source = ctx.createBufferSource();
    source.buffer = l.sound; source.connect(ctx.destination); source.start();
    source.onended = () => { playing = null; caption.hidden = true; wait = 3 + Math.random() * 3.5; };
    playing = { source, line: l, at: ctx.currentTime }; used.add(i); latest = i;
    caption.textContent = l.en; caption.hidden = false;
  }

  // What the pointer has been doing for long enough to be worth a remark.
  function moment(dt, s) {
    const now = performance.now(); roam = s.roam;
    if (roam) trail = []; else if (s.moved) trail.push([now, s.x, s.y]);
    while (trail.length && now - trail[0][0] > 1600) trail.shift();
    let turns = 0;
    for (let i = 0, last = 0, from = 0; i < trail.length; i++) {
      const d = trail[i][1] - from;
      if (!i) from = trail[0][1]; else if (Math.abs(d) > 90) { const way = Math.sign(d); if (last && way !== last) turns++; last = way; from = trail[i][1]; }
    }
    const state = { shake: turns > 3, nose: !roam && Math.hypot(s.x - s.nose[0], s.y - s.nose[1]) < 75, down: s.pitch > 24, up: s.pitch < -15, side: Math.abs(s.yaw) > 27, idle: s.rest > 9 };
    for (const k in state) held[k] = state[k] ? (held[k] || 0) + dt : 0;
    return ['shake', 'nose', 'idle', 'up', 'down', 'side'].filter(k => held[k] > (k === 'shake' ? 0 : 0.7));
  }

  function next(moments) {
    for (const m of moments) { const i = lines.findIndex((l, k) => l.when === m && !used.has(k)); if (i >= 0) return i; }
    if (wait > 0) return -1;
    // Remarks about the pointer make no sense while she looks around on her own.
    const fits = k => !(roam && lines[k].when === 'cursor');
    if (!bag.some(fits)) {
      const first = !used.size; used.clear();
      bag = lines.map((l, k) => k).filter(k => !lines[k].when || lines[k].when === 'cursor').sort(() => Math.random() - 0.5);
      if (first) bag.push(bag.splice(bag.indexOf(0), 1)[0]);
      else if (bag.at(-1) === latest) bag.unshift(bag.pop());
    }
    return bag.splice(bag.findLastIndex(fits), 1)[0];
  }

  function frame(dt, s) {
    if (!on || !lines || !lines[0].sound) return CLOSED;
    const moments = moment(dt, s);
    wait -= dt;
    if (!playing && wait < 2.5) { const i = next(moments); if (i >= 0) say(i); }
    if (!playing) return CLOSED;
    const { mouth, stress } = playing.line, p = (ctx.currentTime - playing.at - (ctx.outputLatency || ctx.baseLatency || 0)) * fps, i = Math.floor(p), k = p - i;
    if (p < 0 || i >= mouth.length) return CLOSED;
    const loud = j => (parseInt(stress.charAt(j), 36) || 0) / 35, shape = mouth[i];
    return { shape, chin: shape === '.' ? 0 : shapes[shape].chin, stress: loud(i) * (1 - k) + loud(i + 1) * k };
  }

  function tip(t) { text = t; if (!on) hint.textContent = t; }

  return { init, frame, stop, hint: tip, mouth: n => mouths && mouths[n], shape: c => shapes[c], get front() { return front; }, get state() { return { on, playing: playing && playing.line.en, wait, used: [...used], held }; } };
})();
