// Sera's poses: real drawings turned into curves. Every pose has its own way in and way out, holds breathe, and the eyes follow the pointer.
window.Poses = (() => {
  const FPS = 24;
  const NAMES = { stand: 'Stand', wave: 'Wave', hips: 'Hands on hips', walk: 'Walk', sit: 'Sit', lie: 'Lie down', nap: 'Nap' };
  let canvas, g, body, pointer, poses, nap, name = 'stand', now = 'stand', queue = [], shown, left = 0, breath = 0, drawn = '', view, blink = 2, shut = 0, idle = { x: 0.4, y: 0.35, until: 0 };
  let room, look = [{ x: 0, y: 0 }, { x: 0, y: 0 }];

  const spot = () => now === 'wave' || now === 'hips' ? 'stand' : now;
  const loop = key => (key === 'nap' ? nap.parts : poses.parts)[key];
  const film = () => now === 'nap' ? nap : poses;
  const face = () => poses.face[now === 'sit' || now === 'lie' ? now : 'rig'];

  // Standing, waving and hands on hips are one continuous film; the other poses start with a cut.
  function plan() {
    const joined = k => k === 'stand' || k === 'wave' || k === 'hips';
    if (name !== now) {
      if (joined(name) && joined(now)) {
        queue = [...(now === 'stand' ? [] : loop(now + '_out')), ...(name === 'stand' ? [] : loop(name + '_in'))];
        now = name;
        if (queue.length) return;
      } else { now = name; view = null; queue = now === 'nap' ? [...nap.parts.scene] : []; if (queue.length) return; }
    }
    queue = [...loop(now)];
  }

  function step(dt) {
    if (App.still) { if (name !== now || !shown) { now = name; queue = []; shown = loop(now)[0]; view = null; } return; }
    left -= dt * FPS;
    while (left <= 0) { if (!queue.length) plan(); shown = queue.shift(); left += shown[1] || 2; }
  }

  // How far a point rises when Sera breathes in.
  function lift() {
    const b = poses.breath[spot()], f = breath / 6;
    if (!b || !f) return null;
    if (b[0] === 'up') return (x, y) => b[3] * f * Figure.smooth(b[1], b[2], y);
    return (x, y) => b[5] * f * Math.exp(-(((x - b[1]) / b[3]) ** 2) - ((y - b[2]) / b[4]) ** 2);
  }

  function goal(time) {
    if (time - pointer.at < 6000 || (App.still && pointer.at > 0)) return pointer;
    if (time > idle.until) idle = { x: [0.5, 0.4, 0.15, 0.8][Math.random() * 4 | 0], y: 0.15 + Math.random() * 0.4, until: time + 2000 + Math.random() * 2500 };
    return { x: idle.x * canvas.width, y: idle.y * canvas.height };
  }

  function choose(key) {
    if (key === 'nap' && !nap) return open(key);
    if (key === 'nap' && name === 'nap') { queue = [...nap.parts.scene]; left = 0; }
    if (['walk', 'sit', 'lie', 'nap'].includes(name) || ['walk', 'sit', 'lie', 'nap'].includes(key)) { if (key !== name) { queue = []; left = 0; } }
    name = key;
    for (const b of document.querySelectorAll('#poses .group button')) b.setAttribute('aria-pressed', b.dataset.pose === key);
  }

  async function open(key) {
    const b = document.querySelector('#poses [data-pose=nap]');
    if (b.disabled) return;
    b.disabled = true; b.textContent = 'Loading';
    try { nap = await Figure.film('nap', false); } catch (err) { console.error(err); }
    b.disabled = false; b.textContent = NAMES.nap;
    if (nap) choose(key);
  }

  async function init(root, p) {
    canvas = root.querySelector('canvas'); g = canvas.getContext('2d'); body = document.createElement('canvas'); pointer = p;
    poses = await Figure.film('poses');
    const group = root.querySelector('.group');
    for (const k in NAMES) { const b = document.createElement('button'); b.textContent = NAMES[k]; b.dataset.pose = k; b.onclick = () => choose(k); group.append(b); }
    canvas.addEventListener('pointerdown', () => { shut = 0.17; });
    choose(name);
  }

  // The figure keeps its size from pose to pose; only lying down and the sofa scene fit the width.
  function fit() {
    const w = canvas.width, h = canvas.height, [x0, y0, x1, y1] = film().box[spot()], still = now === 'sit' || now === 'lie';
    const tall = h * 0.9 / 2290, s = now === 'nap' || now === 'lie' ? Math.min(w * 0.96 / (x1 - x0), h * 0.86 / (y1 - y0), now === 'lie' ? tall * 1.35 : 9) : Math.min(tall / (still ? 1 : poses.size), w * 0.96 / (x1 - x0));
    view = { s, x: w / 2 - (x0 + x1) / 2 * s, y: (now === 'nap' || now === 'lie' ? h / 2 + (y1 - y0) / 2 * s : h * 0.955) - y1 * s, floor: y1 };
    drawn = '';
  }

  // The room does not move, so it is drawn once per size.
  function stage() {
    const key = `${body.width}/${body.height}/${view.s}/${view.x}/${view.y}`;
    if (room?.key === key) return room.sheet;
    const sheet = document.createElement('canvas'), q = sheet.getContext('2d'); sheet.width = body.width; sheet.height = body.height;
    q.fillStyle = nap.wall; q.fillRect(0, 0, sheet.width, sheet.height); q.setTransform(view.s, 0, 0, view.s, view.x, view.y); nap.draw(q, 0);
    room = { key, sheet };
    return sheet;
  }

  function shadow(q) {
    const c = film().feet[spot()], rx = (c[1] - c[0]) * 0.62, x = (c[0] + c[1]) / 2, y = view.floor - rx * (now === 'lie' ? 0.02 : 0.1);
    q.save(); q.translate(x, y); q.scale(rx, rx * (now === 'nap' || now === 'lie' ? 0.045 : 0.17));
    const r = q.createRadialGradient(0, 0, 0.15, 0, 0, 1); r.addColorStop(0, 'rgba(60,50,45,.30)'); r.addColorStop(1, 'rgba(60,50,45,0)');
    q.fillStyle = r; q.beginPath(); q.arc(0, 0, 1, 0, 7); q.fill(); q.restore();
  }

  function eyes(dt, time, up) {
    const f = face(), t = goal(time * 1000);
    if ((blink -= dt) < 0) { blink = 2 + Math.random() * 4; if (!App.still) shut = 0.17; }
    shut -= dt;
    g.save(); g.translate(view.x, view.y); g.scale(view.s, view.s);
    Figure.eyes(g, film(), f, shown, (t.x - view.x) / view.s, (t.y - view.y) / view.s, look, 1 - Math.exp(-dt * 15), shut > 0, up ? up(...Figure.middle(f, shown)) : 0);
    g.restore();
  }

  function frame(dt, time, resized) {
    const was = now;
    step(dt);
    if (resized || !view || was !== now) fit();
    breath = App.still || now === 'walk' || now === 'nap' ? 0 : Math.round((Math.sin(time * 1.7) * 0.5 + 0.5) * 6);
    const beat = now === 'nap' && !App.still && shown[0] > 74 ? Math.floor(time * 12) : 0, up = now === 'nap' ? Figure.asleep(beat / 12, Figure.smooth(74, 80, shown[0])) : lift(), key = `${now}/${shown[0]}/${breath}/${beat}`;
    if (key !== drawn) {
      if (body.width !== canvas.width || body.height !== canvas.height) { body.width = canvas.width; body.height = canvas.height; }
      const q = body.getContext('2d');
      q.setTransform(1, 0, 0, 1, 0, 0); q.clearRect(0, 0, body.width, body.height); q.setTransform(view.s, 0, 0, view.s, view.x, view.y);
      if (now === 'nap') { q.save(); q.setTransform(1, 0, 0, 1, 0, 0); q.drawImage(stage(), 0, 0); q.restore(); } else shadow(q);
      film().draw(q, shown[0], up);
      drawn = key;
    }
    g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, canvas.width, canvas.height); g.drawImage(body, 0, 0);
    if (now !== 'nap') eyes(dt, time, up);
  }

  return { init, frame, choose, get state() { return { name, now, shown, view, look, breath, shut: shut > 0, nap: !!nap }; }, hold(key, i) { now = name = key; queue = []; shown = loop(key)[i]; left = 1e9; view = null; } };
})();
