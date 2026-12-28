// Sera's room: she walks over the floor in depth, turns round, sits down at the desk and writes, lies down on the sofa. Every picture of her is a drawing from a film.
window.Room = (() => {
  const { W, H, at, ground, scale, FILMS, VIEW, ZOOM, BREATH } = RoomSet, { clamp, smooth } = Figure, { gap, open } = Steps, FPS = 24;
  // The standing picture with moving eyes (data/front.js): how far in front of her face the point she looks at is, in metres, and how far an iris goes to the side and up or down, for its radius.
  const REACH = 0.53, SIDE = 0.6, RISING = 0.34;
  // Where a scene starts: x, z and the way she faces. Angles: 0 to the viewer, 90 to the left of the picture, 180 away.
  const SPOT = { desk: [-1.475, 1.88, 90], sofa: [0.542, 1.25, 0] };
  const KEYS = { ArrowUp: [0, -1], KeyW: [0, -1], ArrowDown: [0, 1], KeyS: [0, 1], ArrowLeft: [-1, 0], KeyA: [-1, 0], ArrowRight: [1, 0], KeyD: [1, 0] }, SPIN = { KeyQ: 1, KeyE: -1 };
  // Left alone, she makes a small gesture or looks round, and now and then she goes to the bookcase or to the window: x, z and the way she faces there.
  const VISITS = [[-1.02, 0.6, 135], [0.72, 1.26, 180]];
  const { chest: CHEST, rise: RISE, slow: SLOW, lying: LYING } = BREATH;
  let root, canvas, g, pointer, film, front, base = 1, cam, aim, near, mark;
  // What she stands in now: a drawing of the turn (i) or of the walk (pose), and the drawings that follow. driven: the way the keys sent her last.
  let mode = 'stand', x = -0.35, z = 1.9, h = 0, i = 0, pose = null, driven = null, queue = [], turned = false, left = 0, goal = null, then = null, want = null, held = new Set();
  let scene = null, onward = 1, painted = '', placed = null, idle = 0, grip = null, pull = 0, dragged = false, blink = 2, shut = 0, glance = { x: 0, y: 0, until: 0 };
  let bored = 9, times = 0, home = null, away = false, calm = false;
  // A gesture: the drawings of its film, which begins and ends with the drawing she stands in, and the one shown now (-1: her eyes and her chest come to rest first).
  let gestures = null, act = null, made = -1, air = 1;
  const look = [{ x: 0, y: 0 }, { x: 0, y: 0 }], socket = document.createElement('canvas');
  const sheets = new Map(), page = document.createElement('canvas');

  // To a point of the floor; then she turns the way of end and does what action says.
  function go(to, action = null, end = null, exact = false) {
    if (scene) { leave(() => go(to, action, end, exact)); return; }
    goal = { to, end, exact }; then = action; want = home = driven = null; idle = 0; away = calm = false; turned = true;
  }

  const here = () => ({ x, z, d: pose, i });
  function arrive() { want = goal?.end ?? null; goal = null; idle = 0; buttons(); }

  // Which way the keys point: one of the eight directions, or null.
  function keys() {
    let dx = 0, dz = 0; for (const k of held) if (KEYS[k]) { dx += KEYS[k][0]; dz += KEYS[k][1]; }
    return dx || dz ? Steps.wayOf(Math.atan2(-dx, dz) * 180 / Math.PI) : null;
  }
  // Along the wall when the way of the keys ends at it.
  function clear(way) {
    const room = w => { const { a } = Steps.WAYS[w], p = Steps.free(x, z, a, 0.4); return p > 0.32; };
    return room(way) ? way : way % 2 ? [way + 1, way + 7].map(w => w % 8).find(room) ?? null : null;
  }

  // On along the way the keys point, as far as there is room for a step; the row of drawings ends with her standing, and before that it is made longer.
  const REACHES = 1.5, SHORT = 0.35;
  function steer(way) {
    const to = clear(way), a = to === null ? 0 : Steps.WAYS[to].a, far = to === null ? 0 : Steps.free(x, z, a, REACHES) - 0.03; if (far < SHORT) return false;
    const plan = Steps.plan(here(), Steps.back(x, z, a, far)); if (!plan?.list.length) return false;
    queue = plan.list; driven = way; return true;
  }
  // She stops as soon as she can; what was planned before ends with her standing too.
  function halt() { const plan = Steps.plan(here(), null); if (plan) queue = plan.list; }
  // The arrow keys: at every drawing, whether they still point the same way.
  function keyed() {
    const way = scene ? null : keys();
    if (way === null) { if (driven !== null) { driven = null; halt(); } return; }
    goal = then = want = home = null; idle = 0; away = false;
    if (way !== driven || queue.filter(q => !q.down).length < 5) { if (!steer(way) && way !== driven && driven !== null) { driven = null; halt(); } }
  }

  function spin(to, ms) { const j = Steps.round(i, to); if (j === i) return false; queue = [{ i: j, ms }]; return true; }

  // Called when the drawings run out: what she does next.
  function feed() {
    const n = Steps.ring.length;
    if (goal?.walks) { arrive(); return; }
    if (scene) return;
    if (goal) {
      const { to, end, exact } = goal; if (!pose && Math.hypot(to[0] - x, to[1] - z) < 0.02 && (end === null || Math.abs(gap(h, end)) < 50)) { [x, z] = to; arrive(); return; }
      const plan = Steps.plan(here(), to, end, exact); if (plan) { goal.walks = true; queue = plan.list; return; }
      // From the middle of a step there may be no way there: first she stands.
      if (pose) halt(); else { then = null; arrive(); }
    } else if (pose) halt();
    else if (grip !== null) {
      const to = (i + Math.sign(pull) + n) % n, d = Math.abs(gap(Steps.ring[i].a, Steps.ring[to].a)); if (pull && Math.abs(pull) > d * 0.6) { pull -= Math.sign(pull) * d; queue = [{ i: to, ms: 28 }]; }
    } else {
      const s = [...held].reduce((n, k) => n + (SPIN[k] || 0), 0);
      if (s) { want = home = null; idle = -3; away = false; queue = [{ i: (i + s + n) % n, ms: 46 }]; return; }
      if (want === null && !Steps.ring[i].rest) want = Steps.ring[i].a;
      if (want !== null) { if (!spin(Steps.rest(want), calm ? 78 : 46)) { want = null; calm = false; } }
      else if (then) { const f = then; then = null; f(); }
      else if (away && idle > 4) { const spot = home; go(spot, null, 0, true); home = spot; }
      else if (idle > 5 && h) { if (Math.abs(h) < 50) { want = 0; idle = 0; calm = true; } else back(); }
      else if (idle > bored && !App.still && performance.now() - pointer.at > 6000) alone();
    }
  }

  function alone() {
    bored = 7 + Math.random() * 7; times++;
    if (times % 2 && gestures) {
      const names = Object.keys(gestures.acts), n = (made + 1 + (made < 0 ? Math.floor(Math.random() * names.length) : 0)) % names.length;
      made = n; act = { list: gestures.acts[names[n]], i: -1, left: 0.4, way: 1 }; return;
    }
    if (times % 4) { want = Math.random() < 0.5 ? 45 : -45; idle = 1.5 - Math.random() * 2; calm = true; return; }
    // She comes back to the place where she was left, not to where the last walk ended.
    const spot = home || [x, z], far = VISITS.filter(v => Math.hypot(v[0] - x, v[1] - z) > 0.7), [a, b, way] = far[Math.floor(Math.random() * far.length)];
    go([a, b], null, way); home = spot; away = true;
  }

  // Plays the gesture; when somebody wants something from her, she quickly ends it or takes it back, whichever is nearer. False when she stands again.
  function perform(dt) {
    const { list } = act, n = list.length, called = goal || grip !== null || [...held].some(k => KEYS[k] || SPIN[k]);
    for (let k = 0; k < 7; k++) if (list[act.i + k * act.way]) gestures.get(list[act.i + k * act.way][0]);
    if (act.i < 0) {
      if (called) { act = null; return false; }
      if ((act.left -= dt) > 0 || shut > 0 || air > 0.04 || !gestures.get(list[0][0])) return true;
      act.i = 0; act.left = list[0][1]; return true;
    }
    if (called && !act.hurry) { act.hurry = true; act.way = act.i < n / 2 ? -1 : 1; }
    act.left -= dt * FPS * (act.hurry ? 2.4 : 1);
    while (act.left <= 0) {
      const q = list[act.i + act.way];
      if (!q) { act = null; idle = 0; left = 0; blink = Math.max(blink, 0.6); glance = { x: 0, y: 0, until: performance.now() + 900 }; return false; }
      if (!gestures.get(q[0])) { act.left = 0; break; }
      act.i += act.way; act.left += q[1];
    }
    return true;
  }

  // She has stood long enough with her back or her side to the viewer: a few steps round, and she faces the viewer again.
  function back() {
    let best = null, least = 1e9; const near = [[0.45, 0.3], [-0.45, 0.3], [0.6, 0], [-0.6, 0], [0.2, 0.5], [-0.2, 0.5], [0, 0.6]].map(([u, v]) => [x + u, z + v]).filter(([a, b]) => Steps.open(a, b));
    for (const to of near.slice(0, 4)) { const p = Steps.plan(here(), to, 0); if (p && p.cost < least) { least = p.cost; best = to; } }
    if (best) go(best, null, 0); else idle = 0;
  }

  function walk(dt) {
    if (scene) { if (keys() !== null && onward > 0) leave(); return; }
    if (act && perform(dt)) return;
    left -= dt * 1000; idle += dt; let guard = 9;
    while (left <= 0 && guard--) {
      keyed();
      if (!queue.length || turned) { turned = false; feed(); }
      // The drawing before stays until the next one is unpacked.
      const q = queue[0]; if (!q || !unpacked(drawing(q))) { left = 0; break; }
      queue.shift(); x = q.x ?? x; z = q.z ?? z;
      if (q.d) { pose = q.d; h = q.d.a; i = Steps.rest(h); mode = 'walk'; } else { pose = null; i = q.i; h = Steps.ring[i].a; mode = 'stand'; }
      if (pose) idle = 0;
      left += q.ms;
    }
    soon();
  }

  const drawing = q => q.d || Steps.ring[q.i], unpacked = d => d === Steps.ring[Steps.rest(0)] || !!film.get(d.k);
  // Pictures she will need in a moment.
  function soon() {
    const n = Steps.ring.length, list = queue.slice(0, 7).map(drawing);
    if (!pose && list.length < 3) list.push(...[1, 2, -1, -2].map(k => Steps.ring[(i + k + n) % n]));
    for (const d of list) unpacked(d);
  }

  const parts = { desk: ['desk', 'write'], sofa: ['sit', 'lie'] };
  function use(what) {
    if (scene && mode === what) { onward = 1; return; }
    const [a, b, end] = SPOT[what]; let films = null;
    Promise.all(parts[what].map(n => Figure.film(n, false))).then(async f => { await f[0].ready([0, 1, 2]); films = f; }, err => { console.error(err); then = null; });
    // She waits, turned the right way, until the films are here.
    const begin = () => {
      if (!films || grip !== null) { then = begin; return; }
      if (i !== Steps.rest(end)) { want = end; then = begin; return; }
      const list = films.flatMap((f, j) => f.frames.map((n, k) => ({ f, k, n, at: FILMS[parts[what][j]], name: parts[what][j] })));
      scene = { list, i: 0, left: list[0].n, loop: what === 'desk' ? films[0].frames.length : list.length }; mode = what; onward = 1; painted = ''; placed = null;
      if (App.still) scene.i = Math.min(scene.loop, list.length - 1);
      buttons();
    };
    go([a, b], begin, end, true);
  }

  // The way up is the way down, backwards.
  function leave(next = null) { if (!scene) return; onward = -1; then = next; if (App.still) scene.i = 0; }

  function buttons() {
    for (const b of root.querySelectorAll('[data-go]')) b.setAttribute('aria-pressed', b.dataset.go === mode);
    root.querySelector('[data-act=up]').disabled = !scene;
  }

  function play(dt) {
    if (!scene) return;
    const { list, loop } = scene, looping = scene.i >= loop;
    scene.left -= dt * FPS * (onward > 0 ? 1 : looping ? 2.5 : mode === 'sofa' ? 2.2 : 1.7);
    while (scene.left <= 0) {
      const last = list.length - 1;
      if (onward > 0) { if (scene.i < last) scene.i++; else if (loop <= last && !App.still) scene.i = loop; else { scene.left = 0; break; } }
      else if (scene.i <= 0) { const [a, b, end] = SPOT[mode]; scene = null; mode = 'stand'; [x, z, h] = [a, b, end]; i = Steps.rest(end); pose = null; painted = ''; arrive(); return; }
      // Out of the writing by the shorter way: to its beginning or to its end, which are the same drawing.
      else if (scene.i > loop && scene.i - loop > list.length - scene.i) scene.i = scene.i === last ? loop : scene.i + 1;
      else scene.i--;
      scene.left += list[scene.i].n;
    }
    for (let n = 1; n < 6; n++) { const q = list[scene.i + n * onward]; q?.f.ahead([q.k]); }
  }

  // The camera shows as much of the room as fits and follows her; at the desk and at the sofa it comes closer.
  function shot() {
    const v = scene && VIEW[scene.list[scene.i].name], w = canvas.width, h = canvas.height;
    const k = v ? clamp(Math.min(w / (v[2] - v[0]), h / (v[3] - v[1])), base, base * ZOOM) : base;
    const [X, Y] = v ? [(v[0] + v[2]) / 2, (v[1] + v[3]) / 2] : (() => { const [a, b] = at(x, 0, z), s = scale(z); return [a, Math.min(b - s * 0.8, b - s * 1.8 + h / 2 / k)]; })();
    const hold = (c, half, size) => half * 2 >= size ? size / 2 : clamp(c, half, size - half);
    return { x: hold(X, w / 2 / k, W), y: hold(Y, h / 2 / k, H), k };
  }

  function follow(dt, jump) {
    const to = shot();
    if (jump || !cam) { cam = { ...to }; aim = { ...to }; return; }
    const e = 1 - Math.exp(-dt * 4.5);
    for (const q of [[aim, to], [cam, aim]]) { q[0].x += (q[1].x - q[0].x) * e; q[0].y += (q[1].y - q[0].y) * e; q[0].k *= (q[1].k / q[0].k) ** e; }
  }

  function sheet(key, w, h, paint) {
    let s = sheets.get(key);
    if (s) { sheets.delete(key); sheets.set(key, s); return s; }
    s = document.createElement('canvas'); s.width = Math.max(1, Math.ceil(w)); s.height = Math.max(1, Math.ceil(h)); paint(s.getContext('2d'));
    sheets.set(key, s); if (sheets.size > 46) sheets.delete(sheets.keys().next().value);
    return s;
  }

  // A piece of the room, given by its box in the picture, at k pixels per pixel of the picture.
  function piece(q, key, [x0, y0, x1, y1], k, paint) {
    const s = sheet(`${key}/${k.toFixed(3)}/${x0 | 0}/${y0 | 0}`, (x1 - x0) * k, (y1 - y0) * k, c => { c.setTransform(k, 0, 0, k, -x0 * k, -y0 * k); paint(c); });
    q.drawImage(s, x0, y0, s.width / k, s.height / k);
  }

  function stage() {
    const { paint } = RoomSet;
    piece(g, 'behind', [0, 0, W, H], base, paint);
    const to = shot(); if (to.k > base * 1.05) near = [to.x - canvas.width / 2 / to.k, to.y - canvas.height / 2 / to.k, to.x + canvas.width / 2 / to.k, to.y + canvas.height / 2 / to.k, to.k];
    if (near && cam.k > base * 1.03) piece(g, 'close', near, near[4], paint);
  }

  const fine = () => near && cam.k > base * 1.03 ? near[4] : base;

  // Where she looks while she stands with her face to the viewer: at the cursor, or for a moment somewhere in the room.
  function target(now, X, Y) {
    if (act) return [X, Y];
    if (now - pointer.at < 6000 || (App.still && pointer.at > 0)) return [(pointer.x - canvas.width / 2) / cam.k + cam.x, (pointer.y - canvas.height / 2) / cam.k + cam.y];
    if (now > glance.until) { const far = Math.random() < 0.55 ? 0 : 1; glance = { x: far * (Math.random() * 900 - 450), y: far * (Math.random() * 260 - 60), until: now + 1600 + Math.random() * 2600 }; }
    return App.still ? [X, Y] : [X + glance.x, Y + glance.y];
  }

  // Where she and her boots touch the floor in a drawing of a scene: x, z and half the width in metres.
  const soles = (film, k, [q, X, Y]) => film.soles[k].map(([a, b, r]) => { const [x, z] = ground(a / q + X, b / q + Y - 2); return [x, z, (r / q + 7) / scale(z)]; });

  function her(dt, time) {
    if (scene) {
      const { f, k, at: [q, X, Y], name } = scene.list[scene.i], n = f.frames.length, still = name === 'lie' && onward > 0 ? smooth(n - SLOW, n - SLOW / 2 + 1, k) : 0, beat = still && !App.still ? Math.floor(time * 12) : 0;
      const r = fine() / q, [x0, y0, x1, y1] = f.box[k], key = `${name}/${k}/${beat}/${r.toFixed(3)}`, w = Math.ceil((x1 - x0) * r), t = Math.ceil((y1 - y0) * r);
      // The drawing before stays until the next one is unpacked.
      if (key !== painted && f.get(k)) {
        if (page.width < w || page.height < t) { page.width = Math.max(page.width, w); page.height = Math.max(page.height, t); }
        const c = page.getContext('2d'); c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, page.width, page.height); c.setTransform(r, 0, 0, r, -x0 * r, -y0 * r);
        f.draw(c, k, f.rim && (c => { c.save(); c.scale(q, q); c.translate(-X, -Y); RoomSet.bare(c); c.restore(); }), Figure.air(beat / 12, still, LYING));
        painted = key; placed = [w, t, X + x0 / q, Y + y0 / q, w / r / q, t / r / q];
      }
      const fade = 1 - smooth(0, 9, scene.i); if (fade) RoomSet.shade(g, x, z, 0.3, 0.13, 0.42 * fade);
      for (const [a, b, r] of soles(f, k, [q, X, Y])) RoomSet.shade(g, a, b, r, 0.075, 0.5 * (1 - fade));
      if (placed) g.drawImage(page, 0, 0, ...placed);
      return;
    }
    const [X, Y] = at(x, 0, z), d = pose || Steps.ring[i], breath = pose || App.still || !d.rest ? 0 : Math.round((Math.sin(time * 1.7) * 0.5 + 0.5) * 6 * air) / 6;
    air += ((act ? 0 : 1) - air) * (1 - Math.exp(-dt * 8));
    RoomSet.shade(g, ...Steps.under(d, x, z), pose ? 0.34 : 0.3, 0.13, 0.42);
    g.save(); g.translate(X, Y);
    if (act?.i >= 0) {
      const k = act.list[act.i][0], p = gestures.get(k), s = scale(z) / gestures.metre;
      g.scale(s, s); if (p) picture(p.image, gestures.box[k], 0);
    } else if (d === Steps.ring[Steps.rest(0)]) facing(dt, time, X, Y, breath); else {
      const p = film.get(d.k), s = scale(z) / film.metre;
      if (p) { g.scale(d.m ? -s : s, s); picture(p.image, film.box[d.k], breath * RISE); }
    }
    g.restore();
  }

  // Above her chest the picture is lifted, below her hips it stays, and between them it is drawn a little longer.
  function picture(im, [x0, y0, x1, y1], up) {
    const w = x1 - x0, put = (a, b, y, h) => g.drawImage(im, 0, a, im.width, b - a, x0, y, w, h);
    if (!up) { g.drawImage(im, x0, y0, w, y1 - y0); return; }
    const [a, b] = CHEST.map(v => Math.round(v - y0));
    put(b, im.height, y0 + b, im.height - b); put(a, b + 2, y0 + a - up, b + 2 - a + up); put(0, a + 2, y0 - up, a + 2);
  }

  // She stands with her face to the viewer: her eyes go to the cursor, and she blinks. The pictures: her with white eyes, her closed eyes, and for each eye the iris and the opening it is seen through.
  function facing(dt, time, X, Y, breath) {
    const s = scale(z) / front.metre, up = breath * RISE, { eyes, box } = front, put = (im, [x0, y0, x1, y1]) => g.drawImage(im, x0, y0 - up, x1 - x0, y1 - y0);
    g.scale(s, s); picture(front.get(0).image, box[0], up);
    const mx = (eyes[0][0] + eyes[1][0]) / 2, my = eyes[0][1] - up, reach = REACH * front.metre, [tx, ty] = target(time * 1000, X + mx * s, Y + my * s), px = (tx - X) / s, py = (ty - Y) / s, k = 1 - Math.exp(-dt * 15);
    const turn = v => clamp(Math.atan(v / reach) * 180 / Math.PI / 30, -1, 1);
    if (shut > 0) { put(front.get(1).image, box[1]); return; }
    eyes.forEach(([ex, , r], n) => {
      const l = look[n], iris = front.get(2 + n * 2).image, hole = front.get(3 + n * 2).image, b = box[2 + n * 2], q = iris.width / (b[2] - b[0]), c = socket.getContext('2d');
      l.x += (clamp(turn(px - ex) - turn(mx - ex), -1, 1) - l.x) * k; l.y += (turn(py - my) - l.y) * k;
      socket.width = iris.width; socket.height = iris.height;
      c.drawImage(iris, l.x * r * SIDE * q, l.y * r * RISING * q); c.globalCompositeOperation = 'destination-in'; c.drawImage(hole, 0, 0);
      put(socket, b);
    });
  }

  function frame(dt, time, resized) {
    if (resized || !cam) { base = Math.max(canvas.width / W, canvas.height / H); sheets.clear(); near = null; painted = ''; cam = null; }
    walk(dt); play(dt); follow(dt, App.still);
    if ((blink -= dt) < 0) { blink = 2 + Math.random() * 4; if (!App.still) shut = 0.15; }
    shut -= dt;
    g.setTransform(1, 0, 0, 1, 0, 0); g.imageSmoothingQuality = 'high';
    g.setTransform(cam.k, 0, 0, cam.k, canvas.width / 2 - cam.x * cam.k, canvas.height / 2 - cam.y * cam.k);
    stage();
    if (mark && (mark.life -= dt * 1.6) > 0) { const [X, Y] = at(mark.x, 0, mark.z), s = scale(mark.z) * (0.2 - 0.06 * mark.life); g.beginPath(); g.ellipse(X, Y, s, s * 0.36, 0, 0, 7); g.lineWidth = 3; g.strokeStyle = `rgba(255,248,230,${Math.min(mark.life, 0.9)})`; g.stroke(); }
    her(dt, time);
    if (!scene && z < 1.4) piece(g, 'chair', RoomSet.CHAIR, fine(), RoomSet.chair);
  }

  // What a point of the picture belongs to.
  function hit(X, Y) {
    if (mode === 'stand') { const [a, b] = at(x, 0, z), s = scale(z); if (Math.abs(X - a) < s * 0.22 && Y < b && Y > b - s * 1.64) return 'her'; }
    return RoomSet.thing(X, Y);
  }
  const under = e => { const b = canvas.getBoundingClientRect(), r = canvas.width / b.width; return [((e.clientX - b.left) * r - canvas.width / 2) / cam.k + cam.x, ((e.clientY - b.top) * r - canvas.height / 2) / cam.k + cam.y]; };

  async function init(section, p) {
    root = section; canvas = root.querySelector('canvas'); g = canvas.getContext('2d'); pointer = p;
    [film, front] = await Promise.all([Figure.film('walk'), Figure.film('front'), RoomSet.load()]); await front.ready([0, 1, 2, 3, 4, 5]); film.most = 36; Steps.use(film); i = Steps.rest(0);
    canvas.addEventListener('click', e => {
      if (dragged) { dragged = false; return; }
      const [X, Y] = under(e), what = hit(X, Y); if (what === 'her') return;
      if (what) { if (what !== mode || onward < 0) use(what); return; }
      const [a, b] = ground(X, Y), to = Steps.nearest(a, b); mark = { x: to[0], z: to[1], life: 1 }; go(to);
    });
    canvas.addEventListener('pointerdown', e => { dragged = false; if (cam && hit(...under(e)) === 'her') { grip = e.clientX; pull = 0; canvas.setPointerCapture(e.pointerId); } });
    canvas.addEventListener('pointermove', e => {
      if (!cam) return;
      if (grip !== null) { const d = e.clientX - grip; if (dragged || Math.abs(d) > 4) { dragged = true; grip = e.clientX; want = home = null; idle = -3; away = false; pull -= d * 0.7; } return; }
      const [X, Y] = under(e), what = hit(X, Y); canvas.style.cursor = what === 'her' ? 'grab' : what || Y > at(0, 0, 0.1)[1] ? 'pointer' : '';
    });
    for (const n of ['pointerup', 'pointercancel']) canvas.addEventListener(n, () => { grip = null; });
    addEventListener('keydown', e => { if (root.hidden || !(KEYS[e.code] || SPIN[e.code]) || e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.('nav')) return; e.preventDefault(); held.add(e.code); });
    addEventListener('keyup', e => held.delete(e.code)); addEventListener('blur', () => held.clear());
    for (const b of root.querySelectorAll('[data-go]')) b.onclick = () => use(b.dataset.go);
    root.querySelector('[data-act=up]').onclick = () => leave();
    buttons();
    (async () => { for (const n of ['desk', 'write', 'sit', 'lie']) await Figure.film(n, false); const f = await Figure.film('idle', false); f.most = 16; gestures = f; })().catch(err => console.error(err));
  }

  return { init, frame, leave() { held.clear(); grip = null; }, go, use, up: leave, get state() { return { mode, x, z, h, c: pose?.p ?? null, cam, shown: (pose || Steps.ring[i])?.k, i: scene?.i, onward, shut, goal, queue, away, act: act?.i }; } };
})();
