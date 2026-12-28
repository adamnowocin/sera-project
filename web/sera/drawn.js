// The room made of curves with Sera living in it: she stands, walks to the desk and sits down, walks to the sofa and lies down. Every drawing of her is curves too, so the view can be zoomed while she moves.
window.Drawn = (() => {
  const { W, H, FLOOR, at, scale, FILMS, VIEW, ZOOM, BREATH, shade } = RoomSet, { page, same, put, eye, Eyes } = Vector, { clamp, smooth } = Figure;
  const MOST = 20, BUDGET = 8, WARM = 3, FPS = 24, SPARE = 0.3, HOME = [-0.62, 1.82], SCENES = { desk: ['desk', 'write'], sofa: ['sit', 'lie'] };
  // Where the pen lies on the desk; the drawings from moves.pen on have it in her hand.
  const PEN = [283, 571, 340, 585];
  // How fast she takes a film back, and how fast she comes out of the writing.
  const BACK = { desk: 1.7, write: 1.7, sit: 1.6, lie: 2.2 }, UNWRITE = 2.5;
  let root, alone, canvas, g, pointer, note, sets, room, pen, body, face, view, eyes, moves, base, sharp, job, cover = 1, her, shown = '';
  // Where she is or was last (spot), where she is wanted, and what she does: a way (its drawings, and the one shown) or a scene.
  let spot = 'home', want = 'home', way = null, scene = null, came = null, enter = 0, left = 0, calm = 0, auto = true, cam, aim;
  const art = {}, open = new Map();

  // What lies under a drawing and is the same in many: her boots on the floor.
  function laid(name, x, y) {
    const [a, b, , , , shapes] = JSON.parse(art[name]), dx = (a - x) * moves.unit, dy = (b - y) * moves.unit;
    return shapes.map(([c, d]) => [c, d.replace(/M(-?\d+) (-?\d+)/g, (_, p, q) => `M${+p + dx} ${+q + dy}`)]);
  }
  // How a drawing goes on to its neighbour: a net of knots, smooth between them. Each knot is written as the step from the one before it.
  function net(q) {
    if (!q) return null;
    const [x, y, n, m, ...k] = q; let most = 0; for (let i = 1; i < k.length; i++) k[i] += k[i - 1]; for (const v of k) most = Math.max(most, Math.abs(v));
    return { x, y, n, m, most, k: Float32Array.from(k), all: n * m };
  }
  function pull(q, x, y) {
    const u = (x - q.x) / moves.net, v = (y - q.y) / moves.net, i = clamp(Math.floor(u), 0, q.n - 4), j = clamp(Math.floor(v), 0, q.m - 4), s = u - i, t = v - j, S = 1 - s, T = 1 - t;
    const a = [S * S * S / 6, (3 * s * s * s - 6 * s * s + 4) / 6, (3 * S * S * S - 6 * S * S + 4) / 6, s * s * s / 6], b = [T * T * T / 6, (3 * t * t * t - 6 * t * t + 4) / 6, (3 * T * T * T - 6 * T * T + 4) / 6, t * t * t / 6];
    let X = 0, Y = 0; for (let r = 0, at = j * q.n + i; r < 4; r++, at += q.n) for (let c = 0; c < 4; c++) { const w = a[c] * b[r]; X += w * q.k[at + c]; Y += w * q.k[at + c + q.all]; }
    return [X, Y];
  }
  // The points of a shape, each in its own place, and how far each of them goes on the way to the drawing before and to the one after.
  const points = p => p.curves ||= p[1].split('z').filter(Boolean).map(s => {
    const v = s.match(/-?\d+/g).map(Number); let [x, y] = v;
    for (let i = 2; i < v.length; i += 6) { for (let j = 0; j < 6; j += 2) { v[i + j] += x; v[i + j + 1] += y; } x = v[i + 4]; y = v[i + 5]; }
    return v;
  });
  const goes = (d, p) => p.goes ||= d.ways.map(q => q && points(p).map(v => { const o = new Float32Array(v.length); for (let i = 0; i < v.length; i += 2) [o[i], o[i + 1]] = pull(q, v[i], v[i + 1]); return o; }));
  // A drawing of her, unpacked: its corner and its size in the pixels of the film, and its shapes. The paths are made when they are drawn, or a few at a time before that.
  function drawing(key) {
    let d = open.get(key);
    if (d) { open.delete(key); open.set(key, d); return d; }
    if (!art[key]) return null;
    if (art[key][0] !== '[') return drawing(art[key]);
    const [x, y, k, w, h, shapes, under = [], ways = []] = JSON.parse(art[key]), still = under.flatMap(name => laid(name, x, y)); for (const p of still) p.still = true;
    d = { x, y, k, w, h, shapes: [...still, ...shapes], unit: moves.unit, ways: ways.map(net) }; d.reach = Math.max(0, ...d.ways.map(q => q ? q.most : 0)) / d.unit;
    open.set(key, d); if (open.size > 40) open.delete(open.keys().next().value);
    return d;
  }
  const next = () => {
    if (way) return way.list.slice(way.i + 1, way.i + 5).map(q => `walk/${q[0]}`);
    if (scene) { const on = ahead() ? 1 : -1; return [1, 2, 3, 4].map(n => scene.list[scene.i + n * on]?.key).filter(Boolean); }
    return [];
  };
  function warm() {
    const until = performance.now() + WARM;
    for (const key of next()) { const d = drawing(key); if (d && !d.warm) { for (const p of d.shapes) { p.path ||= new Path2D(p[1]); if (d.reach && !p.still && !App.still) goes(d, p); if (performance.now() > until) return; } d.warm = true; } }
  }

  const films = name => SCENES[name].flatMap(film => moves.films[film].hold.map((n, k) => ({ key: `${film}/${k}`, film, k, ms: n * 1000 / FPS })));
  // At which step a way leaves one scene and joins the other.
  const join = (from, to) => moves.join[`${from}-${to}`] || [0, 0];
  // A scene goes back when she is wanted elsewhere, but one that has not come as far as the step at which she leaves it goes on to that step.
  const ahead = () => want === spot || scene.i < join(spot, want)[0];
  // What comes after the drawing she is in; false when she stays in it.
  function onward() {
    if (way) {
      if (way.i < way.list.length - 1) { left += way.list[++way.i][4]; return true; }
      enter = join(spot, way.to)[1]; spot = way.to; came = way.list[way.i].slice(5); way = null; return true;
    }
    if (scene) {
      const { list, loop } = scene, last = list.length - 1;
      if (want === spot) { if (scene.i < last) scene.i++; else if (loop) scene.i = loop; else return false; }
      else if (scene.i === join(spot, want)[0]) { scene = null; return true; }
      else if (ahead()) scene.i++;
      // Out of the writing by the shorter way: to its beginning or to its end, which are the same drawing.
      else if (loop && scene.i > loop && scene.i - loop > list.length - scene.i) scene.i = scene.i === last ? loop : scene.i + 1;
      else scene.i--;
      left += list[scene.i].ms; return true;
    }
    if (want !== spot && !enter) {
      const list = moves?.ways[`${spot}-${want}`]; if (!list || !list.every(q => art[`walk/${q[0]}`])) return false;
      way = { list, i: 0, to: want }; left += list[0][4]; return true;
    }
    if (!SCENES[spot] || !moves) return false;
    const list = films(spot); if (!list.every(q => art[q.key])) return false;
    scene = { list, i: enter, from: enter, came, loop: spot === 'desk' && moves.films.desk.hold.length }; left += list[enter].ms; enter = 0; return true;
  }
  function live(dt) {
    if (App.still && moves && (want !== spot || (SCENES[spot] && !scene))) {
      const list = SCENES[want] && films(want); if (list && !list.every(q => art[q.key])) return;
      spot = want; way = null; scene = list && { list, i: want === 'desk' ? moves.films.desk.hold.length : list.length - 1 }; if (scene) scene.loop = want === 'desk' && scene.i; left = 0; return;
    }
    if (App.still) return;
    calm += ((want === spot ? 1 : 0) - calm) * (1 - Math.exp(-dt * 6));
    left -= dt * 1000 * (scene && want !== spot ? scene.loop && scene.i > scene.loop ? UNWRITE : BACK[scene.list[scene.i].film] : 1);
    for (let n = 0; left <= 0 && n < 9; n++) if (!onward()) { left = 0; break; }
  }

  // The drawing she is in now: what to paint, its place in the room, the shadows under her and the middle of the camera.
  function now(time) {
    const walk = (k, m, x, z, u = x, v = z) => {
      const d = drawing(`walk/${k}`), s = scale(z) / moves.metre, [X, Y] = at(x, 0, z);
      return { key: `walk/${k}`, d, to: { s: d.k * s, x: X + (m ? -d.x : d.x) * s, y: Y + d.y * s, flip: !!m }, spots: [[u, v, 0.34, 0.13, 0.42]], x, z };
    };
    if (way) return walk(...way.list[way.i].filter((_, n) => n !== 4));
    const [x, z] = moves ? moves.spots[spot] : HOME;
    if (scene) {
      const under = ahead() ? scene.came || [x, z] : moves.ways[`${spot}-${want}`][0].slice(5);
      const { key, film, k } = scene.list[scene.i], [q, X, Y] = FILMS[film], d = drawing(key), n = moves.films[film].hold.length, from = ahead() ? scene.from || 0 : join(spot, want)[0], fade = 1 - smooth(from, from + 9, scene.i);
      const deep = film === 'lie' && calm > 0.02 && !App.still ? calm * smooth(n - BREATH.slow, n - BREATH.slow / 2 + 1, k) : 0, beat = deep ? Math.floor(time * 12) : 0;
      const spots = moves.films[film].soles[k].map(([a, b, r]) => { const [u, v] = RoomSet.ground(a / q + X, b / q + Y - 2); return [u, v, (r / q + 7) / scale(v), 0.075, 0.5 * (1 - fade)]; });
      return { key, d, film, beat, u: d.reach ? between() : 0, held: film === 'write' || (film === 'desk' && k >= moves.pen), air: beat ? Figure.air(beat / 12, deep, BREATH.lying) : null, to: { s: d.k / q, x: X + d.x / q, y: Y + d.y / q }, spots: [...(fade ? [[...under, 0.3, 0.13, 0.42 * fade]] : []), ...spots] };
    }
    if (spot !== 'home') return walk(...moves.stand[spot], x, z);
    const up = App.still ? 0 : (Math.sin(time * 1.7) * 0.5 + 0.5) * BREATH.rise * scale(z) / 700;
    return { key: 'stand', d: { ...sets.sera, k: 1, w: body.w / body.s, h: body.h / body.s }, to: body, up, spots: [[x, z, 0.34, 0.13, 0.42]], x, z };
  }

  // Between two drawings the one that is nearer is on its way: from half way after the one before (-) to half way to the one after (+). The way is counted in pictures of the film.
  function between() {
    const { list, i } = scene, { film, ms } = list[i], gap = n => list[i + n]?.film === film ? (ms + list[i + n].ms) / 2 : 0, on = ahead(), pace = 1000 / FPS * (want === spot ? 1 : scene.loop && i > scene.loop ? UNWRITE : BACK[film]);
    if (App.still) return 0;
    const gone = Math.min(ms, (Math.floor((ms - left) / pace + 1e-6) + 0.5) * pace), t = (on ? gone : ms - gone) - ms / 2, to = gap(t < 0 ? -1 : 1);
    return to ? Math.round(t / to * 1000) / 1000 : 0;
  }
  // The curves as they are now: on the way to the next drawing, and near her chest and her belly raised by her breath.
  function shape(d, u, air) {
    if (!air && !u) { if (d.bent) for (const p of d.shapes) p.now = null; d.bent = false; return; }
    d.bent = true;
    const { chest, belly, at: { chest: [cx, cy, cw, ch], belly: [bx, by, bw, bh] } } = air || { at: { chest: [], belly: [] } }, k = d.k / d.unit, before = u * (u - 1) / 2, after = u * (u + 1) / 2;
    const high = (x, y, a = chest, b = belly) => a * Math.exp(-(((x - cx) / cw) ** 2) - ((y - cy) / ch) ** 2) + b * Math.exp(-(((x - bx) / bw) ** 2) - ((y - by) / bh) ** 2);
    for (const p of d.shapes) {
      if (air) p.near ??= !p.still && points(p).some(v => v.some((x, i) => i % 2 === 0 && high(d.x + x * k, d.y + v[i + 1] * k, 1, 1) > 0.02));
      const rises = air && p.near, [a, b] = u && !p.still ? goes(d, p) : []; if (!rises && !a && !b) { p.now = null; continue; }
      const path = p.now = new Path2D();
      points(p).forEach((v, n) => {
        const q = a?.[n], r = b?.[n], w = v.slice(); if (q) for (let i = 0; i < w.length; i++) w[i] += before * q[i]; if (r) for (let i = 0; i < w.length; i++) w[i] += after * r[i];
        if (rises) for (let i = 0; i < w.length; i += 2) w[i + 1] -= high(d.x + w[i] * k, d.y + w[i + 1] * k) / k;
        path.moveTo(w[0], w[1]); for (let i = 2; i < w.length; i += 6) path.bezierCurveTo(w[i], w[i + 1], w[i + 2], w[i + 3], w[i + 4], w[i + 5]); path.closePath();
      });
    }
  }

  const seen = v => [v.x, v.y, v.x + canvas.width / v.k, v.y + canvas.height / v.k];
  // She is painted on a page of her own, as sharp as the view needs, and only when she or the view has changed. While the view moves, more of her is painted than is seen, and what there is serves as long as it covers the view.
  function figure(q) {
    const { d, to } = q, w = d.w * to.s, x0 = to.flip ? to.x - w : to.x, far = (d.reach || 0) * to.s / 2, up = q.air ? (q.air.chest + q.air.belly) * to.s / d.k : 0, box = [x0 - far, to.y - far - up, x0 + w + far, to.y + d.h * to.s + far], v = view.now, end = auto ? shot() : v, a = seen(v), b = seen(end), k = Math.max(v.k, end.k);
    const within = m => [0, 1, 2, 3].map(i => i < 2 ? Math.max(box[i], Math.min(a[i], b[i]) - m[i]) : Math.min(box[i], Math.max(a[i], b[i]) + m[i - 2])); let part = within([0, 0]); if (part[2] <= part[0] || part[3] <= part[1]) return null;
    const key = `${q.key}/${q.beat || 0}/${q.u || 0}`, fits = her?.key === key && [0, 1, 2, 3].every(i => i < 2 ? her.part[i] <= part[i] + 0.01 : her.part[i] >= part[i] - 0.01);
    if (fits && her.k > k * 0.98 && her.k < k * 1.6) return her;
    if (!auto && view.still < 0.09) { if (fits && her.k > k * 0.4) return her; part = within([canvas.width / k * SPARE, canvas.height / k * SPARE]); }
    const c = her?.canvas || page(1, 1), W_ = Math.ceil((part[2] - part[0]) * k) + 1, H_ = Math.ceil((part[3] - part[1]) * k) + 1; if (c.width < W_ || c.height < H_) { c.width = Math.max(c.width, W_); c.height = Math.max(c.height, H_); }
    const p = c.getContext('2d'); p.setTransform(1, 0, 0, 1, 0, 0); p.clearRect(0, 0, c.width, c.height);
    if (d.x !== undefined) shape(d, q.u || 0, q.air);
    for (const _ of put(p, d, { ...to, s: to.s }, { x: part[0], y: part[1], k, w: W_, h: H_ })) { /* all at once */ }
    return her = { key, canvas: c, part, k, w: W_, h: H_ };
  }

  // Above her chest the standing drawing is lifted, below her hips it stays, and between them it is drawn a little longer.
  function lay(p, up, foot) {
    const { canvas: c, part: [x, y], k, w, h } = p, put = (a, b, to, high) => { a = clamp(a, 0, h); b = clamp(b, 0, h); if (b > a) g.drawImage(c, 0, a, w, b - a, x, to, w / k, high); };
    if (!up) { g.drawImage(c, 0, 0, w, h, x, y, w / k, h / k); return; }
    const [a, b] = BREATH.chest.map(v => clamp(Math.round((foot + v * body.metre - y) * k), 0, h));
    put(b, h, y + b / k, (h - b) / k); put(a, Math.min(b + 2, h), y + a / k - up, (Math.min(b + 2, h) - a) / k + up); put(0, Math.min(a + 2, h), y - up, Math.min(a + 2, h) / k);
  }

  // The camera shows as much of the room as fits and follows her; at the desk and at the sofa it comes closer.
  function shot(film = scene?.list[scene.i].film) {
    const v = VIEW[film], w = canvas.width, h = canvas.height, k = v ? clamp(Math.min(w / (v[2] - v[0]), h / (v[3] - v[1])), cover, cover * ZOOM) : cover;
    const [x, z] = way ? way.list[way.i].slice(2) : moves ? moves.spots[spot] : HOME, [X, Y] = v ? [(v[0] + v[2]) / 2, (v[1] + v[3]) / 2] : (() => { const [a, b] = at(x, 0, z), s = scale(z); return [a, Math.min(b - s * 0.8, b - s * 1.8 + h / 2 / k)]; })();
    return view.settle({ k, x: X - w / 2 / k, y: Y - h / 2 / k });
  }
  const middle = ({ x, y, k }) => ({ x: x + canvas.width / 2 / k, y: y + canvas.height / 2 / k, k });
  function follow(dt) {
    const to = middle(shot()); if (!cam || App.still) { cam = { ...to }; aim = { ...to }; }
    const e = 1 - Math.exp(-dt * 4.5);
    for (const [q, t] of [[aim, to], [cam, aim]]) { q.x += (t.x - q.x) * e; q.y += (t.y - q.y) * e; q.k *= (t.k / q.k) ** e; if (Math.abs(Math.log(t.k / q.k)) < 1e-4 && Math.hypot(t.x - q.x, t.y - q.y) * q.k < 0.05) Object.assign(q, t); }
    view.now = view.settle({ k: cam.k, x: cam.x - canvas.width / 2 / cam.k, y: cam.y - canvas.height / 2 / cam.k });
  }
  function manual() { if (auto) { auto = false; buttons(); } }
  function track(on) { auto = on; if (auto && view.now) { view.way = null; cam = middle(view.now); aim = { ...cam }; } buttons(); }
  // What a point of the picture is for. Where the room is alone on the screen (scene.js) and has no buttons to see, the floor calls her back and the camera with her.
  const target = p => { const q = view.room(p); return RoomSet.thing(...q) || (alone && (want !== 'home' || !auto) && q[1] > at(0, 0, FLOOR[2])[1] ? 'home' : null); };

  // The room: the whole of it once, and the close view when it is needed; on her way it is made before she gets there.
  function work() {
    if (!job) {
      const to = auto ? shot(way && SCENES[way.to]?.[0] || undefined) : view.now;
      if (!base) job = begin({ x: 0, y: 0, k: cover }, page(Math.ceil(W * cover), Math.ceil(H * cover)));
      else if (to.k > cover * 1.04 && !same(sharp?.view, to) && (auto || view.still > 0.09 || !sharp || Math.abs(Math.log(to.k / sharp.view.k)) > 0.7)) job = begin({ ...to }, sharp?.spare || page(canvas.width, canvas.height));
    }
    if (!job) return;
    const until = performance.now() + BUDGET; let done;
    do done = job.steps.next().done; while (!done && performance.now() < until);
    if (!done) return;
    if (base) { const old = sharp; sharp = job; sharp.spare = old?.canvas; } else base = job;
    job = null; shown = '';
  }
  function begin(v, c) { const p = c.getContext('2d'); p.setTransform(1, 0, 0, 1, 0, 0); p.fillStyle = '#2a1d18'; p.fillRect(0, 0, c.width, c.height); return { canvas: c, view: v, steps: put(p, room, { s: W / room.size[0], x: 0, y: 0 }, v) }; }

  function frame(dt, time, resized) {
    if (resized || !view.now) { view.least = Math.min(canvas.width / W, canvas.height / H); cover = Math.max(canvas.width / W, canvas.height / H); base = sharp = job = her = cam = view.way = null; shown = ''; if (view.now) view.now = view.settle(view.now); }
    live(dt); if (auto) follow(dt); view.step(dt); work(); if (!base) return;
    const q = now(time), v = view.now, { x, y, k } = v;
    eyes.step(dt, q.key === 'stand' && performance.now() - pointer.at < 6000 ? Eyes.toward(face, ...view.room([pointer.x, pointer.y])) : [0, 0], q.key === 'stand');
    const p = figure(q), key = [x, y, k, q.key, q.beat, q.u, q.to.x, q.to.y, q.up?.toFixed(3), eyes.look, eyes.shut, p?.k, p?.part].join(); if (key !== shown) {
      shown = key; g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = '#2a1d18'; g.fillRect(0, 0, canvas.width, canvas.height); g.imageSmoothingQuality = 'high';
      for (const l of sharp && k > cover * 1.02 ? [base, sharp] : [base]) { const s = k / l.view.k; g.setTransform(s, 0, 0, s, (l.view.x - x) * k, (l.view.y - y) * k); g.drawImage(l.canvas, 0, 0); }
      if (!q.held) for (const _ of put(g, pen, { s: W / pen.size[0], x: 0, y: 0 }, v)) { /* all at once */ }
      g.setTransform(k, 0, 0, k, -x * k, -y * k); for (const s of q.spots) shade(g, ...s);
      if (p) lay(p, q.up, q.up ? at(q.x, 0, q.z)[1] : 0);
      if (q.key === 'stand') for (const e of sets.sera.eyes) eye(g, e, { s: body.s, x: body.x, y: body.y - q.up }, v, eyes);
    }
    warm(); note.hidden = !(want !== spot || (SCENES[spot] && !scene)) || !!way || left > 0 || !!(moves && Object.keys(art).length >= moves.count);
  }

  function buttons() {
    for (const b of root.querySelectorAll('[data-go]')) b.setAttribute('aria-pressed', b.dataset.go === want);
    root.querySelector('[data-act=follow]')?.setAttribute('aria-pressed', auto);
  }
  // Turned back on the way, she goes on from where she is.
  function go(to) {
    const on = scene && ahead(); want = to; if (scene && on !== ahead()) left = clamp(scene.list[scene.i].ms - left, 0, scene.list[scene.i].ms);
    if (alone && !auto) track(true); else buttons();
  }

  async function init(section, p) {
    root = section; alone = 'alone' in root.dataset; pointer = p; canvas = root.querySelector('canvas'); g = canvas.getContext('2d'); note = root.querySelector('.caption p');
    sets = await Vector.load(); const lying = ([, , ...box]) => box.every((b, i) => { const c = b / sets.room.unit * W / sets.room.size[0]; return i < 2 ? c >= PEN[i] : c <= PEN[i]; }), part = v => ({ ...sets.room, shapes: sets.room.shapes.filter(q => lying(q) === v) }); pen = part(true); room = part(false); body = Vector.body({ ...sets.sera, at: HOME }); body.metre = scale(HOME[1]) / 700; face = [body.x + 520 * body.s, body.y + 420 * body.s, 1100 * body.s, 1000 * body.s];
    view = new Vector.View(canvas, MOST); eyes = new Eyes();
    view.listen({ touched: manual, cursor: p => view.now && target(p) ? 'pointer' : '', click: p => { const what = target(p); if (what) go(what); } });
    for (const b of root.querySelectorAll('[data-go]')) b.onclick = () => go(b.dataset.go);
    for (const b of root.querySelectorAll('[data-zoom]')) b.onclick = () => view.by(+b.dataset.zoom);
    const camera = root.querySelector('[data-act=follow]'); if (camera) camera.onclick = () => track(!auto);
    buttons();
    (async () => {
      await App.script('data/moves.js'); moves = window.MOVES; window.MOVES = null;
      for (const file of moves.files) { await App.script(`data/${file}`); Object.assign(art, window.ART); window.ART = null; }
    })().catch(err => { console.error(err); note.textContent = 'The drawings did not load. Please refresh the page.'; });
  }

  return { init, frame, leave() { view?.leave(); }, go, get state() { return view && { view: view.now, spot, want, way: way?.i, scene: scene?.i, film: scene?.list[scene.i].key, auto, loaded: Object.keys(art).length, all: moves?.count, busy: !!job || !base || !!view.way, shut: eyes.shut, look: eyes.look, page: her && [her.key, her.w, her.h, her.k] } || {}; } };
})();
