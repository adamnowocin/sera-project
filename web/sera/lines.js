// The room and standing Sera as curves (SVG paths and ellipses), beside pictures of the same drawings. However close, the curves stay sharp.
window.Lines = (() => {
  const { W, H } = RoomSet, { page, same, put, eye, Eyes } = Vector, { clamp } = Figure, MOST = 45, BUDGET = 9, GRAB = 26, VIEWS = { whole: [0, 0, W, H], face: null, hand: null, shelf: [322, 330, 330, 250] };
  let root, canvas, g, pointer, sets, body, view, eyes, cut = 0.5, whole = false, bare = false, base, sharp, job, shown = '', face;

  const thin = () => bare ? 1.4 * root.dpr : 0, shade = c => RoomSet.shade(c, ...sets.sera.at, 0.34, 0.13, 0.42);
  function* scene(c, at) {
    c.setTransform(1, 0, 0, 1, 0, 0); c.fillStyle = bare ? '#f6f3ec' : '#2a1d18'; c.fillRect(0, 0, canvas.width, canvas.height);
    yield* put(c, sets.room, { s: W / sets.room.size[0], x: 0, y: 0 }, at, thin());
    if (!bare) { c.setTransform(at.k, 0, 0, at.k, -at.x * at.k, -at.y * at.k); shade(c); }
    yield* put(c, sets.sera, body, at, thin());
  }
  function start(at) { const c = (base && sharp && sharp !== base && sharp.spare) || page(canvas.width, canvas.height); return { canvas: c, view: at, steps: scene(c.getContext('2d'), at) }; }

  function live(dt) {
    const v = view.now, free = whole || cut * canvas.width < (face[0] - v.x) * v.k, near = free && performance.now() - pointer.at < 6000;
    eyes.step(dt, near ? Eyes.toward(face, ...view.room([pointer.x, pointer.y])) : [0, 0], free);
  }

  function work() {
    if (!job) { if (!base) job = start(view.fit(VIEWS.whole)); else if (!same(sharp.view, view.now) && (view.still > 0.09 || Math.abs(Math.log(view.now.k / sharp.view.k)) > 0.7)) job = start({ ...view.now }); }
    if (!job) return;
    const until = performance.now() + BUDGET; let done;
    do done = job.steps.next().done; while (!done && performance.now() < until);
    if (!done) return;
    const old = sharp; sharp = job; job = null; if (!base) base = sharp; if (old && old !== base) sharp.spare = old.canvas;
    shown = '';
  }

  function frame(dt, time, resized) {
    if (resized || !view.now) {
      root.dpr = canvas.width / canvas.clientWidth; const tall = canvas.height * W > canvas.width * H * 1.2; view.least = Math.min(canvas.width / W, canvas.height / H); base = sharp = job = view.way = null;
      view.now = view.now ? view.settle(view.now) : tall ? view.fit([face[0] - 150, 180, face[2] + 300, 860]) : view.fit(VIEWS.whole);
    }
    view.step(dt); live(dt); work();
    const { x, y, k } = view.now, key = [x, y, k, cut, whole, bare, eyes.look, eyes.shut].join(); if (key === shown || !base) return; shown = key;
    const X = whole ? 0 : Math.round(cut * canvas.width), w = canvas.width, h = canvas.height;
    g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = bare ? '#f6f3ec' : '#2a1d18'; g.fillRect(0, 0, w, h); g.imageSmoothingQuality = 'high';
    g.save(); g.beginPath(); g.rect(X, 0, w - X, h); g.clip();
    for (const l of new Set([base, sharp])) { const q = k / l.view.k; g.setTransform(q, 0, 0, q, (l.view.x - x) * k, (l.view.y - y) * k); g.drawImage(l.canvas, 0, 0); }
    for (const e of sets.sera.eyes) eye(g, e, body, view.now, eyes, thin());
    g.restore();
    if (whole) return;
    g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.beginPath(); g.rect(0, 0, X, h); g.clip(); g.setTransform(k, 0, 0, k, -x * k, -y * k);
    g.drawImage(sets.room.image, 0, 0, W, H); shade(g); g.drawImage(sets.sera.image, body.x, body.y, body.w, body.h); g.restore();
    handle(X, h);
  }

  function handle(X, h) {
    const r = root.dpr, y = h / 2; g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = '#f6f3ec'; g.fillRect(X - 1.5 * r, 0, 3 * r, h);
    g.beginPath(); g.arc(X, y, 20 * r, 0, 7); g.fill(); g.strokeStyle = '#222736'; g.lineWidth = 2.4 * r; g.lineCap = g.lineJoin = 'round';
    for (const s of [-1, 1]) { g.beginPath(); g.moveTo(X + s * 5 * r, y - 6 * r); g.lineTo(X + s * 11 * r, y); g.lineTo(X + s * 5 * r, y + 6 * r); g.stroke(); }
    g.font = `600 ${15 * r}px "Avenir Next", "Segoe UI", Roboto, sans-serif`; g.textBaseline = 'middle';
    for (const [word, s] of [['picture', -1], ['lines', 1]]) { const w = g.measureText(word).width + 20 * r, x = s < 0 ? X - w - 10 * r : X + 10 * r; g.fillStyle = 'rgba(34,39,54,.86)'; g.beginPath(); g.roundRect(x, 12 * r, w, 28 * r, 4 * r); g.fill(); g.fillStyle = '#f6f3ec'; g.fillText(word, x + 10 * r, 26.5 * r); }
  }

  function listen() {
    const grip = p => !whole && Math.abs(p[0] - cut * canvas.width) < GRAB * root.dpr;
    view.listen({ take: grip, drag: p => { cut = clamp(p[0] / canvas.width, 0.03, 0.97); }, cursor: p => grip(p) ? 'ew-resize' : 'grab', key: (e, d) => { if (!d || !e.shiftKey) return false; cut = clamp(cut + d[0] * 0.04, 0.03, 0.97); return true; } });
    for (const b of root.querySelectorAll('[data-see]')) b.onclick = () => view.go(view.fit(VIEWS[b.dataset.see]));
    for (const b of root.querySelectorAll('[data-zoom]')) b.onclick = () => view.by(+b.dataset.zoom);
    const press = (name, set) => { const b = root.querySelector(`[data-act=${name}]`); b.onclick = () => { const on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', on); set(on); }; };
    press('only', on => { whole = on; }); press('bare', on => { bare = on; base = sharp = job = null; shown = ''; });
  }

  async function init(section, at) {
    root = section; pointer = at; canvas = root.querySelector('canvas'); g = canvas.getContext('2d');
    sets = await Vector.load();
    await Promise.all(Object.values(sets).map(async s => { s.image ||= await Figure.picture(s.picture); s.picture = null; }));
    body = Vector.body(sets.sera); view = new Vector.View(canvas, MOST); eyes = new Eyes();
    const box = (a, b, c, d) => [body.x + a * body.s, body.y + b * body.s, c * body.s, d * body.s]; face = box(520, 420, 1100, 1000); VIEWS.face = face; VIEWS.hand = box(-225, 3450, 760, 800);
    listen();
  }

  return { init, frame, leave() { view?.leave(); }, get state() { return view && { view: view.now, cut, whole, bare, look: eyes.look, shut: eyes.shut, busy: !!job || !!view.way || !same(sharp?.view, view.now), zoom: view.now && view.now.k / view.least } || {}; } };
})();
