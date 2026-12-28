// Shapes made of curves (SVG paths and ellipses) on a canvas, and a view of the room that can be zoomed. However close, the curves stay sharp.
const Vector = (() => {
  const { W, H } = RoomSet, { clamp } = Figure;
  const page = (w, h) => Object.assign(document.createElement('canvas'), { width: Math.max(1, w), height: Math.max(1, h) });
  const same = (a, b) => a && b && a.x === b.x && a.y === b.y && a.k === b.k;
  const ellipse = ([x, y, w, h, turn]) => { const p = new Path2D(); p.ellipse(x, y, w, h, turn * Math.PI / 180, 0, 7); return p; };

  let sets;
  // The room and standing Sera (data/lines.js), kept for both tabs that show them.
  const load = () => sets ||= App.script('data/lines.js').then(() => { const s = window.LINES; window.LINES = null; return s; }).catch(err => { sets = null; throw err; });

  // Shapes as they come: colour or gradient, path, box. Drawn a few at a time, from the back to the front, where the page (its corner and its size) shows them.
  // to: size and corner of the drawing in the room; flip: mirrored about its own zero. line: only the outlines, that wide.
  function* put(c, { shapes, unit }, { s, x, y, flip }, at, line = 0) {
    const k = s / unit, w = at.w ?? c.canvas.width, h = at.h ?? c.canvas.height, tiny = 0.4 / (k * at.k), Y0 = (at.y - y) / k, Y1 = Y0 + h / at.k / k, a = (at.x - x) / k, b = a + w / at.k / k, [X0, X1] = flip ? [-b, -a] : [a, b]; let n = 0;
    for (const p of shapes) {
      if (p.length > 2 && (p[4] < X0 || p[2] > X1 || p[5] < Y0 || p[3] > Y1 || Math.max(p[4] - p[2], p[5] - p[3]) < tiny)) continue;
      const path = p.now || (p.path ||= new Path2D(p[1])), plain = typeof p[0] === 'string';
      c.setTransform(flip ? -at.k * k : at.k * k, 0, 0, at.k * k, (x - at.x) * at.k, (y - at.y) * at.k);
      if (line) { c.strokeStyle = plain ? p[0] : p[0][4]; c.lineWidth = line / (at.k * k); c.stroke(path); }
      else {
        if (!plain && !p.ramp) { const [x0, y0, x1, y1, from, to] = p[0]; p.ramp = c.createLinearGradient(x0, y0, x1, y1); p.ramp.addColorStop(0, from); p.ramp.addColorStop(1, to); }
        c.fillStyle = plain ? p[0] : p.ramp; c.fill(path, 'evenodd');
      }
      if (++n % 40 === 0) yield;
    }
  }

  // Standing Sera in the room: size and corner.
  function body({ size: [w, h], feet, metre, at: [x, z] }) { const s = RoomSet.scale(z) / metre, [X, Y] = RoomSet.at(x, 0, z); return { s, x: X - feet[0] * s, y: Y - feet[1] * s, w: w * s, h: h * s }; }

  // An eye is a pile of simple shapes. In a blink every point of the upper lashes and of the fold goes to its place in the drawing of her shut eye; what the lashes leave open shows the eye behind them.
  const NUMBER = /-?[\d.]+/g, values = d => d.match(NUMBER).map(Number);
  function between(p, shut) { p.from ||= values(p.d); p.to ||= values(p.shut); let i = 0; return p.d.replace(NUMBER, () => { const a = p.from[i], b = p.to[i++]; return (a + (b - a) * shut).toFixed(1); }); }
  function gap(e, d, shut) {
    const v = values(d), [a, b] = e.edge, rim = [], open = new Path2D(), rise = clamp((shut - 0.45) / 0.55, 0, 1) ** 1.5, [first, step, ...low] = e.bottom;
    for (let n = a; n < b; n++) for (let j = n > a ? 1 : 0; j <= 12; j++) { const t = j / 12, s = 1 - t, at = k => s ** 3 * v[6 * n + k] + 3 * s * s * t * v[6 * n + k + 2] + 3 * s * t * t * v[6 * n + k + 4] + t ** 3 * v[6 * n + k + 6]; rim.push([at(0) + 14 * e.outer, at(1) - 20]); }
    const over = x => { let i = rim.findIndex((p, n) => n && p[0] <= x); if (i < 1) i = rim.length - 1; const [p, q] = [rim[i - 1], rim[i]]; return p[1] + (q[1] - p[1]) * clamp((p[0] - x) / (p[0] - q[0] || 1), 0, 1); };
    const edge = (e.outer < 0 ? rim[rim.length - 1] : rim[0])[0], floor = [first - 60, ...low.map((_, i) => first + step * i), first + step * low.length + 60].map(x => e.outer < 0 ? Math.max(x, edge) : Math.min(x, edge));
    rim.forEach(p => open.lineTo(...p));
    floor.forEach((x, i) => { const y = low[clamp(i - 1, 0, low.length - 1)] + 14, o = over(x); open.lineTo(x, y + (o - y) * rise); });
    open.closePath(); return open;
  }
  function eye(c, e, to, at, { look, shut }, line = 0) {
    c.save(); const k = to.s * e.k * at.k; c.setTransform(k, 0, 0, k, (to.x + e.at[0] * to.s - at.x) * at.k, (to.y + e.at[1] * to.s - at.y) * at.k);
    const paint = (p, path) => { path ||= p.path ||= p.d ? new Path2D(p.d) : ellipse(p.e); if (line) { c.strokeStyle = p.fill; c.lineWidth = line / k; c.stroke(path); } else { c.fillStyle = p.fill; c.fill(path); } };
    const white = e.below.find(p => p.name === 'white'), round = e.iris.find(p => p.name === 'iris'), moved = new Map(shut ? e.above.filter(p => p.shut).map(p => [p, between(p, shut)]) : []);
    paint(e.below[0]); white.path ||= new Path2D(white.d);
    if (shut < 1) {
      c.save(); if (shut) c.clip(gap(e, moved.get(e.above[0]), shut));
      e.below.slice(1).forEach(p => paint(p)); c.clip(white.path); c.translate(look[0] * 62, look[1] * 34);
      for (const p of e.iris) { const inner = ['dim', 'light', 'glow'].includes(p.name); if (inner) { c.save(); c.clip(round.path ||= ellipse(round.e)); } paint(p); if (inner) c.restore(); }
      c.restore();
    }
    for (const p of e.above) if (p.shut || shut < 0.5) paint(p, moved.has(p) && new Path2D(moved.get(p)));
    c.restore();
  }

  // Her eyes in her own time: they follow a point of the room (or rest), and now and then she blinks.
  class Eyes {
    look = [0, 0]; shut = 0; wink = 3;
    step(dt, to, awake = true) {
      const s = App.still ? 1 : 1 - Math.exp(-dt * 14); this.look = this.look.map((v, i) => Math.abs(to[i] - v) < 0.004 ? to[i] : v + (to[i] - v) * s);
      this.wink -= dt; if (this.wink < -0.4) this.wink = 2.5 + Math.random() * 3.5;
      const t = -this.wink, down = t < 0.09 ? t / 0.07 : 1 - (t - 0.09) / 0.12, d = !awake || App.still ? 0 : clamp(down, 0, 1); this.shut = d * d * (3 - 2 * d);
    }
    // Where to look so that they meet a point; face: its box in the room.
    static toward([X, Y, w, h], x, y) { const dx = x - X - w / 2, dy = y - Y - h * 0.45, r = Math.hypot(dx, dy) || 1, d = Math.min(1, r / (w * 1.1)); return [dx / r * d, dy / r * d]; }
  }

  // What the canvas shows: the point of the room in its corner (x, y) and pixels per pixel of the room (k).
  class View {
    constructor(canvas, most) { Object.assign(this, { canvas, most, least: 1, now: null, way: null, still: 0, hands: new Map() }); }
    limit(k) { return clamp(k, this.least, this.least * this.most); }
    settle(v) {
      const k = this.limit(v.k), w = this.canvas.width / k, h = this.canvas.height / k;
      return { k, x: w >= W ? (W - w) / 2 : clamp(v.x, 0, W - w), y: h >= H ? (H - h) / 2 : clamp(v.y, 0, H - h) };
    }
    fit([x, y, w, h]) { const { width, height } = this.canvas, k = this.limit(Math.min(width / w, height / h)); return this.settle({ k, x: x + w / 2 - width / k / 2, y: y + h / 2 - height / k / 2 }); }
    zoom(by, X = this.canvas.width / 2, Y = this.canvas.height / 2) { const v = this.way || this.now, k = this.limit(v.k * by); return this.settle({ k, x: v.x + X / v.k - X / k, y: v.y + Y / v.k - Y / k }); }
    go(to) { this.way = App.still ? null : to; if (!this.way) this.now = to; }
    // The middle and the size change together, so the way there feels even.
    step(dt) {
      const { way, now } = this;
      if (way) {
        const s = 1 - Math.exp(-dt * 7), k = now.k * (way.k / now.k) ** s, a = 1 / now.k, b = 1 / way.k, t = Math.abs(a - b) < 1e-9 ? s : (a - 1 / k) / (a - b), v = { k, x: now.x + (way.x - now.x) * t, y: now.y + (way.y - now.y) * t };
        if (Math.abs(Math.log(way.k / v.k)) < 0.002 && Math.hypot(way.x - v.x, way.y - v.y) * v.k < 0.7) { this.now = way; this.way = null; } else this.now = v;
      }
      this.still = same(this.last, this.now) ? this.still + dt : 0; this.last = this.now;
    }
    spot(e) { const b = this.canvas.getBoundingClientRect(), r = this.canvas.width / b.width; return [(e.clientX - b.left) * r, (e.clientY - b.top) * r]; }
    room([X, Y]) { return [X / this.now.k + this.now.x, Y / this.now.k + this.now.y]; }
    // take(p): true when the hand is for something else than the room; then drag(p) gets it. touched(): the view was changed by hand. click(p): a press without a drag.
    listen({ take = () => false, drag, cursor = () => '', touched = () => {}, click, key = () => false }) {
      const { canvas, hands } = this; let taken = false, far = 0;
      const set = (v, slow) => { if (same(v, this.way || this.now)) return; if (slow) this.go(v); else { this.way = null; this.now = v; } touched(); };
      canvas.addEventListener('pointerdown', e => { const p = this.spot(e); if (!hands.size) { taken = take(p); far = 0; } hands.set(e.pointerId, p); canvas.setPointerCapture(e.pointerId); this.way = null; });
      canvas.addEventListener('pointermove', e => {
        const p = this.spot(e), was = hands.get(e.pointerId), v = this.now; if (!was) { canvas.style.cursor = cursor(p); return; }
        const o = [...hands].find(([id]) => id !== e.pointerId)?.[1]; hands.set(e.pointerId, p); far += Math.hypot(p[0] - was[0], p[1] - was[1]);
        if (taken) { drag(p); return; }
        if (far < 5 * canvas.width / canvas.clientWidth && !o) { hands.set(e.pointerId, was); far = Math.hypot(p[0] - was[0], p[1] - was[1]); return; }
        canvas.style.cursor = 'grabbing';
        if (!o) set(this.settle({ k: v.k, x: v.x - (p[0] - was[0]) / v.k, y: v.y - (p[1] - was[1]) / v.k }));
        else { const a = [(was[0] + o[0]) / 2, (was[1] + o[1]) / 2], b = [(p[0] + o[0]) / 2, (p[1] + o[1]) / 2], k = this.limit(v.k * Math.hypot(p[0] - o[0], p[1] - o[1]) / Math.max(20, Math.hypot(was[0] - o[0], was[1] - o[1]))); set(this.settle({ k, x: v.x + a[0] / v.k - b[0] / k, y: v.y + a[1] / v.k - b[1] / k })); }
      });
      canvas.addEventListener('pointerup', e => { if (!taken && far < 5 * canvas.width / canvas.clientWidth && hands.size === 1) click?.(this.spot(e), e); });
      for (const t of ['pointerup', 'pointercancel']) canvas.addEventListener(t, e => { hands.delete(e.pointerId); canvas.style.cursor = cursor(this.spot(e)); });
      canvas.addEventListener('wheel', e => { e.preventDefault(); const by = e.deltaY * (e.deltaMode ? 16 : 1); set(this.zoom(Math.exp(-clamp(by, -240, 240) * (e.ctrlKey ? 0.01 : 0.0022)), ...this.spot(e)), !e.ctrlKey); }, { passive: false });
      canvas.addEventListener('dblclick', e => set(this.zoom(2.5, ...this.spot(e)), true));
      canvas.addEventListener('keydown', e => {
        const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key], v = this.way || this.now;
        if (key(e, d)) { /* taken */ } else if (d) set(this.settle({ k: v.k, x: v.x + d[0] * canvas.width / v.k * 0.15, y: v.y + d[1] * canvas.height / v.k * 0.15 }), true);
        else if (e.key === '+' || e.key === '=') set(this.zoom(1.5), true); else if (e.key === '-') set(this.zoom(1 / 1.5), true); else if (e.key === '0') set(this.fit([0, 0, W, H]), true); else return;
        e.preventDefault();
      });
      this.by = n => set(this.zoom(n), true);
    }
    leave() { this.hands.clear(); }
  }

  return { page, same, load, put, body, eye, Eyes, View };
})();
