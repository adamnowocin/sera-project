// The drawings of the head: flat colours, shadows and lines as curves, and eyes built of ellipses.
const Drawing = (() => {
  let meta, data, unit, torso, pony;
  const INK = '#2a1819';

  async function load(b64) {
    const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
    const raw = new Uint8Array(await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
    const cut = raw.indexOf(10);
    const head = JSON.parse(new TextDecoder().decode(raw.subarray(0, cut)));
    ({ drawings: meta, unit, body: torso, tail: pony } = head);
    data = raw.subarray(cut + 1);
    Object.values(meta).forEach(m => reach(m.eyes));
    return head;
  }

  // How far each iris may go to the left and to the right, in its own half widths: its outline stays in the eye, and the wider eye does not leave the narrow one behind.
  function reach(eyes) {
    const free = eyes.map(e => [e.cx - e.x[0], e.x[1] - e.cx].map(w => Math.max(0.08, Math.min(0.62, w / e.rx - 1.05))));
    eyes.forEach((e, i) => {
      e.reach = free[i].map((r, s) => Math.min(r, 0.25 + Math.min(...free.map(f => f[s]))));
      e.far = Math.max(0, Math.min(1, (0.88 - e.rx / Math.max(...eyes.map(o => o.rx))) / 0.18));
    });
  }
  const across = (e, look) => e.cx + look.x * e.rx * e.reach[look.x > 0 ? 1 : 0];

  function polygon(p) {
    const path = new Path2D();
    for (let i = 0; i < p.length; i += 2) i ? path.lineTo(p[i] + 0.5, p[i + 1] + 0.5) : path.moveTo(p[0] + 0.5, p[1] + 0.5);
    path.closePath();
    return path;
  }

  const reader = o => () => { let n = 0, s = 0, b; do { b = data[o++]; n |= (b & 127) << s; s += 7; } while (b & 128); return n & 1 ? -(n + 1) / 2 : n / 2; };

  // Shifts of the grid points from one drawing towards the next.
  function shifts(at, grid) {
    const next = reader(at), out = new Float32Array((grid + 1) ** 2 * 2);
    for (let y = 0, i = 0; y <= grid; y++) for (let x = 0, u = 0, v = 0; x <= grid; x++) {
      u += next(); v += next();
      out[i++] = x % grid ? u / 4 : 0; out[i++] = y % grid ? v / 4 : 0;
    }
    return out;
  }

  // The curves are whole numbers, counted from the top of their own drawing.
  function own(g, top, then) { g.save(); g.translate(0, top); g.scale(1 / unit, 1 / unit); then(); g.restore(); }

  // What every lit colour of her body turns into where her chin casts its shadow.
  const SHADE = { '#f8f8f4': '#c7c6cc', '#f9f1df': '#d0bcab', '#ceaa7b': '#a5825c', '#cca877': '#a5825c', '#ffe1c7': '#dda290', '#3b4051': '#222838' };

  function fill(g, list, dim) {
    for (const p of list) {
      let color = p[0];
      if (typeof color !== 'string') { const [x0, y0, x1, y1, from, to] = color; color = g.createLinearGradient(x0, y0, x1, y1); color.addColorStop(0, from); color.addColorStop(1, to); }
      g.fillStyle = dim && SHADE[color] || color; g.fill(p[2] ||= new Path2D(p[1]), 'evenodd');
    }
  }

  // Her outline against the background is one smooth path; a dark line under the shapes closes what they leave open along it.
  function figure(g, m, dim) { const rim = new Path2D(m.rim); g.save(); g.clip(rim, 'evenodd'); g.strokeStyle = '#121319'; g.lineWidth = 5 * unit; g.stroke(rim); fill(g, m.shapes, dim); g.restore(); }

  // A head as it is without its front locks: what they covered is filled in on top.
  function paint(g, key) { const m = meta[key]; own(g, m.top, () => cut(g, m.cut.head, q => { figure(q, m); fill(q, m.patch); })); }

  // The neck between two lines, from under her head down to where the blouse closes.
  function neck(g, key) { const m = meta[key]; own(g, m.top, () => fill(g, m.neck)); }

  // Which part of a drawing is her head, her neck or her pony tail, as white on nothing.
  function part(g, key, name, color) { const m = meta[key]; if (m.cut[name]) own(g, m.top, () => { g.fillStyle = color; g.fill(new Path2D(m.cut[name]), 'evenodd'); }); }

  // Her pony tail lies behind the head on a sheet of its own, with one line all around it; or it is the whole one that slides along behind her neck.
  function tail(g, key) {
    if (!key) return own(g, 0, () => fill(g, pony.shapes));
    const m = meta[key], way = new Path2D(m.cut.gone);
    own(g, m.top, () => cut(g, m.cut.gone, q => { figure(q, m); fill(q, m.behind); q.strokeStyle = '#121319'; q.lineWidth = 14 * unit; q.lineJoin = 'round'; q.stroke(way); }));
  }

  // The front hair beside her face: three locks on either side, each between two curves that run from the row where they leave the head down to their tip.
  // They are drawn anew in every picture, half way between two drawings half way between their curves, so nothing about them ever jumps.
  const KNOTS = [0, 0.1, 0.22, 0.35, 0.48, 0.6, 0.72, 0.83, 0.92, 1], FINE = 44, ABOVE = -0.02, STEPS = Array.from({ length: FINE + 1 }, (_, i) => ABOVE + (1 - ABOVE) * i / FINE);
  const rise = (a, b, x) => { const k = Math.max(0, Math.min(1, (x - a) / (b - a))); return k * k * (3 - 2 * k); };
  const WEIGHTS = STEPS.map(u => {
    const n = KNOTS.length, i = Math.max(0, Math.min(n - 2, KNOTS.findIndex(k => k > u) < 0 ? n - 2 : KNOTS.findIndex(k => k > u) - 1)), h = KNOTS[i + 1] - KNOTS[i], t = Math.max(0, (u - KNOTS[i]) / h), w = new Float64Array(n);
    const slope = (k, q) => {
      if (!k || k === n - 1) { const a = k ? k - 1 : 0; w[a + 1] += q / (KNOTS[a + 1] - KNOTS[a]); w[a] -= q / (KNOTS[a + 1] - KNOTS[a]); return; }
      const a = KNOTS[k] - KNOTS[k - 1], b = KNOTS[k + 1] - KNOTS[k], p = b / (a + b), r = a / (a + b);
      w[k] += q * (p / a - r / b); w[k - 1] -= q * p / a; w[k + 1] += q * r / b;
    };
    w[i] += 2 * t ** 3 - 3 * t * t + 1; w[i + 1] += 3 * t * t - 2 * t ** 3; slope(i, (t ** 3 - 2 * t * t + t) * h); slope(i + 1, (t ** 3 - t * t) * h);
    if (u < 0) slope(0, u);
    return w;
  });
  const curve = (v, at) => WEIGHTS.map(w => { let x = 0; for (let k = 0; k < w.length; k++) x += w[k] * v[at + k]; return x; });

  // A lock goes on from the lines of the head right above it: at its top its own lines lie where those end and are as thick as they are there.
  const WIDE = 7.4, CROWN = 75, fade = (h, i) => 1 - rise(-9, 52, STEPS[i] * h);
  function edges(v) {
    const [ho, hm, hi] = v.slice(1, 4), [o, m, n] = v.slice(CROWN), move = (e, by, h) => e.map((x, i) => x + by * fade(h, i)), [oo, oi, mo, mi, ii, io, lit] = [0, 1, 2, 3, 4, 5, 6].map(k => curve(v, 5 + 10 * k));
    return [move(oo, o, ho), move(oi, m, ho), move(mo, m, hm), move(mi, n, hm), move(ii, n, hi), move(io, Math.max(0, n), hi), lit];
  }

  function strands(g, v, left) {
    const [y0, ...rest] = v, near = v[4], tall = v.slice(1, 4), [, , , shade, outer, between, inner] = v.slice(CROWN), [oo, oi, mo, mi, ii, io, lit] = edges(v), at = (h, u) => y0 + u * h;
    const thin = u => 1 - 0.5 * Math.max(0, u) ** 2, gone = (h, u, other, e) => { const q = (u * h) / other; if (q >= 1) return null; const f = (q - ABOVE) / (1 - ABOVE) * FINE, i = Math.max(0, Math.min(FINE - 1, f | 0)); return e[i] + (e[i + 1] - e[i]) * (f - i); };
    const lean = (e, h, i) => { const a = Math.max(0, i - 1), b = Math.min(FINE, i + 1); return Math.hypot(1, (e[b] - e[a]) / ((STEPS[b] - STEPS[a]) * h)); };
    const lock = (inner, outer, h, wi, wo, more) => {
      const run = (a, b, up = 0) => { const p = new Path2D(); p.moveTo(b[0][0], b[0][1] - up); p.lineTo(a[0][0], a[0][1] - up); a.forEach(q => p.lineTo(...q)); for (let i = b.length; i--;) p.lineTo(...b[i]); p.closePath(); return p; };
      const L = STEPS.map((u, i) => [inner[i], at(h, u)]), R = STEPS.map((u, i) => [outer[i], at(h, u)]), l = [], r = [];
      for (let i = 0; i <= FINE; i++) {
        const u = STEPS[i], a = inner[i] + wi(u, i) * lean(inner, h, i), b = outer[i] - wo(u, i) * lean(outer, h, i);
        if (b - a < 0.2) { if (u > 0.5) { const m = (a + b) / 2; l.push([m, at(h, u)]); break; } l.push([(a + b) / 2, at(h, u)]); r.push([(a + b) / 2, at(h, u)]); } else { l.push([a, at(h, u)]); r.push([b, at(h, u)]); }
      }
      g.fillStyle = '#121319'; g.fill(run(L, R)); const body = run(l, r, 1.5); g.fillStyle = '#3b4051'; g.fill(body); g.save(); g.clip(body); g.fillStyle = '#222838'; more(); g.restore();
    };
    const dark = (h, from, to) => { g.beginPath(); g.moveTo(to(0), at(h, STEPS[0]) - 1.5); g.lineTo(from(0), at(h, STEPS[0]) - 1.5); STEPS.forEach((u, i) => g.lineTo(from(i), at(h, u))); for (let i = FINE; i >= 0; i--) g.lineTo(to(i), at(h, STEPS[i])); g.closePath(); g.fill(); };
    const [ho, hm, hi] = tall, line = (u, gap, from) => WIDE / 2 * rise(from, from + 0.16, u) * thin(u) + (WIDE / 2) * rise(0, 7, gap) * thin(u) - 1.2 * (1 - rise(from, from + 0.04, u));
    const broad = (w, h, i) => WIDE + (w - WIDE) * fade(h, i), full = (w, h) => (u, i) => broad(w, h, i) * thin(u), joint = (h, u, i, gap) => { const k = broad(between, h, i) / WIDE; return line(u, gap, start) * k - 0.8 * (1 - k); }, start = 0.13 - 0.34 * near, inside = 0.42 - 0.2 * near;
    const behind = i => ii[i] - 9 + (io[i] - ii[i] + 18) * Math.min(1, 5 * Math.max(0, lit[i])), side = i => mi[i] - 2 + (mo[i] - mi[i]) * lit[i] + shade * fade(hm, i);
    g.save(); if (left) { g.translate(1440, 0); g.scale(-1, 1); }
    lock(ii, io, hi, full(inner, hi), (u, i) => { const m = gone(hi, u, hm, mi); return line(u, m === null ? 9 : m - io[i], inside); }, () => dark(hi, i => ii[i] - 9, i => behind(i) - Math.max(0, behind(0) - side(0)) * fade(hi, i)));
    lock(oi, oo, ho, (u, i) => { const m = gone(ho, u, hm, mo); return joint(ho, u, i, m === null ? 9 : oi[i] - m); }, full(outer, ho), () => {});
    lock(mi, mo, hm, (u, i) => { const a = gone(hm, u, hi, ii), b = gone(hm, u, hi, io), out = a === null ? 0 : rise(-1, 8, mi[i] - a), w = full(inner, hm)(u, i); return out ? w + (line(u, b === null ? 9 : mi[i] - b, inside) - w) * out : w; },
      (u, i) => { const o = gone(hm, u, ho, oi); return o === null ? full(outer, hm)(u, i) : joint(hm, u, i, o - mo[i]); }, () => dark(hm, i => mi[i] - 9, side));
    g.restore();
  }

  // Where a lock grows out of her hair: more of it goes on up behind the head, so no gap opens when the two do not move alike.
  const ROOT = 44;
  function root(g, v, left) {
    const [oo, , , mi, ii, io, lit] = edges(v), [, ho, hm, hi] = v, up = (e, h, y) => e[0] + (e[2] - e[0]) / ((STEPS[2] - STEPS[0]) * h) * y;
    const band = (inner, outer, h, color) => { g.fillStyle = color; g.beginPath(); g.moveTo(inner[2] + 5, v[0] + STEPS[2] * h); g.lineTo(up(inner, h, -ROOT) + 5, v[0] - ROOT); g.lineTo(up(outer, h, -ROOT) - 5, v[0] - ROOT); g.lineTo(outer[2] - 5, v[0] + STEPS[2] * h); g.closePath(); g.fill(); };
    g.save(); if (left) { g.translate(1440, 0); g.scale(-1, 1); }
    band(ii[0] < mi[0] ? ii : mi, oo, Math.min(ho, hm, hi), '#3b4051'); if (lit[0] > 0.05) band(ii, io, hi, '#222838');
    g.restore();
  }

  function clip(g, key, name) { g.translate(0, meta[key].top); g.scale(1 / unit, 1 / unit); g.clip(new Path2D(meta[key].cut[name]), 'evenodd'); }

  // Drawn whole on a sheet of its own and cut out once: a clip would let the lower layers show along its edge. more: how much wider than the cut.
  function cut(g, d, draw, more = 0) {
    const sheet = () => { const c = document.createElement('canvas'); c.width = g.canvas.width; c.height = g.canvas.height; const q = c.getContext('2d'); q.setTransform(g.getTransform()); return q; }, q = sheet(), c = q.canvas, k = sheet(), way = new Path2D(d);
    k.fill(way, 'evenodd'); if (more) { k.lineWidth = more; k.stroke(way); }
    draw(q); q.globalCompositeOperation = 'destination-in'; q.setTransform(1, 0, 0, 1, 0, 0); q.drawImage(k.canvas, 0, 0); g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.drawImage(c, 0, 0); g.restore();
  }

  function body(g, name, dim) {
    const [x, y] = torso.step;
    g.save(); g.translate(x, 0);
    own(g, y, () => {
      if (name === 'back') return fill(g, torso.back);
      const m = meta[torso.of];
      cut(g, torso.hand, q => { fill(q, torso.base, dim); fill(q, m.shapes, dim); }, 4 * unit); cut(g, torso.cut, q => figure(q, m, dim)); fill(g, torso.mend, dim);
    });
    g.restore();
  }

  function along(e, list) {
    const [a, b] = e.x, n = list.length - 1;
    return x => { const k = Math.max(0, Math.min(n, (x - a) / (b - a) * n)), i = Math.min(n - 1, k | 0); return list[i] + (list[i + 1] - list[i]) * (k - i); };
  }

  // The outline of the lashes as points: every one of them rides on the edge of the lid.
  function lashes(e, top) {
    if (e.points) return e.points;
    return e.points = e.lash.split('M').slice(1).map(run => {
      const v = run.match(/-?\d+/g).map(Number), out = [[v[0], v[1]]];
      for (let i = 2, x = v[0], y = v[1]; i < v.length; i += 6) { for (let k = 0; k < 6; k += 2) out.push([x + v[i + k], y + v[i + k + 1]]); x += v[i + 4]; y += v[i + 5]; }
      return out.map(([x, y]) => slim(e, x / unit, y / unit + top));
    });
  }

  // In the eye that is turned away the lashes run out in a point at the nose, as they do in the film.
  function slim(e, x, y) {
    const [a, b] = e.x, d = e.side < 0 ? b - x : x - a, lid = along(e, e.top)(x), most = 3.5 + 0.55 * Math.max(0, d);
    return [x, d > 0.4 * (b - a) ? y : y + e.far * (Math.max(lid - most, Math.min(lid + 1, y)) - y)];
  }

  // The lower edge of an open eye: a short line and a few lashes at the outer corner.
  function rim(g, e, low, k) {
    const [a, b] = e.x, w = b - a, at = q => { const x = e.side < 0 ? a + w * q : b - w * q; return [x, low(x)]; }, out = -Math.sign(at(1)[0] - at(0)[0]);
    g.beginPath();
    for (let i = 0; i <= 20; i++) { const q = 0.3 + 0.5 * i / 20, [x, y] = at(q); i ? g.lineTo(x, y - 0.4) : g.moveTo(x, y); }
    for (let i = 20; i >= 0; i--) { const q = 0.3 + 0.5 * i / 20, [x, y] = at(q); g.lineTo(x, y + 2.7 * k * Math.sin(Math.PI * i / 20) ** 0.6); }
    g.closePath();
    for (const [q, l] of [[0.1, 5], [0.17, 6], [0.25, 4.5]]) { const [x, y] = at(q), [u, v] = at(q + 0.035); g.moveTo(x, y); g.lineTo(x + out * l * 0.75 * k, y + l * k); g.lineTo(u, v); g.closePath(); }
    g.fill();
  }

  // How high the iris stands. Her head low, the lid hangs down to the middle of the iris: there it sinks behind the lower lid, so that the whole pupil stays in sight.
  function height(e, upper, low, look) {
    const x = across(e, look), y = e.cy + look.y * (look.y > 0 ? 15 : 13), lid = upper(x), least = lid + Math.min(0.4 * (low(x) - lid), 13) + 3 * Math.min(0, look.y) - 0.18 * e.ry, near = Math.max(0, 4 - Math.abs(y - least));
    return Math.max(y, least) + near * near / 16;
  }

  function eye(g, e, top, look, shut) {
    const upper = along(e, e.top), low = along(e, e.low), closed = along(e, e.shut), lid = x => upper(x) + (closed(x) - upper(x)) * shut, k = Math.min(1, e.rx / 34), [a, b] = e.x, n = 40;
    if (shut < 1) {
      const floor = x => { const y = low(x); return Math.max(lid(x), y + (Math.min(closed(x), y) - y) * shut * shut); }, xs = Array.from({ length: n + 1 }, (_, i) => a + (b - a) * i / n), back = [...xs].reverse(), oval = (x, y, u, v, r = 0) => { g.beginPath(); g.ellipse(x, y, u, v, r, 0, 7); g.fill(); };
      const strip = (from, to) => { g.beginPath(); xs.forEach(x => g.lineTo(x, from(x))); back.forEach(x => g.lineTo(x, to(x))); g.closePath(); };
      if (shut < 0.5) { g.fillStyle = INK; rim(g, e, low, k); }
      g.save(); strip(x => lid(x) - 1, floor); g.fillStyle = '#fefcfb'; g.fill(); g.clip();
      g.fillStyle = '#c5c0c5'; strip(x => lid(x) - 2, x => lid(x) + 12 * k); g.fill();
      const x = across(e, look), y = height(e, upper, low, look), glint = Math.max(-0.01, Math.min(0.1, (upper(x - 0.48 * e.rx) + 6 - y) / e.ry));
      g.translate(x, y); g.scale(e.rx, e.ry);
      g.fillStyle = '#1f1d24'; oval(0, 0, 1, 1);
      g.save(); g.beginPath(); g.ellipse(0, 0.02, 0.83, 0.868, 0, 0, 7); g.fillStyle = '#53647f'; g.fill(); g.clip();
      g.fillStyle = '#7b91ac'; oval(0, 0.84, 1.14, 0.65); g.fillStyle = '#b3cbe2'; oval(0, 0.84, 0.8, 0.58); g.fillStyle = '#ccd9e7'; oval(0, 0.8, 0.4, 0.286); g.restore();
      g.fillStyle = '#21232f'; oval(0, 0.18, 0.28, 0.234); g.fillStyle = '#faffff'; oval(-0.48, glint, 0.277, 0.126);
      g.restore();
    }
    g.fillStyle = INK; g.beginPath();
    for (const run of lashes(e, top)) {
      const q = run.map(([x, y]) => [x, y + (closed(x) - upper(x)) * shut]);
      g.moveTo(...q[0]); for (let i = 1; i < q.length; i += 3) g.bezierCurveTo(...q[i], ...q[i + 1], ...q[i + 2]); g.closePath();
    }
    g.fill('evenodd');
  }

  // Where her hair lies over an eye.
  function locks(g, e, top) { if (!e.locks) return false; g.translate(0, top); g.scale(1 / unit, 1 / unit); g.clip(e.over ||= new Path2D(e.locks), 'evenodd'); return true; }

  function iris(g, e, look, tilt) {
    const reach = e.rx * 0.62;
    g.save();
    g.clip(e.path);
    g.translate(e.cx + 0.5 + look.x * reach, e.cy + 0.5 + look.y * (look.y > 0 ? 15 : 13));
    g.rotate(tilt);
    g.scale(e.rx / 36.5, 1);
    const oval = (x, y, a, b, r = 0) => { g.beginPath(); g.ellipse(x, y, a, b, r, 0, 7); };
    oval(0, 0, 36.5, e.ry); g.fillStyle = '#171a24'; g.fill();
    g.save();
    oval(0, -0.5, 30.5, e.ry - 5); g.clip();
    let c = g.createLinearGradient(0, -34, 0, 10); c.addColorStop(0, '#5a657b'); c.addColorStop(0.5, '#64748d'); c.addColorStop(1, '#8199b8');
    g.fillStyle = c; g.fillRect(-40, -45, 80, 90);
    c = g.createLinearGradient(0, 0, 0, 34); c.addColorStop(0, '#93adcd'); c.addColorStop(0.45, '#b0c7de'); c.addColorStop(1, '#bfd2e7');
    g.beginPath(); g.moveTo(-40, 16); g.quadraticCurveTo(0, -12, 40, 16); g.lineTo(40, 45); g.lineTo(-40, 45); g.fillStyle = c; g.fill();
    g.restore();
    oval(0, 0, 9.6, 12.2); g.fillStyle = '#27303f'; g.fill();
    g.fillStyle = '#fdfeff';
    g.beginPath(); g.roundRect(e.side * 22 - 6.4, -8.6, 12.8, 9.4, 4.4); g.fill();
    g.translate(-e.side * 21.5, 19.8); g.rotate(-e.side * 0.36);
    g.beginPath(); g.roundRect(-8.5, -3, 17, 6, 3); g.fill();
    g.restore();
  }

  // One of the drawn mouth shapes over the closed mouth. m: where the lip line of this drawing lies, front: the same for the drawing the shapes were made on.
  function mouth(g, m, front, shape, base, s) {
    const half = m.w / 2, was = front.w / 2, [x0, y0, x1, y1] = m.lip, [a0, b0, a1, b1] = m.line, bow = q => (q.y - q.line[1]) / q.w * 2;
    g.fillStyle = '#ffe1c7';
    for (const [x, y, u, v, r] of [[a0, b0, a1, b1, 7], [x0, y0, x1, y1, 4]]) { g.beginPath(); g.roundRect(x - r, y - r, u - x + 2 * r, v - y + 2 * r, r); g.fill(); }
    const lw = x1 - x0 + 6, lh = y1 - y0 + 6;
    g.drawImage(base, (x0 - 3 - m.at[0]) * s, (y0 - 3 - m.at[1]) * s, lw * s, lh * s, x0 - 3 - Math.sin(m.turn) * shape.low, y0 - 3 + shape.low, lw, lh);
    g.save(); g.translate(m.x + 0.5, m.y + 0.5); g.rotate(m.turn);
    for (const [color, list] of shape.parts) {
      const path = new Path2D();
      for (const p of list) {
        for (let i = 0; i < p.length; i += 2) {
          const u = p[i] / was, side = Math.max(0, 1 - u * u), x = (u + (m.off - front.off) * side) * half, y = p[i + 1] - (bow(m) - bow(front)) * side * half;
          i ? path.lineTo(x, y) : path.moveTo(x, y);
        }
        path.closePath();
      }
      g.fillStyle = color; g.fill(path, 'evenodd');
    }
    g.restore();
  }
  return { load, strands, root, ROOT, paint, neck, part, clip, tail, body, eye, locks, iris, polygon, mouth, shifts, eyes: key => meta[key].eyes, info: key => key === 'body' ? torso : key === 'tail' ? pony : meta[key], stops: key => meta[key].stop };
})();
