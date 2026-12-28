// How Sera walks and turns: a walk is a row of drawings from the films in which one boot always stays where it stands. Which drawing may follow which, and where her boots are in it, comes with the drawings (data/walk.js).
const Steps = (() => {
  const { BLOCKS, FLOOR, BACK } = RoomSet, { clamp } = Figure, RAD = Math.PI / 180;
  // Distance kept to the furniture; milliseconds a drawing of the walk and one of the turn on the spot stays; metres a second.
  const PAD = 0.23, BEAT = 125, TURN = 60, SPEED = 0.9;
  // How far the boot that comes down may land from its place in the film, in metres, and what 5 cm of it cost, in seconds.
  const NUDGE = 0.055, PULL = 0.25;
  // How far from a point on the floor she may stop when she does not have to stand exactly there.
  const LOOSE = 0.08;
  // Cells of the map of ways to the goal and of the search, in metres; the most places looked at.
  const CELL = 0.05, SPOT = 0.08, MOST = 10000;
  // Steps back: at most so many drawings, and what each costs, in seconds.
  const BACKS = 7, BACKED = 0.1;
  // The most her body moves in one drawing, in metres.
  const FAR = 0.175;

  const gap = (a, b) => ((b - a) % 360 + 540) % 360 - 180;
  const open = (a, b, pad = PAD) => a > FLOOR[0] - 1e-6 && a < FLOOR[1] + 1e-6 && b > FLOOR[2] - 1e-6 && b < FLOOR[3] + 1e-6 && !Object.values(BLOCKS).some(([x0, x1, z0, z1]) => Math.hypot(Math.max(x0 - a, 0, a - x1), Math.max(z0 - b, 0, b - z1)) < pad);
  // The same with a few centimetres more at the edge of the floor, so that she can walk along it.
  const wide = (a, b, pad) => { const p = clamp(a, FLOOR[0], FLOOR[1]), q = clamp(b, FLOOR[2], FLOOR[3]); return Math.hypot(a - p, b - q) < 0.08 && open(p, q, pad); };

  // The same from a table: 2 clear, 1 only with a little less room, 0 not at all.
  const FINE = 0.02, COLS = Math.ceil((FLOOR[1] - FLOOR[0] + 0.4) / FINE), ROWS = Math.ceil((FLOOR[3] - FLOOR[2] + 0.4) / FINE), table = new Uint8Array(COLS * ROWS);
  for (let j = 0; j < ROWS; j++) for (let i = 0; i < COLS; i++) { const a = FLOOR[0] - 0.2 + i * FINE, b = FLOOR[2] - 0.2 + j * FINE; table[j * COLS + i] = wide(a, b, PAD - 0.01) ? 2 : wide(a, b, PAD - 0.06) ? 1 : 0; }
  const room = (x, z) => { const i = Math.round((x - FLOOR[0] + 0.2) / FINE), j = Math.round((z - FLOOR[2] + 0.2) / FINE); return i < 0 || j < 0 || i >= COLS || j >= ROWS ? 0 : table[j * COLS + i]; };

  // Metres to the nearest furniture; less than nothing off the floor.
  const clearance = (a, b) => Math.hypot(a - clamp(a, FLOOR[0], FLOOR[1]), b - clamp(b, FLOOR[2], FLOOR[3])) > 0.08 ? -1 : Math.min(...Object.values(BLOCKS).map(([x0, x1, z0, z1]) => Math.hypot(Math.max(x0 - a, 0, a - x1), Math.max(z0 - b, 0, b - z1))));

  // The floor as the eye sees it: on this plane a straight line is a walk seen from one side all the way.
  const flat = (x, z) => [x / (BACK - z), -Math.log(BACK - z)], back = (u, w) => { const d = Math.exp(-w); return [u * d, BACK - d]; };
  const WAYS = Array.from({ length: 8 }, (_, i) => ({ a: gap(0, i * 45) }));
  const wayOf = a => ((Math.round(a / 45) % 8) + 8) % 8;
  function ahead([u, w], a, metres) { const du = -Math.sin(a * RAD), dw = Math.cos(a * RAD), k = metres / Math.exp(-w) / Math.hypot(du - u * dw, dw); return [u + du * k, w + dw * k]; }
  const free = (x, z, a, most) => { let p = flat(x, z), l = 0; while (l < most) { p = ahead(p, a, 0.03); if (!open(...back(...p))) return l; l += 0.03; } return most; };

  let ring = [], low = [], nodes = new Map();
  // The films show turns to one side; the other side is their mirror image, half a double step later.
  function use(film) {
    const { walk, turn, feet, next } = film, FLIP = 1000; low = film.box.map(b => b[3] / film.metre); nodes = new Map();
    const add = (k, a, p) => { for (const m of [false, true]) { const f = feet[k] || [], at = f.map(q => q && [m ? -q[0] : q[0], q[1]]); nodes.set(k + (m ? FLIP : 0), { k, a: m ? -a : a, p: p === null ? null : m ? (p + 5) % 10 : p, m, feet: m ? [at[1], at[0]] : at }); } };
    const t = turn.slice(0, turn.findIndex(([, a]) => a === 180) + 1), stands = new Set([0, 45, 90, 135].map(a => t.findLastIndex(d => d[1] === a)).concat(t.length - 1));
    for (const [k, a, p] of walk) add(k, a, p); for (const [k, a] of t) add(k, a, null);
    for (const [id, d] of nodes) { d.id = id; d.next = (next[d.k] || []).map(([j, e]) => ({ d: nodes.get(d.m ? (j + FLIP) % (2 * FLIP) : j), e })).filter(n => n.d); }
    const half = t.map(([k], i) => { const d = nodes.get(k); d.rest = stands.has(i); return d; });
    // To the other side her weight is on the wrong boot: first a small step in place, and only then the turn.
    const mid = { ...nodes.get(241 + FLIP), id: 2 * FLIP, p: null, mid: true, next: next.mid.map(([j, e]) => ({ d: nodes.get(j), e })) }; nodes.set(mid.id, mid);
    ring = half.slice(1, -1).map(d => Object.assign(nodes.get(d.k + FLIP), { rest: d.rest })).filter(d => ![243, 244, 245].includes(d.k)).reverse().concat(mid, half);
    ring.forEach((d, i) => { d.i = i; });
    for (const d of nodes.values()) { d.next = d.next.filter(n => n.d.p !== null || n.d.i !== undefined || n.d.a === 180 || n.d.a === -180).map(n => n.d.p === null && n.d.i === undefined ? { ...n, d: nodes.get(n.d.k) } : n); d.last = []; }
    // The same steps backwards: a step or two back is walked so.
    for (const d of nodes.values()) if (d.p !== null || (d.i !== undefined && !d.mid)) for (const n of d.next) if (n.e === 0 || d.p === null || n.d.p === null) n.d.last.push({ d, e: n.e });
  }

  const rest = a => { a = gap(0, Math.round(a / 45) * 45); if (a === -180) a = 180; return ring.findIndex(d => d.rest && d.a === a); };
  // One drawing round on the spot. The drawings where she only shifts her weight are left out when she turns on.
  function skip(i, way) { const n = ring.length; let j = i; do j = (j + way + n) % n; while (!ring[j].rest && !ring[j].mid && Math.abs(gap(ring[j].a, Math.round(ring[j].a / 45) * 45)) < 2.6); return j; }
  function round(i, to) {
    if (i === to) return i;
    const n = ring.length, d = ((to - i) % n + n) % n, way = d <= n / 2 ? 1 : -1; return skip(i, way);
  }

  // The place of the drawing e after the drawing d at x, z: the boot she stands on does not move.
  function follow(d, x, z, e, back = 0) {
    const p = (back ? e.p ?? d.p : d.p ?? e.p), both = [0, 1].filter(f => d.feet[f] && e.feet[f]), on = p === null ? null : +(p >= 5); let nx = 0, nz = 0, n = 0;
    for (const f of on !== null && both.includes(on) ? [on] : both) { const [a, b] = d.feet[f], [u, v] = e.feet[f], r = (2 + v) / (2 + b); nx += (x + a) * r - u; nz += BACK - (BACK - z) * r; n++; }
    return n ? [nx / n, nz / n] : [x, z];
  }
  // Whether a boot comes down between two drawings.
  const lands = (d, e) => d.p !== null && e.p !== null ? (d.p < 5) !== (e.p < 5) : e.p === null ? [0, 1].some(f => e.feet[f] && !d.feet[f]) : false;

  // Metres to the goal round the furniture, from every cell of the floor.
  function map(goal) {
    const W = Math.ceil((FLOOR[1] - FLOOR[0]) / CELL) + 3, H = Math.ceil((FLOOR[3] - FLOOR[2]) / CELL) + 3, far = new Float32Array(W * H).fill(1e9), todo = [], X = i => FLOOR[0] + (i - 1) * CELL, Z = j => FLOOR[2] + (j - 1) * CELL;
    const i0 = Math.round((goal[0] - FLOOR[0]) / CELL) + 1, j0 = Math.round((goal[1] - FLOOR[2]) / CELL) + 1, clear = new Int8Array(W * H);
    const ok = (i, j) => i >= 0 && j >= 0 && i < W && j < H && (clear[j * W + i] ||= wide(X(i), Z(j), PAD - 0.04) ? 1 : -1) > 0;
    const put = (i, j, l) => { const k = j * W + i; if (l < far[k] - 1e-6) { far[k] = l; (todo[Math.floor(l / CELL)] ||= []).push(k); } };
    put(i0, j0, 0);
    for (let b = 0; b < todo.length; b++) for (let n = 0; n < (todo[b]?.length || 0); n++) {
      const k = todo[b][n], i = k % W, j = (k - i) / W; if (Math.floor(far[k] / CELL) < b) continue;
      for (const [u, v] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1], [1, 2], [2, 1], [-1, 2], [-2, 1], [1, -2], [2, -1], [-1, -2], [-2, -1]]) if (ok(i + u, j + v)) put(i + u, j + v, far[k] + CELL * Math.hypot(u, v));
    }
    return (x, z) => { const s = Math.hypot(x - goal[0], z - goal[1]), i = clamp(Math.round((x - FLOOR[0]) / CELL) + 1, 0, W - 1), j = clamp(Math.round((z - FLOOR[2]) / CELL) + 1, 0, H - 1), l = far[j * W + i]; return Math.max(s, l > 1e8 ? s * 1.5 : l - CELL * 0.7); };
  }

  function heap() {
    const a = [];
    return {
      get size() { return a.length; },
      push(v) { let i = a.push(v) - 1; while (i) { const p = (i - 1) >> 1; if (a[p].f <= v.f) break; a[i] = a[p]; i = p; } a[i] = v; },
      pop() { const top = a[0], v = a.pop(); if (a.length) { let i = 0; for (;;) { let c = 2 * i + 1; if (c >= a.length) break; if (c + 1 < a.length && a[c + 1].f < a[c].f) c++; if (a[c].f >= v.f) break; a[i] = a[c]; i = c; } a[i] = v; } return top; },
    };
  }

  // What turning on the spot costs beside its time: nothing close to where she goes, much when she could turn on the way.
  const spin = (turned, near) => near ? turned / 45 * 0.06 : turned <= 50 ? turned / 45 * 0.3 : 0.33 + Math.min((turned - 50) / 40, 1) * 1.2 + clamp((turned - 90) / 90, 0, 1);
  // Standing with her side to the viewer is the least nice.
  const STAND = { 0: 0, 45: 0, 90: 0.5, 135: 0.2, 180: 0.2 };

  // The best row of drawings from the one she is in. at: { x, z, d }; goal: a point, or null to stop as soon as she can; end: how she stands there, or null.
  const WIDE = Math.ceil((FLOOR[1] - FLOOR[0] + 0.4) / SPOT) + 1, DEEP = Math.ceil((FLOOR[3] - FLOOR[2] + 0.4) / SPOT) + 1; let seen = null, stamp = null, round0 = 0;
  function search(at, goal, end, exact, weight, most, lenient = 0) {
    const far = goal ? map(goal) : () => 0, todo = heap(), stand = end === null ? null : ring[rest(end)], close = goal && Math.hypot(goal[0] - at.x, goal[1] - at.z) < 0.6, tight = Math.min(clearance(at.x, at.z), PAD - 0.06) - 0.005; let count = 0;
    // Standing still on the way: when she sets off she does without; from a step she has to stop to turn back.
    const halt = at.d.p === null ? 3 : 1;
    let order = 0; for (const d of nodes.values()) d.n = order++;
    seen ||= new Float32Array(order * 2 * WIDE * DEEP); stamp ||= new Uint16Array(seen.length); if (++round0 > 65000) { stamp.fill(0); round0 = 1; }
    const wish = (d, x, z) => {
      if (!goal) return 0;
      // The way, and the turning still to do: to the way straight there, and from it to how she has to stand.
      const l = far(x, z), s = Math.hypot(x - goal[0], z - goal[1]), to = stand ? stand.a : null; let t = l / SPEED, turn;
      if (s < 0.3) turn = to === null ? 0 : Math.abs(gap(d.a, to)); else if (l > s + 0.25) turn = 90; else { const a = Math.atan2(x - goal[0], goal[1] - z) / RAD; turn = Math.abs(gap(d.a, a)) + (to === null ? 0 : Math.abs(gap(a, to))); }
      t += turn / 45 * 0.25;
      return t * weight;
    };
    todo.push({ d: at.d, x: at.x, z: at.z, g: 0, f: 0, n: 0, turned: 0, back: at.back || 0, from: null });
    while (todo.size && count++ < most) {
      const s = todo.pop(); if (s.done) { const way = trace(at, s, goal, exact, tight - lenient, FAR + lenient); if (way) return { ...way, cost: s.g, count }; continue; }
      const { d, x, z } = s, key = ((d.n * 2 + (s.back ? 1 : 0)) * DEEP + clamp(Math.round((z - FLOOR[2] + 0.2) / SPOT), 0, DEEP - 1)) * WIDE + clamp(Math.round((x - FLOOR[0] + 0.2) / SPOT), 0, WIDE - 1);
      if (stamp[key] === round0 && seen[key] <= s.g + 1e-5) continue; stamp[key] = round0; seen[key] = s.g;
      if (d.rest && (s.from || !goal) && (!stand || d === stand)) {
        const off = goal ? Math.hypot(goal[0] - x, goal[1] - z) : 0, left = exact ? off : Math.max(0, off - LOOSE), each = s.n ? left / s.n : left ? 1 : 0;
        if (each < NUDGE) { const g = s.g + s.n * PULL * (each / 0.05) ** 2 + (stand ? 0 : STAND[Math.abs(d.a)]) + (exact ? 0 : off * 0.8); todo.push({ ...s, g, f: g, done: true, off }); }
      }
      const step = (e, cost, ms, back = 0) => {
        const [u, w] = follow(d, x, z, e, back), on = room(u, w), walks = d.p !== null || e.p !== null;
        if (walks && !on && (Math.hypot(u - at.x, w - at.z) > 0.12 || clearance(u, w) < tight)) return;
        const l = goal ? Math.hypot(goal[0] - u, goal[1] - w) : 0, near = close || l < 0.45, turned = walks ? s.turned : s.turned + Math.abs(gap(d.a, e.a));
        const g = s.g + ms / 1000 + cost + spin(turned, near) - spin(s.turned, near) + (on === 2 || !walks ? 0 : 0.02) + (walks && !near && (d.p === null ? s.fore : true) && !(d.p === null && !s.fore) ? (d.p !== null && e.p !== null ? 0 : halt) : 0);
        todo.push({ d: e, x: u, z: w, g, f: g + wish(e, u, w), n: s.n + lands(d, e), turned, back, fore: s.fore || (!back && e.p !== null), from: s });
      };
      if (!s.back) for (const n of d.next) step(n.d, n.e, BEAT);
      if (d.p === null) for (const w of [1, -1]) step(ring[skip(d.i, w)], 0, TURN);
      if (close && !s.fore && (s.back || d.p === null) && s.back < BACKS) for (const n of d.last) step(n.d, n.e + BACKED, BEAT, n.d.p === null ? 0 : s.back + 1);
    }
    return null;
  }

  // The row of drawings with places: what is missing to the goal is spread over the boots that come down.
  function places(at, path, goal, exact) {
    const n = path.reduce((n, d, i) => n + lands(i ? path[i - 1] : at.d, d), 0), sum = [0, 0]; let out = [];
    for (let t = 0; t < 6; t++) {
      let { x, z, d } = at; out = [];
      for (const e of path) { const land = lands(d, e); [x, z] = follow(d, x, z, e, e.from); if (land) { x += sum[0] / n; z += sum[1] / n; } out.push({ x, z }); d = e; }
      if (!goal || !n || !out.length) break;
      const dx = goal[0] - x, dz = goal[1] - z, off = Math.hypot(dx, dz), k = exact ? 1 : Math.max(0, 1 - LOOSE / (off + Math.hypot(...sum) || 1)); if (off < 1e-4 || (!exact && off <= LOOSE + 1e-3)) break;
      sum[0] += dx * k; sum[1] += dz * k;
    }
    return out;
  }

  // The row that ends in s, unless what was missing pushes her against the furniture or too far in one drawing.
  function trace(at, s, goal, exact, tight, far) {
    const path = []; for (let q = s; q.from; q = q.from) path.unshift(Object.assign(Object.create(q.d), { from: q.back || (q.from.back && 1) }));
    const xz = places(at, path, goal, exact); let last = at;
    for (let i = 0; i < path.length; i++) { const q = xz[i]; if (path[i].p !== null && (clearance(q.x, q.z) < Math.min(tight, PAD - 0.1) || Math.hypot(q.x - last.x, q.z - last.z) > far)) return null; last = q; }
    return { path, xz };
  }

  // The whole walk as a list of drawings with places and times. at: { x, z, d: the drawing of the walk, or i: the one of the turn }; exact: whether she has to stand just there.
  function plan(at, goal, end = null, exact = false) {
    const from = { x: at.x, z: at.z, d: at.d || ring[at.i] }, s = search(from, goal, end, exact, 1.6, MOST) || search(from, goal, end, exact, 3, MOST * 2) || search(from, goal, end, exact, 3, MOST * 2, 0.04); if (!s) return null;
    const { path, xz } = s; if (!path.length) return { list: [], cost: s.cost };
    const stop = path.findLastIndex(d => d.p !== null);
    const list = path.map((d, k) => {
      const e = k ? path[k - 1] : from.d, start = d.p !== null && e.p === null, o = { ...xz[k], down: k > stop, ms: d.p === null ? TURN : start ? BEAT * 1.3 : k && path[k - 2]?.p === null && e.p !== null ? BEAT * 1.15 : k === stop ? BEAT * 1.2 : BEAT };
      return d.p === null ? { i: d.i, ...o } : { d: nodes.get(d.id), a: d.a, back: d.from, ...o };
    });
    return { list, cost: s.cost, count: s.count };
  }

  // The place of a drawing seen at the height of its boots.
  const under = (d, x, z) => { const f = 2 / (2 + Math.min(low[d.k], 0)); return [x * f, BACK - (BACK - z) * f]; };

  // The open point of the floor closest to a given one.
  function nearest(a, b) {
    if (open(a, b)) return [a, b];
    let best = null, d = 1e9;
    for (let x = FLOOR[0]; x <= FLOOR[1]; x += 0.05) for (let z = FLOOR[2]; z <= FLOOR[3]; z += 0.05) { const e = Math.hypot(x - a, z - b); if (e < d && open(x, z)) { d = e; best = [x, z]; } }
    return best;
  }

  return { use, nearest, free, plan, round, under, rest, open, gap, wayOf, WAYS, follow, lands, back: (x, z, a, l) => back(...ahead(flat(x, z), a, l)), get ring() { return ring; }, get nodes() { return nodes; } };
})();
