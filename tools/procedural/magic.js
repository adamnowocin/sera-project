const V3 = {
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  norm: a => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }, dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
};
const rotXYZ = (ax, ay, az) => { const [sx, cx, sy, cy, sz, cz] = [Math.sin(ax), Math.cos(ax), Math.sin(ay), Math.cos(ay), Math.sin(az), Math.cos(az)]; return [[cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz], [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz], [-sy, sx * cy, cx * cy]]; };
const mulV = (m, v) => [V3.dot(m[0], v), V3.dot(m[1], v), V3.dot(m[2], v)];
const LIGHT = V3.norm([-0.45, -0.75, 0.62]), HALF = V3.norm([-0.3, -0.42, 1]);
const ICE = [[0, [74, 132, 200]], [0.22, [104, 176, 226]], [0.45, [142, 214, 240]], [0.68, [196, 238, 250]], [0.86, [236, 252, 255]], [1, [255, 255, 255]]];
const ice = (b, a) => { b = clamp(b); let i = 1; while (ICE[i][0] < b) i++; const k = (b - ICE[i - 1][0]) / (ICE[i][0] - ICE[i - 1][0]), c = ICE[i - 1][1].map((v, j) => Math.round(lerp(v, ICE[i][1][j], k))); return `rgba(${c},${a})`; };

function mesh(g, M, R, x, y, k, o = {}) {
  const P = M.v.map(v => mulV(R, v)), a = o.a ?? 1, faces = [];
  M.f.forEach((f, i) => { const n = V3.norm(V3.cross(V3.sub(P[f[1]], P[f[0]]), V3.sub(P[f[2]], P[f[0]]))); faces.push({ f, i, n, z: f.reduce((s, q) => s + P[q][2], 0) / f.length }); });
  faces.sort((p, q) => p.z - q.z);
  for (const { f, i, n } of faces) {
    const front = n[2] > 0; if (!front && !o.back) continue;
    const pts = f.map(q => [x + P[q][0] * k, y + P[q][1] * k]), d = V3.dot(n, LIGHT), sp = Math.pow(Math.max(0, V3.dot(n, HALF)), 26), j = Math.sin(i * 12.9898 + (M.seed || 0)) * 0.5, b = front ? 0.3 + 0.34 * d + 0.24 * j + 0.4 * sp : 0.3 + 0.12 * j;
    const p0 = pts[0], p1 = pts[Math.floor(pts.length / 2)], al = a * (front ? o.fa ?? 0.9 : 0.4);
    trace(g, pts); g.closePath(); g.fillStyle = lin(g, p0[0], p0[1], p1[0], p1[1], [0, ice(b + 0.26, al)], [0.48, ice(b + 0.02, al)], [0.52, ice(b - 0.14, al)], [1, ice(b + 0.06, al)]); g.fill();
    if (front) { g.lineWidth = o.w ?? 1; g.lineJoin = 'round'; g.strokeStyle = `rgba(250,255,255,${0.85 * a})`; g.stroke(); }
  }
  if (M.o && !o.noLine) { trace(g, M.o.map(q => [x + P[q][0] * k, y + P[q][1] * k])); g.closePath(); g.lineWidth = o.lw ?? 1.7; g.strokeStyle = `rgba(52,112,150,${0.85 * a})`; g.stroke(); }
}
const blade = (len, w, h, seed = 0) => ({ seed, v: [[0, 0, 0], [len * 0.3, -w / 2, 0], [len * 0.72, -w * 0.42, 0], [len, 0, 0], [len * 0.72, w * 0.42, 0], [len * 0.3, w / 2, 0], [len * 0.3, 0, h], [len * 0.7, 0, h]], f: [[0, 1, 6], [1, 2, 7, 6], [2, 3, 7], [3, 4, 7], [4, 5, 6, 7], [5, 0, 6]], o: [0, 1, 2, 3, 4, 5] });
const place = (M, x, y, a, z = 0) => { const c = Math.cos(a), s = Math.sin(a); return { ...M, v: M.v.map(([u, v, w]) => [x + c * u - s * v, y + s * u + c * v, w + z]) }; };
const PETAL = { v: [[18, 0, 2], [50, -24, 0], [95, -32, 0], [142, 0, 0], [95, 32, 0], [50, 24, 0], [30, -8, 8], [87, -19, 13], [109, 0, 12], [87, 19, 13], [30, 8, 8], [64, -4, 19]], f: [[0, 1, 6], [1, 2, 7, 6], [2, 3, 8, 7], [3, 4, 9, 8], [4, 5, 10, 9], [5, 0, 10], [0, 6, 10], [6, 7, 11], [7, 8, 11], [8, 9, 11], [9, 10, 11], [10, 6, 11]], o: [0, 1, 2, 3, 4, 5] };
const BUD = { v: [[10, 0, 14], [38, -9, 15], [54, 0, 14], [38, 9, 15], [36, 0, 23]], f: [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], o: [0, 1, 2, 3] };
const HEX = -Math.PI / 2;
const LATTICE = (() => {
  const L = [], add = (len, w, h, x, y, a, born) => L.push({ m: blade(len, w, h, L.length * 1.7), x, y, a, born });
  for (let k = 0; k < 6; k++) {
    const a = HEX + k * Math.PI / 3, c = Math.cos(a), s = Math.sin(a), at = d => [c * d, s * d];
    add(34, 11, 6, ...at(30), a + Math.PI * 0.66, 0.2); add(40, 12, 5, Math.cos(a + 0.5236) * 14, Math.sin(a + 0.5236) * 14, a + 0.5236, 0.12);
    [[40, 34, 9], [60, 48, 10], [82, 38, 9], [103, 27, 8], [122, 17, 6]].forEach(([d, l, w], i) => { for (const q of [-1, 1]) { const b = a + q * 1.0; add(l, w, 5, ...at(d), b, 0.24 + d / 210); if (i === 1 || i === 2) { const [x, y] = at(d), e = 0.5; add(l * 0.42, 7, 4, x + Math.cos(b) * l * e, y + Math.sin(b) * l * e, b - q * 0.85, 0.34 + d / 200); } } });
    add(54, 15, 9, ...at(8), a, 0.05); add(52, 14, 8, ...at(54), a, 0.3); add(54, 13, 7, ...at(100), a, 0.55);
  }
  return L;
})();
const chunk = (r, s, seed) => {
  const n = 5 + Math.floor(r() * 2), v = [], f = [], up = [], lo = [];
  for (let i = 0; i < n; i++) { const a = i / n * 6.283 + r() * 0.5, d = 0.8 + r() * 0.4; lo.push(v.length); v.push([Math.cos(a) * s * d * 1.25, s * 0.5, Math.sin(a) * s * d * 0.9]); up.push(v.length); v.push([Math.cos(a + 0.2) * s * d * 0.72, -s * (0.1 + r() * 0.35), Math.sin(a + 0.2) * s * d * 0.52]); }
  const top = v.length; v.push([(r() - 0.5) * s * 0.5, -s * (0.55 + r() * 0.35), 0]); const bot = v.length; v.push([0, s * 0.55, 0]);
  for (let i = 0; i < n; i++) { const j = (i + 1) % n; f.push([up[j], up[i], lo[i], lo[j]], [top, up[i], up[j]], [bot, lo[j], lo[i]]); }
  f.forEach((q, i) => { const p = q.map(k => v[k]), m = V3.cross(V3.sub(p[1], p[0]), V3.sub(p[2], p[0])), c = p[0]; if (V3.dot(m, c) < 0) f[i] = [...q].reverse(); });
  return { seed, v, f };
};
const lowest = (M, R, k) => Math.max(...M.v.map(v => mulV(R, v)[1])) * k;
const floorAt = x => 792 + (x - 950) * 0.1;
const SHARDS = (() => {
  const r = rng(77), out = [], N = 100;
  const add = (kind, M, x, y, rx, ry, rz, k) => {
    const ang = Math.atan2(y, x), sp = 90 + r() * 190, aim = 836 + 232 * r(); let vx = (aim - CX - x) * 1.25, vy = Math.sin(ang) * sp * 0.7 - 70 - r() * 150, X = CX + x, Y = CY + y, w = [(r() - 0.5) * 9, (r() - 0.5) * 9, (r() - 0.5) * 7], a = [rx, ry, rz], rest = 0; const depth = r() * 58, tr = [];
    const goal = kind === 'blade' ? [1.02 + r() * 0.22, (r() - 0.5) * 0.3, (r() - 0.5) * 0.3] : [0.1 + r() * 0.15, r() * 6, (r() - 0.5) * 0.12];
    for (let i = 0; i < N; i++) {
      tr.push([X, Y, a[0], a[1], a[2], rest]);
      if (rest && kind !== 'dust') a = a.map((v, j) => v + (goal[j] + Math.round((v - goal[j]) / 6.283) * 6.283 - v) * 0.4);
      const fl = floorAt(X) + depth;
      if (!rest) for (let q = 0; q < 4; q++) { vy += 1000 / 96; X += vx / 96; Y += vy / 96; a = a.map((v, j) => v + w[j] / 96); if (X < 828 && vx < 0) vx = Math.abs(vx) * 0.35; if (X > 1072 && vx > 0) vx *= -0.3; const lo = kind === 'dust' ? 0 : lowest(M, rotXYZ(...a), k); if (Y + lo > fl && vy > 0) { Y = fl - lo; if (vy > 120) { vy *= -0.27; vx *= 0.5; w = w.map(v => v * 0.45); } else { rest = i + 1; break; } } }
      else Y = floorAt(X) + depth - (kind === 'dust' ? 0 : lowest(M, rotXYZ(...a), k));
    }
    out.push({ kind, M, tr, k, depth: tr[N - 1][1], y: floorAt(tr[N - 1][0]) + depth, order: r(), size: r() });
  };
  LATTICE.forEach((e, i) => { const l = e.m.v[3][0], cx = e.x + Math.cos(e.a) * l / 2, cy = e.y + Math.sin(e.a) * l / 2, ca = Math.cos(e.a), sa = Math.sin(e.a), M = { ...e.m, o: null, v: e.m.v.map(([u, v, w]) => [ca * (u - l / 2) - sa * v, sa * (u - l / 2) + ca * v, w]) }; M.v.push([0, 0, -4]); M.f = M.f.concat([[1, 0, 8], [2, 1, 8], [3, 2, 8], [4, 3, 8], [5, 4, 8], [0, 5, 8]]); if (i % 3 !== 0 || l > 45) add('blade', M, cx, cy, 0, 0, 0, 0.62 + r() * 0.25); });
  for (let i = 0; i < 17; i++) { const s = 9 + r() * r() * 22, an = r() * 6.283, d = r() * 80; add('chunk', chunk(r, s, i * 3.1), Math.cos(an) * d, Math.sin(an) * d, r() * 6, r() * 6, r() * 6, 1); }
  for (let i = 0; i < 130; i++) { const an = r() * 6.283, d = r() * 135; add('dust', null, Math.cos(an) * d, Math.sin(an) * d, 0, 0, r() * 6, 0.7 + r() * r() * 2); }
  return out.sort((p, q) => p.y - q.y);
})();

function spark(g, x, y, r, a, rot = 0) { if (a <= 0.01) return; g.save(); g.translate(x, y); g.rotate(rot); g.globalAlpha = Math.min(1, a); g.fillStyle = '#fff'; g.beginPath(); for (let k = 0; k < 8; k++) { const q = k * Math.PI / 4, d = k % 2 ? r * 0.11 : k % 4 ? r * 0.6 : r; g.lineTo(Math.sin(q) * d, -Math.cos(q) * d); } g.closePath(); g.fill(); g.restore(); }
function streaks(g, x, y, t, seed, r0, r1, n, a, rgb = '190,238,255') { const r = rng(seed); g.save(); g.translate(x, y); for (let i = 0; i < n; i++) { const an = r() * 6.283, w = 0.006 + r() * 0.022, l = lerp(r0, r1, r()), f = r0 * (0.35 + r() * 0.5); g.beginPath(); g.moveTo(Math.cos(an) * f, Math.sin(an) * f); g.lineTo(Math.cos(an - w) * l, Math.sin(an - w) * l); g.lineTo(Math.cos(an + w) * l, Math.sin(an + w) * l); g.closePath(); g.fillStyle = rad(g, 0, 0, l, [0, `rgba(${rgb},${a})`], [0.5, `rgba(${rgb},${a * 0.7})`], [1, `rgba(${rgb},0)`]); g.fill(); } g.restore(); }
const crackSet = (() => { const r = rng(5); return Array.from({ length: 11 }, (_, i) => { let x = 0, y = 0, a = i / 11 * 6.283 + r() * 0.4; const p = [[0, 0]], twig = []; for (let q = 0; q < 11; q++) { a += (r() - 0.5) * 1.2; x += Math.cos(a) * 14; y += Math.sin(a) * 14; p.push([x, y]); if (r() < 0.35) { const b = a + (r() < 0.5 ? 1 : -1) * (0.6 + r() * 0.5); twig.push([q + 1, [x, y], [x + Math.cos(b) * 16, y + Math.sin(b) * 16], [x + Math.cos(b + 0.3) * 27, y + Math.sin(b + 0.3) * 27]]); } } return { p, twig, late: r() * 0.35 }; }); })();

function lattice(g, t) {
  const tr = ramp(t, 2.6, T_BREAK), jx = tr * 3 * Math.sin(t * 71), jy = tr * 2.2 * Math.cos(t * 83), bob = Math.sin(t * 1.9) * 4, grow = clamp((t + 0.15) / 1.7), R = rotXYZ(0.16 * Math.sin(t * 0.9), 0.62 * Math.sin(t * 0.85 - 0.3), 0.05 * Math.sin(t * 0.6)), y = CY + bob + jy, x = CX + jx;
  for (const e of LATTICE) {
    const s = back(clamp((grow - e.born * 0.72) / 0.28)); if (s <= 0) continue; const ex = tr * tr * 5, r = Math.hypot(e.x, e.y) || 1, M = place({ ...e.m, v: e.m.v.map(v => [v[0] * s, v[1] * s, v[2] * s]) }, e.x + e.x / r * ex, e.y + e.y / r * ex, e.a);
    mesh(g, M, R, x, y, 1, { fa: 0.86, w: 0.9, lw: 1.3, a: clamp(s * 2) });
  }
  if (t > 2.85) { const k = ramp(t, 2.85, T_BREAK - 0.05); g.save(); g.translate(x, y); g.lineCap = 'round'; for (const c of crackSet) { const n = clamp((k - c.late) / (1 - c.late)) * 11; for (const [w, col] of [[5, 'rgba(120,215,255,.45)'], [1.9, '#ffffff']]) { g.lineWidth = w; g.strokeStyle = col; g.beginPath(); c.p.forEach((p, i) => { if (i <= n) { const q = mulV(R, [p[0], p[1], 9]); i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]); } }); for (const [i, a, b, d] of c.twig) if (i < n - 1) { g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.lineTo(d[0], d[1]); } g.stroke(); } } g.restore(); }
}
function gather(g, t, t0, n, dur, seed, spread) {
  const r = rng(seed);
  for (let i = 0; i < n; i++) { const born = t0 + r() * dur, life = 0.7 + r() * 0.6, u = (t - born) / life, a0 = r() * 6.283, d0 = spread * (0.7 + r() * 0.6), sz = 1.3 + r() * 2.6, target = 20 + r() * 110; if (u <= 0 || u >= 1) continue; const d = lerp(d0, target, ease(u)), a = a0 + u * u * 2.1; const x = CX + Math.cos(a) * d, y = CY + Math.sin(a) * d * 0.92, tx = Math.cos(a - 0.12) * (d + 20), ty = Math.sin(a - 0.12) * (d + 20) * 0.92; const nx = CY + ty - y, ny = x - CX - tx, nl = Math.hypot(nx, ny) || 1, hw = sz * 0.55; g.globalAlpha = Math.sin(u * Math.PI) * 0.85; g.fillStyle = lin(g, CX + tx, CY + ty, x, y, [0, 'rgba(150,220,255,0)'], [1, '#f2fcff']); g.beginPath(); g.moveTo(CX + tx, CY + ty); g.lineTo(x + nx / nl * hw, y + ny / nl * hw); g.lineTo(x - nx / nl * hw, y - ny / nl * hw); g.closePath(); g.fill(); }
  g.globalAlpha = 1;
}
function shards(g, t, front) {
  const F = clamp((t - T_BREAK) * 24, 0, 98.99), i = Math.floor(F), q = F - i;
  for (const s of SHARDS) {
    const melt = clamp((t - T_GROW - 0.35 - s.order * 1.9) / 1.2), stay = s.kind === 'chunk' && s.order > 0.62 ? 0.45 : 1, m = Math.min(melt, stay); if (m >= 1) continue;
    const A = s.tr[i], B = s.tr[i + 1], P = A.map((v, j) => lerp(v, B[j], q)), [x, y] = P, rest = A[5] > 0;
    if (s.kind === 'dust') { const tw = 0.55 + 0.45 * Math.sin(t * 5 + s.order * 40); g.globalAlpha = (1 - m) * (rest ? 0.45 + 0.4 * tw : 0.95); g.fillStyle = rest ? '#d6f2fc' : '#ffffff'; g.beginPath(); g.ellipse(x, y - 1, s.k * (rest ? 1.2 : 1), s.k * (rest ? 0.6 : 1), 0, 0, 7); g.fill(); g.globalAlpha = 1; continue; }
    const k = s.k * (1 - m * 0.75), R = rotXYZ(P[2], P[3], P[4]), dy = lowest(s.M, R, s.k) - lowest(s.M, R, k), fall = clamp(1 - (s.y - y) / 260);
    if (fall > 0.2) { const w = s.kind === 'chunk' ? 20 : 15; g.save(); g.globalAlpha = 0.42 * fall * (1 - m); g.fillStyle = '#2a1512'; g.beginPath(); g.ellipse(x + 4, s.y, w * k * 1.05, 4.5 * k, 0.1, 0, 7); g.fill(); g.restore(); }
    if (!rest && i > 1) { const Z = s.tr[Math.max(0, i - 2)]; const dx = x - Z[0], dy2 = y - Z[1], q2 = Math.hypot(dx, dy2) || 1, hw = 3.2 * k; g.fillStyle = lin(g, Z[0], Z[1], x, y, [0, 'rgba(170,225,250,0)'], [1, 'rgba(205,242,255,.3)']); g.beginPath(); g.moveTo(Z[0], Z[1]); g.lineTo(x - dy2 / q2 * hw, y + dx / q2 * hw); g.lineTo(x + dy2 / q2 * hw, y - dx / q2 * hw); g.closePath(); g.fill(); }
    mesh(g, s.M, R, x, y + dy, k, { back: true, fa: 0.8, w: 0.9, a: 1 - m * 0.55 });
    const gl = Math.pow(Math.max(0, Math.sin(t * 1.3 + s.order * 25)), 24); if (rest && gl > 0.05) spark(g, x, y - 6 * k, 11, gl * (1 - m));
  }
}
const BURST = (() => { const r = rng(404); return Array.from({ length: 150 }, () => { const a = r() * 6.283, l = 7 + r() * r() * 30; return { a, v: 260 + r() * 820, d0: 20 + r() * 110, life: 0.45 + r() * 0.6, spin: (r() - 0.5) * 16, k: r() * 6, up: r() * 120, m: r() < 0.6 ? blade(l, l * 0.34, l * 0.16, r() * 9) : null, z: 1 + r() * 2.4 }; }); })();
function burst(g, b) { for (const s of BURST) { const u = b / s.life; if (u >= 1) continue; const d = s.d0 + s.v * (1 - Math.exp(-3.4 * b)) / 3.4, x = CX + Math.cos(s.a) * d, y = CY + Math.sin(s.a) * d * 0.9 - s.up * b + 420 * b * b, k = 1 - u * u; if (s.m) mesh(g, s.m, rotXYZ(s.k + s.spin * b, s.spin * b * 0.6, s.a), x, y, k, { back: true, fa: 0.85, w: 0.7, noLine: true, a: 1 - u ** 3 }); else { g.globalAlpha = 1 - u; g.fillStyle = '#fff'; g.beginPath(); g.arc(x, y, s.z * k, 0, 7); g.fill(); g.globalAlpha = 1; } } }
function flower(g, t) {
  const q = t - T_GROW - 0.75; if (q < 0) return; const bob = Math.sin(t * 1.5) * 4, R = rotXYZ(0.14 * Math.sin(t * 0.95 + 1), 0.34 * Math.sin(t * 0.8 + 0.4), (1 - ease(q / 2.6)) * -0.75), y = CY + bob;
  const order = [0, 3, 1, 4, 2, 5];
  for (let k = 0; k < 6; k++) {
    const u = clamp((q - 0.18 - order[k] * 0.07) / 1.35); if (u <= 0) continue; const s = back(u), w = lerp(0.45, 1, ease(u * 1.1 - 0.1)), fold = (1 - ease(u)) * 18;
    const M = place({ seed: k * 2.3, o: PETAL.o, f: PETAL.f, v: PETAL.v.map(v => [v[0] * s, v[1] * s * w, v[2] * s + fold * v[0] / 142]) }, 0, 0, HEX + k * Math.PI / 3);
    mesh(g, M, R, CX, y, 1, { back: true, fa: 0.84, w: 1.25, lw: 2.1 });
    const an = HEX + k * Math.PI / 3, gl = (t * 0.42 + k * 0.29) % 1; if (u > 0.95 && gl < 0.4) { const p = gl / 0.4, z = mulV(R, [Math.cos(an) * (30 + 110 * p), Math.sin(an) * (30 + 110 * p), 12]); g.save(); trace(g, M.o.map(i => { const v = mulV(R, M.v[i]); return [CX + v[0], y + v[1]]; })); g.closePath(); g.clip(); g.translate(CX + z[0], y + z[1]); g.rotate(an + 0.5); g.fillStyle = lin(g, -20, 0, 20, 0, [0, 'rgba(255,255,255,0)'], [0.5, `rgba(255,255,255,${0.7 * Math.sin(p * Math.PI)})`], [1, 'rgba(255,255,255,0)']); g.fillRect(-20, -80, 40, 160); g.restore(); }
    if (u > 0.95) { const z = mulV(R, [Math.cos(an) * 142, Math.sin(an) * 142, 0]); spark(g, CX + z[0], y + z[1], 24, Math.pow(Math.max(0, Math.sin(t * 1.7 + k * 1.9)), 10)); }
  }
  for (let k = 0; k < 6; k++) { const u = clamp((q - 0.02 - k * 0.05) / 0.8); if (u <= 0) continue; const s = back(u); mesh(g, place({ seed: k + 9, o: BUD.o, f: BUD.f, v: BUD.v.map(v => v.map(c => c * s)) }, 0, 0, HEX + k * Math.PI / 3), R, CX, y, 1, { w: 1.1, lw: 1.7, fa: 0.95 }); }
  const c = back(q / 0.6), pts = []; for (let k = 0; k < 12; k++) { const a = k * Math.PI / 6 + HEX, d = (k % 2 ? 19 : 13) * c, z = mulV(R, [Math.cos(a) * d, Math.sin(a) * d, 16]); pts.push([CX + z[0], y + z[1]]); } trace(g, pts); g.closePath(); g.fillStyle = rad(g, CX, y, 22, [0, '#ffffff'], [0.5, '#e2faff'], [1, '#8fdcf4']); g.fill(); g.lineWidth = 1.3; g.strokeStyle = '#ffffff'; g.stroke();
}
const ringAt = t => { const q = t - T_GROW - 2.0; return { a: ramp(q, 0, 1.3), y: CY + Math.sin(t * 1.5) * 4, R: 158 * lerp(0.62, 1, back(q / 1.4)) }; };
const dense = (th, t) => 0.5 + 0.28 * Math.sin(th * 2 - t * 0.5) + 0.22 * Math.sin(th * 5 + t * 0.35 + 1.3);
function ring(g, t) { const { a, y, R } = ringAt(t), n = 180; if (a <= 0) return; for (const [w, k] of [[17, 0.13], [8, 0.3], [3, 0.42]]) for (let i = 0; i < n; i++) { const th = i / n * 6.283; g.beginPath(); g.arc(CX, y, R + Math.sin(th * 3 + t) * 1.5, th, th + 6.283 / n + 0.012); g.lineWidth = w * (0.5 + dense(th, t)); g.strokeStyle = `rgba(205,232,255,${k * a * Math.pow(dense(th, t), 1.6)})`; g.stroke(); } }
function ringDust(g, t) { const { a, y, R } = ringAt(t); if (a <= 0) return; g.save(); const r = rng(61); g.fillStyle = '#f2fbff'; for (let i = 0; i < 620; i++) { const th = r() * 6.283 + t * (0.1 + r() * 0.12), d = R + (r() + r() + r() - 1.5) * (r() < 0.15 ? 34 : 9), z = 0.35 + r() * r() * 1.3; g.globalAlpha = a * (0.35 + 0.65 * Math.abs(Math.sin(t * (1 + r() * 2) + i))) * (0.15 + dense(th, t) * 0.75); g.beginPath(); g.arc(CX + Math.cos(th) * d, y + Math.sin(th) * d, z, 0, 7); g.fill(); if (i < 9) spark(g, CX + Math.cos(th) * d, y + Math.sin(th) * d, 14, a * Math.pow(Math.max(0, Math.sin(t * 1.9 + i * 2.2)), 8)); } g.restore(); }
function swirl(g, t, side) {
  const m = t - T_GROW - 0.25; if (m <= 0 || m > 4.2) return;
  for (let k = 0; k < 4; k++) {
    const head = clamp((m - k * 0.22) / 1.7), tail = clamp((m - 1.25 - k * 0.22) / 1.9); if (head <= tail) continue;
    const at = v => { const e = Math.pow(v, 0.8), an = k * 1.571 + v * 7.4 + 0.4, R = lerp(118, 34, ease(v)) * (0.8 + 0.2 * Math.sin(v * 9 + k)); return [CX - 8 + Math.cos(an) * R, lerp(842, CY + 6, e) + Math.sin(an) * R * 0.3, Math.sin(an)]; };
    for (let j = 0; j < 4; j++) { let run = []; const flush = () => { if (run.length > 3) ink(g, run, 13 - j * 3, { raw: true, a: 0.3, b: 0.3, color: `rgba(${j < 2 ? '170,222,250' : '236,250,255'},${0.16 + j * 0.09})` }); run = []; }; for (let i = 0; i <= 90; i++) { const v = lerp(tail, head, i / 90), [x, y, z] = at(v); if ((z >= 0 ? 1 : -1) === side) run.push([x + (j - 1.5) * 3.4 * Math.sin(v * 13 + j), y + (j - 1.5) * 4.6]); else flush(); } flush(); }
    if (side > 0 && head < 1) { const [x, y] = at(head); spark(g, x, y, 20, 0.95, t * 2); }
    const r = rng(90 + k); for (let i = 0; i < 26; i++) { const v = tail + (head - tail) * r(), [x, y, z] = at(v), ox = r(), oy = r(); if ((z >= 0 ? 1 : -1) !== side) continue; g.globalAlpha = 0.8; g.fillStyle = '#fff'; g.beginPath(); g.arc(x + (ox - 0.5) * 26, y + (oy - 0.5) * 26, 1.6, 0, 7); g.fill(); } g.globalAlpha = 1;
  }
}
const PUFF = (() => { const c = canvas(256, 256), g = c.getContext('2d'); g.fillStyle = rad(g, 128, 128, 128, [0, 'rgba(210,235,255,.55)'], [0.5, 'rgba(190,222,250,.2)'], [1, 'rgba(190,222,250,0)']); g.fillRect(0, 0, 256, 256); return c; })();
const puff = (g, x, y, rx, ry, a) => { if (a <= 0) return; g.globalAlpha = a; g.drawImage(PUFF, x - rx, y - ry, 2 * rx, 2 * ry); g.globalAlpha = 1; };
function wisp(g, x0, y0, h, amp, t, ph, grow, a) {
  for (let j = 0; j < 5; j++) {
    const p = [], off = (j - 2) * 2.6; for (let i = 0; i <= 40; i++) { const v = i / 40 * grow, sx = Math.sin(v * 5.6 - t * 1.25 + ph) * amp * (0.25 + v) + Math.sin(v * 11 - t * 1.9 + ph * 2 + j * 0.35) * amp * 0.22 * v + off * (0.4 + v * 1.7), Y = y0 - h * v + Math.cos(v * 5.6 - t * 1.25 + ph) * amp * 0.3 * v; p.push([x0 + sx, Y]); }
    ink(g, p, 3 + (j % 3) * 3.4, { raw: true, a: 0.3, b: 0.7, color: `rgba(214,238,255,${a * (0.42 - j * 0.045)})` });
  }
  if (grow > 0.7) { const v = grow, X = x0 + Math.sin(v * 5.6 - t * 1.25 + ph) * amp * (0.25 + v), Y = y0 - h * v, p = [], d = Math.cos(ph) > 0 ? 1 : -1; for (let i = 0; i <= 44; i++) { const w = i / 44, an = -1.57 + d * w * 7.6, q = 17 * (1 - w * 0.86) * ramp(grow, 0.7, 1); p.push([X + Math.cos(an) * q * d + d * 6 * w, Y - 17 * ramp(grow, 0.7, 1) - Math.sin(an) * -q]); } ink(g, p, 6, { raw: true, a: 0.3, b: 0.8, color: `rgba(218,240,255,${a * 0.38})` }); }
}
const WISPS = [[878, 838, 118, 20, 0.4], [930, 822, 150, 24, 2.1], [975, 846, 128, 19, 3.6], [1022, 830, 138, 22, 5.2], [905, 850, 95, 16, 1.3], [1000, 812, 108, 18, 4.4]];
function mist(g, t) {
  const r = rng(31), b = t - T_BREAK, m = t - T_GROW;
  if (b > 0.5 && b < 3.4) for (let i = 0; i < 26; i++) { const u = (b - 0.5 - r() * 0.5) / (1.3 + r() * 1.2), dir = r() * 2 - 1, x = 950 + dir * (40 + 120 * ease(u)), y = 832 + r() * 22 - 16 * u; if (u > 0 && u < 1) puff(g, x, y, 40 + 60 * u, 13 + 16 * u, 0.42 * Math.sin(Math.pow(u, 0.6) * Math.PI)); }
  if (b > 1.2 && m < 0.6) { const a = ramp(b, 1.2, 3) * (1 - ramp(m, 0, 0.6)); WISPS.slice(0, 3).forEach(([x, y, h, am, ph], i) => wisp(g, x + 20, y, h * 0.55, am * 0.6, t, ph, 1, 0.5 * a)); }
  if (m > 0.2) {
    for (let i = 0; i < 60; i++) { const born = r() * 3.4, life = 1.6 + r() * 1.4, u = (m - 0.2 - born) / life, x0 = 840 + r() * 230, y0 = 835 + r() * 20, sd = r() * 6.283, sz = 26 + r() * 46; if (u <= 0 || u >= 1) continue; const e = ease(u), an = sd + u * 3.2, d = 130 * (1 - e) + 60, X = lerp(x0, CX + Math.cos(an) * d, e), Y = lerp(y0, CY + Math.sin(an) * d * 0.8 + 40, e); puff(g, X, Y, sz * (0.7 + u), sz * (0.45 + u * 0.5), 0.3 * Math.sin(u * Math.PI)); }
    WISPS.forEach(([x, y, h, am, ph], i) => { if (i < 5 && m > 1.6 + i * 0.2) wisp(g, x, y, h, am, t, ph, Math.max(0.05, ramp(m, 1.6 + i * 0.2, 3.4 + i * 0.2)), 0.9 * ramp(m, 1.6 + i * 0.2, 3)); });
    for (let i = 0; i < 9; i++) puff(g, 830 + i * 31 + Math.sin(t * 0.8 + i) * 16, 846 + Math.sin(i * 2) * 8, 64, 17, 0.34 * ramp(m, 0.3, 1.6));
  }
}
function motes(g, t, k) { const r = rng(17); for (let i = 0; i < 70; i++) { const life = 2.6 + r() * 2.4, u = ((t + r() * 9) / life) % 1, a0 = r() * 6.283, d = 70 + r() * 230, x = CX + Math.cos(a0 + u * 0.9) * d * (0.7 + u * 0.5), y = CY + Math.sin(a0 + u * 0.9) * d * 0.8 + 60 * u, z = 0.9 + r() * 2; g.globalAlpha = k * Math.sin(u * Math.PI) * 0.85; g.fillStyle = '#e8f9ff'; g.beginPath(); g.arc(x, y, z, 0, 7); g.fill(); if (i % 9 === 0) spark(g, x, y, 10 + r() * 8, k * Math.sin(u * Math.PI) * Math.pow(Math.abs(Math.sin(t * 2 + i)), 6)); } g.globalAlpha = 1; }
