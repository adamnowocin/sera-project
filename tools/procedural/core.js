const W = 1920, H = 1080;
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = t => { t = clamp(t); return t * t * (3 - 2 * t); };
const ramp = (t, a, b) => ease((t - a) / (b - a));
const back = t => { t = clamp(t); const c = 1.4; return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2; };
function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const canvas = (w = W, h = H) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
const cache = new Map();
function parse(s) {
  if (Array.isArray(s)) return s;
  if (!cache.has(s)) cache.set(s, s.trim().split(/\s+/).map(p => { const k = p.endsWith('!'); const [x, y] = p.replace('!', '').split(',').map(Number); return [x, y, k]; }));
  return cache.get(s);
}
let warp = null;
let inkScale = 1;
function sample(def, closed = false, n = 10) {
  let p = parse(def);
  if (warp) p = p.map(([x, y, k]) => { const [a, b] = warp(x, y); return [a, b, k]; });
  const m = p.length, out = [], count = closed ? m : m - 1;
  for (let i = 0; i < count; i++) {
    const p1 = p[i], p2 = p[(i + 1) % m];
    let p0 = closed ? p[(i - 1 + m) % m] : p[Math.max(0, i - 1)], p3 = closed ? p[(i + 2) % m] : p[Math.min(m - 1, i + 2)];
    if (p1[2]) p0 = p1;
    if (p2[2]) p3 = p2;
    const d = Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
    const lim = (a, b) => { const tx = (b[0] - a[0]) / 6, ty = (b[1] - a[1]) / 6, l = Math.hypot(tx, ty), f = l > d * 0.4 ? d * 0.4 / l : 1; return [tx * f, ty * f]; };
    const t1 = lim(p0, p2), t2 = lim(p1, p3);
    const c1 = [p1[0] + t1[0], p1[1] + t1[1]], c2 = [p2[0] - t2[0], p2[1] - t2[1]];
    for (let j = 0; j < n; j++) {
      const t = j / n, u = 1 - t;
      out.push([u * u * u * p1[0] + 3 * u * u * t * c1[0] + 3 * u * t * t * c2[0] + t * t * t * p2[0],
        u * u * u * p1[1] + 3 * u * u * t * c1[1] + 3 * u * t * t * c2[1] + t * t * t * p2[1]]);
    }
  }
  if (!closed) out.push([p[m - 1][0], p[m - 1][1]]);
  return out;
}
function trace(g, pts) { g.beginPath(); pts.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])); }
function fill(g, def, color) { trace(g, sample(def, true)); g.closePath(); g.fillStyle = color; g.fill(); }
function poly(g, pts, color) { trace(g, pts); g.closePath(); g.fillStyle = color; g.fill(); }
function ink(g, def, w = 2.4, o = {}) {
  const pts = Array.isArray(def) && o.raw ? def : sample(def, !!o.closed);
  if (o.closed) pts.push(pts[0]);
  const a = o.a ?? 0.25, b = o.b ?? 0.25, L = [], R = [], n = pts.length, ws = w * inkScale / 2;
  let len = [0];
  for (let i = 1; i < n; i++) len.push(len[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
  for (let i = 0; i < n; i++) {
    const q = pts[Math.min(n - 1, i + 1)], r = pts[Math.max(0, i - 1)], l = Math.hypot(q[0] - r[0], q[1] - r[1]) || 1;
    const nx = -(q[1] - r[1]) / l, ny = (q[0] - r[0]) / l, t = len[i] / (len[n - 1] || 1);
    let k = 1;
    if (!o.closed) { if (a) k *= Math.min(1, 0.12 + t / a); if (b) k *= Math.min(1, 0.12 + (1 - t) / b); }
    k *= 0.88 + 0.12 * Math.sin(len[i] * 0.045 + pts[0][0]);
    L.push([pts[i][0] + nx * ws * k, pts[i][1] + ny * ws * k]); R.push([pts[i][0] - nx * ws * k, pts[i][1] - ny * ws * k]);
  }
  poly(g, L.concat(R.reverse()), o.color || '#15121a');
}
function clipTo(g, def, fn) { g.save(); trace(g, sample(def, true)); g.closePath(); g.clip(); fn(); g.restore(); }
function shape(g, def, color, w = 2.4, shadows = [], scolor) {
  fill(g, def, color);
  if (shadows.length) clipTo(g, def, () => shadows.forEach(s => fill(g, s, scolor)));
  if (w) ink(g, def, w, { closed: true });
}
function lin(g, x0, y0, x1, y1, ...st) { const q = g.createLinearGradient(x0, y0, x1, y1); st.forEach(([o, c]) => q.addColorStop(o, c)); return q; }
function rad(g, x, y, r, ...st) { const q = g.createRadialGradient(x, y, 0, x, y, r); st.forEach(([o, c]) => q.addColorStop(o, c)); return q; }
function glow(g, x, y, r, rgb, a) { if (a <= 0) return; g.fillStyle = rad(g, x, y, r, [0, `rgba(${rgb},${a})`], [0.35, `rgba(${rgb},${a * 0.42})`], [1, `rgba(${rgb},0)`]); g.fillRect(x - r, y - r, 2 * r, 2 * r); }
