const TONE = { ink: '#1b151a', skin: '#fce0c9', skinS: '#d9ab96', coat: '#f4ecdf', coatS: '#c9bdb0', gold: '#c9a773', shirt: '#f6f7f8', shirtS: '#c6c5cf', hair: '#3b4254', hairD: '#262e3f', hairH: '#6f7489', brass: '#a8854a' };
const still = (x, y) => [x, y];

// q holds the same points in the current key pose; move() gets both, because hair sway depends on the place on the card.
function path(g, p, move, q = p) {
  const n = p.length / 2; let a = move(p[2 * n - 2], p[2 * n - 1], q[2 * n - 2], q[2 * n - 1]), b = move(p[0], p[1], q[0], q[1]);
  g.moveTo((a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
  for (let i = 0; i < n; i++) { const k = ((i + 1) % n) * 2, c = move(p[k], p[k + 1], q[k], q[k + 1]); g.quadraticCurveTo(b[0], b[1], (b[0] + c[0]) / 2, (b[1] + c[1]) / 2); b = c; }
  g.closePath();
}
// One stroke per line: a ribbon of varying width with round ends, so a contour never breaks up.
function stroke(g, p, w, ta, tb, color) {
  const n = p.length, len = [0];
  for (let i = 1; i < n; i++) len.push(len[i - 1] + Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]));
  const T = len[n - 1] || 1, L = [], R = [];
  for (let i = 0; i < n; i++) {
    const q = p[Math.min(n - 1, i + 1)], r = p[Math.max(0, i - 1)], d = Math.hypot(q[0] - r[0], q[1] - r[1]) || 1, u = len[i] / T;
    let k = 0.93 + 0.07 * Math.sin(len[i] * 0.03 + p[0][0]);
    if (ta) k *= 0.2 + 0.8 * Math.sin(Math.min(1, u / ta) * Math.PI / 2); if (tb) k *= 0.2 + 0.8 * Math.sin(Math.min(1, (1 - u) / tb) * Math.PI / 2);
    const h = w * k / 2, nx = -(q[1] - r[1]) / d * h, ny = (q[0] - r[0]) / d * h;
    L.push([p[i][0] + nx, p[i][1] + ny]); R.push([p[i][0] - nx, p[i][1] - ny]);
  }
  const run = s => { for (let i = 1; i < s.length - 1; i++) g.quadraticCurveTo(s[i][0], s[i][1], (s[i][0] + s[i + 1][0]) / 2, (s[i][1] + s[i + 1][1]) / 2); g.lineTo(...s[s.length - 1]); };
  g.beginPath(); g.moveTo(...L[0]); run(L);
  const cap = (a, b) => { const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; g.arc(m[0], m[1], Math.hypot(a[0] - b[0], a[1] - b[1]) / 2, Math.atan2(a[1] - m[1], a[0] - m[0]), Math.atan2(b[1] - m[1], b[0] - m[0]), true); };
  cap(L[n - 1], R[n - 1]); R.reverse(); g.lineTo(...R[0]); run(R); cap(R[n - 1], L[0]); g.closePath(); g.fillStyle = color; g.fill();
}
const pairs = (p, move, q = p) => { const o = []; for (let i = 0; i < p.length; i += 2) o.push(move(p[i], p[i + 1], q[i], q[i + 1])); return o; };
// Blends the key drawings: every pose stores, in tenths, how far each point of the layer is from the card.
function posed(name, w) {
  const L = HEAD.base[name], keys = Object.keys(w).filter(k => Math.abs(w[k]) > 1e-4 && HEAD.keys[k][name]).map(k => [w[k] / 10, HEAD.keys[k][name]]);
  const mix = (p, get) => { const q = new Float64Array(p); for (const [v, K] of keys) { const d = get(K); for (let i = 0; i < q.length; i++) q[i] += v * d[i]; } return q; };
  return { ...L, at: { shape: L.shape.map((p, i) => mix(p, K => K.shape[i])), fills: L.fills.map(([, S], i) => S.map((p, j) => mix(p, K => K.fills[i][j]))), lines: L.lines.map((l, i) => mix(l[4], K => K.lines[i])) } };
}
function layer(g, L, move = still, o = {}) {
  const at = L.at || {}, outline = () => { g.beginPath(); L.shape.forEach((s, i) => path(g, s, move, at.shape && at.shape[i])); };
  outline(); g.fillStyle = TONE[L.base]; g.fill();
  g.save(); outline(); g.clip();
  L.fills.forEach(([tone, shapes], i) => { g.beginPath(); shapes.forEach((s, j) => path(g, s, move, at.fills && at.fills[i][j])); g.fillStyle = TONE[tone]; g.fill('evenodd'); });
  if (o.inside) o.inside();
  g.restore();
  L.lines.forEach(([name, w, a, b, p], i) => { if (o.skip && o.skip.includes(name)) return; stroke(g, pairs(p, move, at.lines && at.lines[i]), w * (o.weight || 1), a, b, (o.colors && o.colors[name]) || o.color || TONE.ink); });
}
