// Acting: poses are keyed as targets and reached through springs, so the head, arm, fingers and hair start and settle at different times.
const LEAN = [18, 6];
const SHOTS = [
  { from: 0, to: 5.7, look: [[0, 'crystal'], [2.05, 'hand'], [2.55, 'crystal'], [4.95, 'shards']], blink: [1.35, 5.3], keys: {
    yaw: [[0, 6], [0.5, 12], [2.5, 15], [4.02, 0, 3.4], [4.75, 7], [5.0, 9]], pitch: [[0, 11], [0.6, 5], [2.0, 8], [2.6, 4], [4.02, -7, 3.4], [4.6, 6], [4.98, 17]], roll: [[0, 1], [1.2, -2], [2.9, -4], [4.02, 5, 3], [4.7, 1], [5.1, -2]],
    hx: [[0, 4], [0.8, 0], [2.4, -7], [3.2, -12], [4.02, 19, 3.4], [4.6, 6], [5.1, 1]], hy: [[0, 3], [0.8, 0], [4.02, -5, 3.4], [4.7, 4]], lean: [[0, 3], [0.9, 0], [2.4, -7], [3.3, -10], [4.02, 13, 3], [4.7, 4], [5.2, 1]], turn: [[0, 0], [2.4, -3], [4.02, 4, 3], [4.8, 0]], sink: [[0, 0], [2.8, -2], [4.02, -6, 3.4], [4.6, 1], [5.1, 5, 1]],
    shoulder: [[0, -0.05], [0.4, 0.02], [2.4, 0.05], [4.02, -0.13, 3.4], [4.7, -0.04], [5.1, -0.045]], elbow: [[0, -0.07], [0.35, 0.1], [1.4, 0.03], [2.5, 0.12], [3.3, 0.16], [4.02, -0.04, 3.4], [4.6, 0.05], [5.0, 0.01]], wrist: [[0, -0.12], [0.5, 0.1], [1.5, 0], [2.8, 0.1], [4.02, 0.3, 4], [4.5, -0.02], [5.1, -0.14]],
    f0: [[0, 0.3], [0.55, -0.06], [2.7, 0.14], [4.02, -0.26, 5], [4.45, 0.24], [5.1, 0.12]], f1: [[0, 0.34], [0.62, -0.05], [2.75, 0.2], [4.03, -0.3, 5], [4.5, 0.3], [5.15, 0.16]], f2: [[0, 0.36], [0.7, -0.04], [2.8, 0.24], [4.05, -0.32, 5], [4.55, 0.34], [5.2, 0.18]], f3: [[0, 0.38], [0.78, -0.04], [2.85, 0.28], [4.07, -0.34, 5], [4.6, 0.36], [5.25, 0.2]], f4: [[0, 0.2], [0.6, -0.04], [2.8, 0.12], [4.02, -0.2, 5], [4.5, 0.18], [5.2, 0.06]],
    open: [[0, 0.9], [0.5, 1], [2.7, 1.06], [4.0, 0.08, 7], [4.24, 1.1, 5], [4.9, 0.92]], brow: [[0, 0], [0.8, 0.25], [2.6, -0.1], [4.0, 0.2, 6], [4.25, 1, 5], [4.95, 0.15]], frown: [[0, 0], [2.6, 0.45], [4.0, 1.1, 7], [4.25, 0, 4], [5.05, 0.1]], mouth: [[0, 0], [4.04, 0.3, 6], [4.6, 0.06], [4.95, 0]], wind: [[0, 0.1], [2.8, 0.25], [4.02, 2.6, 6], [4.22, 0.3, 2.4], [5, 0.08]] } },
  { from: 5.7, to: 8.8, look: [[5.7, 'nib'], [8.34, 'shards'], [8.62, 'crystal']], blink: [7.5, 8.42], keys: {
    yaw: [[5.7, 1], [7.4, -2], [8.3, 9]], pitch: [[5.7, 25], [7.45, 27], [8.32, 13]], roll: [[5.7, -5], [6.6, -6.5], [7.5, -4], [8.3, -2]], hx: [[5.7, -6], [7.3, -3], [8.3, -9]], hy: [[5.7, 6], [8.3, 2]], lean: [[5.7, -10], [7.4, -7], [8.3, -11]], turn: [[5.7, 0]], sink: [[5.7, 3], [8.35, 0]],
    open: [[5.7, 0.98]], brow: [[5.7, 0.2], [8.34, 0.35]], frown: [[5.7, 0], [8.34, 0]], mouth: [[5.7, 0]], wind: [[5.7, 0.08]] } },
  { from: 8.8, to: 15.2, look: [[8.8, 'paper'], [9.42, 'cedric'], [11.55, 'aside'], [11.95, 'cedric'], [13.3, 'shards']], blink: [9.36, 10.95, 13.26], long: [[14.35, 0.34]], keys: {
    yaw: [[8.8, 1], [9.5, 13], [11.6, 10], [12.0, 14], [13.45, 6]], pitch: [[8.8, 27], [9.52, 0], [11.9, -2], [13.42, 10], [14.3, 13]], roll: [[8.8, -4], [9.6, 1], [11.9, -5], [13.5, 1], [14.4, 3]], hx: [[8.8, -4], [9.5, -8], [11.95, 1], [13.4, -3]], hy: [[8.8, 5], [9.5, 0], [13.4, 3], [14.35, 6, 0.8]], lean: [[8.8, -6], [9.6, -9], [11.95, -2], [13.5, -5]], turn: [[8.8, 0], [9.6, -4], [13.5, 0]], sink: [[8.8, 3], [9.6, 0], [13.9, -5, 0.9], [14.45, 7, 0.8]],
    open: [[8.8, 0.95], [9.42, 1.03], [11.95, 0.82], [13.3, 0.96]], brow: [[8.8, 0.2], [9.5, 0.75], [10.7, 0.35], [11.95, 0.1], [13.4, 0.2]], frown: [[8.8, 0.1], [9.5, 0], [11.9, 0.3], [13.5, 0]], mouth: [[8.8, 0], [14.4, 0.05], [14.95, 0]], wind: [[8.8, 0.1]] } },
  { from: 15.2, to: 21.3, look: [[15.2, 'crystal'], [17.5, 'hand'], [17.95, 'crystal'], [19.35, 'high'], [20.3, 'crystal']], blink: [18.35, 20.32], shut: [15.32, 16.62], keys: {
    yaw: [[15.2, 5], [16.4, 9], [16.9, 13], [19.3, 12]], pitch: [[15.2, 13], [15.75, 1, 0.9], [16.45, 9], [16.95, 5], [19.3, -5], [20.4, 1]], roll: [[15.2, 2], [16.4, -1], [17.6, -5], [19.4, -2], [20.4, -6]], hx: [[15.2, 3], [16.5, 0], [17.4, -9], [18.95, 5], [20.0, -3]], hy: [[15.2, 5], [15.7, -2, 0.9], [16.4, 3], [18.9, -2]], lean: [[15.2, 3], [15.7, 5, 0.9], [16.5, -2], [17.5, -8], [18.95, 4], [20.0, -3]], turn: [[15.2, 0], [17.4, -4], [19, 1]], sink: [[15.2, 5], [15.6, -7, 0.8], [16.4, 3], [17.2, 0], [18.95, -4]],
    shoulder: [[15.2, -0.05], [16.25, 0.03], [17.2, -0.01], [18.95, 0.06], [20.1, 0.02]], elbow: [[15.2, -0.01], [15.9, 0.02], [16.35, 0.14], [17.3, 0.05], [18.9, 0.18], [20, 0.09]], wrist: [[15.2, -0.25], [16.4, 0.14], [17.3, -0.05], [18.95, 0.12], [20.1, 0]],
    f0: [[15.2, 0.42], [16.45, -0.14], [17.4, 0.05], [18.9, -0.12], [20, 0.04]], f1: [[15.2, 0.5], [16.53, -0.16], [17.48, 0.08], [18.98, -0.14], [20.1, 0.06]], f2: [[15.2, 0.54], [16.62, -0.16], [17.57, 0.1], [19.06, -0.14], [20.2, 0.08]], f3: [[15.2, 0.58], [16.72, -0.18], [17.67, 0.13], [19.15, -0.15], [20.3, 0.1]], f4: [[15.2, 0.3], [16.5, -0.12], [17.5, 0.03], [18.95, -0.1], [20.1, 0.02]],
    open: [[15.2, 0.95], [16.62, 1], [18.9, 1.1]], brow: [[15.2, 0.1], [15.7, 0.35], [16.65, 0.1], [18.9, 0.85], [20.2, 0.5]], frown: [[15.2, 0], [16.4, 0.4], [17.8, 0.1], [18.9, 0]], mouth: [[15.2, 0], [15.6, 0.1], [16.2, 0], [19.0, 0.12], [20.3, 0.03]], wind: [[15.2, 0.06], [16.5, 0.35], [18.95, 1.3, 3], [19.4, 0.5], [20.4, 0.35]] } },
  { from: 21.3, to: 25, look: [[21.3, 'crystal'], [22.35, 'high'], [23.75, 'crystal']], blink: [22.32, 24.2], keys: {
    yaw: [[21.3, 10], [22.4, 13], [23.8, 15]], pitch: [[21.3, 6], [22.35, -4, 0.9], [23.8, 1, 0.8]], roll: [[21.3, -1], [22.4, -3], [23.7, -7, 0.7]], hx: [[21.3, 2], [22.4, -4], [23.8, -8]], hy: [[21.3, 2], [22.4, -1]], lean: [[21.3, 1], [22.5, -4], [23.8, -7]], turn: [[21.3, 0], [22.5, -3]], sink: [[21.3, 1], [22.3, -5, 0.8], [23.6, 3, 0.8]],
    open: [[21.3, 1], [22.35, 1.13], [23.9, 0.93, 1.2]], brow: [[21.3, 0.3], [22.3, 0.95], [23.8, 0.6]], frown: [[21.3, 0]], mouth: [[21.3, 0], [22.45, 0.26], [23.7, 0.1, 1.2]], wind: [[21.3, 0.35], [22.6, 0.5], [23.8, 0.3]] } }
];
const TUNE = { yaw: [1.35, 0.78], pitch: [1.45, 0.76], roll: [1.0, 0.72], hx: [1.2, 0.74], hy: [1.4, 0.74], lean: [0.85, 0.78], turn: [0.9, 0.8], sink: [1.1, 0.85], shoulder: [1.0, 0.68], elbow: [1.25, 0.62], wrist: [1.6, 0.55], open: [3.2, 1], brow: [2.4, 0.85], frown: [2.4, 0.9], mouth: [2.6, 0.9], wind: [1.2, 1], f0: [2.1, 0.6], f1: [2.0, 0.6], f2: [1.9, 0.6], f3: [1.8, 0.6], f4: [2.0, 0.6] };
const HAIR = { tail: [[1.75, 1], [1.35, 1.2], [1.08, 1.25], [0.9, 1.25]], lockL: [[2.0, 0.7], [1.45, 1.5]], lockR: [[2.1, 0.7], [1.5, 1.5]], bang: [[2.5, 1]] };
const RATE = 96;
const noise = (t, k) => 0.6 * Math.sin(t * 0.9 + k * 2.1) + 0.4 * Math.sin(t * 1.73 + k * 4.7);

const TRACK = SHOTS.map(shot => {
  const n = Math.ceil((shot.to - shot.from) * RATE) + 2, out = {}, val = {}, vel = {}, names = Object.keys(TUNE), dt = 1 / RATE;
  for (const c of names) { const k = shot.keys[c] || [[shot.from, 0]]; val[c] = k[0][1]; vel[c] = 0; out[c] = new Float32Array(n); }
  const hair = {}; for (const h in HAIR) hair[h] = HAIR[h].map(() => ({ d: 0, v: 0, out: new Float32Array(n) }));
  let last = null, lastV = null;
  // A run-up before the cut lets the hair settle into the shot instead of starting from rest.
  for (let i = -RATE; i < n; i++) {
    const t = shot.from + i * dt;
    if (i >= 0) for (const c of names) { const keys = shot.keys[c] || [[shot.from, 0]]; let q = keys[0]; for (const k of keys) if (k[0] <= t) q = k; const w = 6.2832 * (q[2] || TUNE[c][0]); vel[c] += (w * w * (q[1] - val[c]) - 2 * TUNE[c][1] * w * vel[c]) * dt; val[c] += vel[c] * dt; out[c][i] = val[c]; }
    const base = val.hx + val.lean, root = { tail: base + 62 * Math.sin(val.yaw * 0.01745), lockL: base - 70 * Math.sin(val.yaw * 0.01745), lockR: base - 120 * Math.sin(val.yaw * 0.01745), bang: base - 145 * Math.sin(val.yaw * 0.01745) }, V = {}, A = {};
    for (const h in root) { V[h] = last ? (root[h] - last[h]) / dt : 0; A[h] = lastV ? (V[h] - lastV[h]) / dt : 0; } last = root; lastV = V;
    for (const h in HAIR) hair[h].forEach((s, j) => {
      const [f, gain] = HAIR[h][j], w = 6.2832 * f, up = j ? hair[h][j - 1].d : 0, gust = val.wind * (h === 'tail' ? 15 : h === 'bang' ? 4 : 9) * (0.75 + 0.45 * Math.sin(t * 4.3 - j * 0.9) + 0.3 * Math.sin(t * 7.1 - j * 1.4 + 1)) + 1.3 * Math.sin(t * 1.5 - j * 0.8);
      s.v += (w * w * (up * 1.12 + gust - s.d) - 2 * 0.2 * w * s.v - clamp(A[h], -1600, 1600) * gain * (h === 'bang' ? 0.3 : 0.62)) * dt; s.d += s.v * dt; if (i >= 0) s.out[i] = s.d;
    });
  }
  return { ...shot, out, hair };
});

const TARGET = {
  crystal: t => [CX, CY + (t > T_GROW ? Math.sin(t * 1.5) * 4 : 0), 90], high: t => [CX + 30, CY - 130, 90], hand: () => [1055, 700, 110], shards: () => [935, 812, 170], paper: () => [1165, 925, 200], cedric: () => [-500, 425, 420], aside: () => [300, 700, 500], nib: t => { const p = nibAt(t); return [p[0], p[1], 200]; }
};
// Yaw and elevation from her eyes to a point; x, y are scene pixels, z is the distance towards the camera.
const aim = (E, T) => [Math.atan2(E[0] - T[0], T[2]) / DEG, Math.atan2(T[1] - E[1], Math.hypot(E[0] - T[0], T[2])) / DEG];
function state(t) {
  const S0 = TRACK.find((s, i) => t < s.to || i === TRACK.length - 1), f = clamp((t - S0.from) * RATE, 0, S0.out.yaw.length - 1.001), i = Math.floor(f), at = a => lerp(a[i], a[i + 1], f - i), v = n => at(S0.out[n]);
  const s = { t, pose: S0.from === T_PEN ? 'PEN' : 'OPEN', blue: clamp(magicLevel(t)) };
  for (const c of ['hx', 'hy', 'lean', 'turn', 'sink', 'open', 'brow', 'frown', 'wind']) s[c] = v(c);
  s.yaw = v('yaw') + 0.9 * noise(t, 1); s.pitch = v('pitch') + 0.8 * noise(t, 2); s.roll = v('roll') + 0.6 * noise(t, 3); s.mouth = Math.max(0, v('mouth'));
  s.breath = Math.sin(t * 1.75); s.hy -= 1.6 * s.breath; s.shoulder = v('shoulder') + 0.006 * noise(t, 4); s.elbow = v('elbow') + 0.014 * noise(t, 5); s.wrist = v('wrist') + 0.03 * noise(t, 6); s.f = [0, 1, 2, 3, 4].map(k => v('f' + k) + 0.035 * noise(t * 1.2, 7 + k * 0.45));
  if (t > 2.7 && t < T_BREAK) { const k = ramp(t, 2.7, T_BREAK) * 0.012; s.elbow += k * Math.sin(t * 47); s.wrist += 1.6 * k * Math.sin(t * 53); }
  for (const h of ['tail', 'lockL', 'lockR']) s[h] = S0.hair[h].map(n => at(n.out)); s.bang = at(S0.hair.bang[0].out);
  const N = nibAt(t); s.pen = [(N[0] - HEAD_AT[0] - LEAN[0]) / HEAD_SCALE - NIB[0], (N[1] - HEAD_AT[1] - LEAN[1]) / HEAD_SCALE - NIB[1]]; s.penRoll = 0.02 * noise(t, 9) + N[2] * 0.004;
  const e = headRig(s), er = e.spot('eyeR', 274, 280), el = e.spot('eyeL', 157, 284), m = [(er[0] + el[0]) / 2, (er[1] + el[1]) / 2], off = s.pose === 'PEN' ? LEAN : [0, 0]; s.eyes = [HEAD_AT[0] + off[0] + m[0] * HEAD_SCALE, HEAD_AT[1] + off[1] + m[1] * HEAD_SCALE];
  let g = null; for (const [t0, name] of S0.look) { if (t < t0) break; const a = aim(s.eyes, TARGET[name](t)); g = g ? [0, 1].map(k => lerp(g[k], a[k], ramp(t, t0, t0 + 0.1))) : a; s.target = TARGET[name](t); s.targetName = name; }
  const q = Math.floor(t * 1.6); s.gaze = g; s.gx = clamp((35 + s.yaw - g[0] + Math.sin(q * 12.9) * 1.1) / 38, -1, 1); s.gy = clamp((g[1] - s.pitch + Math.sin(q * 7.7) * 0.8) / 32, -1, 1);
  for (const b of S0.blink) { const d = t - b; if (d > -0.1 && d < 0.2) s.open *= d < 0 ? 1 - ramp(d, -0.1, -0.01) : ramp(d, 0.03, 0.2); }
  for (const [b, w] of S0.long || []) { const d = t - b; if (d > -0.2 && d < w + 0.2) s.open *= d < 0 ? 1 - ramp(d, -0.2, 0) : ramp(d, w - 0.1, w + 0.2); }
  if (S0.shut) s.open *= 1 - ramp(t, S0.shut[0], S0.shut[0] + 0.22) * (1 - ramp(t, S0.shut[1], S0.shut[1] + 0.26));
  return s;
}

// Handwriting: the nib follows real letter strokes, the hand follows the nib, and the ink appears under it.
const SHEET = [[1156, 882], [1308, 904], [1222, 985], [1037, 958]];
const onSheet = (u, v) => [0, 1].map(k => lerp(lerp(SHEET[0][k], SHEET[1][k], u), lerp(SHEET[3][k], SHEET[2][k], u), v));
const WORDS = [[5.86, 6.42, 0.5, 0.12, 0.235], [6.5, 6.86, 0.5, 0.262, 0.335], [6.94, 7.4, 0.5, 0.362, 0.46], [7.72, 8.2, 0.63, 0.14, 0.25]];
function nibAt(t) {
  const letter = (w, k) => { const u = lerp(w[3], w[4], k), p = onSheet(u, w[2]), a = k * (w[1] - w[0]) * 27; return [p[0] + 1.7 * Math.sin(a + 0.6), p[1] - 2.6 * Math.sin(a) - 1.1 * Math.sin(a * 0.37 + w[0] * 5)]; };
  let prev = null;
  for (const w of WORDS) {
    if (t < w[0]) { const b = letter(w, 0), a = prev ? letter(prev, 1) : [b[0] - 8, b[1] - 12], t0 = prev ? prev[1] : T_PEN - 0.05, k = ramp(t, t0, w[0]), lift = (prev ? Math.sin(clamp((t - t0) / (w[0] - t0)) * Math.PI) : 1 - k) * (w[0] - t0 > 0.2 ? 11 : 4); return [lerp(a[0], b[0], k), lerp(a[1], b[1], k) - lift, lift]; }
    if (t <= w[1]) return [...letter(w, (t - w[0]) / (w[1] - w[0])), 0];
    prev = w;
  }
  const a = letter(prev, 1), k = ramp(t, prev[1], prev[1] + 0.35); return [a[0] + 7 * k, a[1] - 15 * k, 15 * k];
}
function handwriting(g, t) {
  g.save(); g.lineWidth = 1.5; g.lineCap = g.lineJoin = 'round'; g.strokeStyle = 'rgba(48,46,66,.92)';
  for (const w of WORDS) { if (t <= w[0]) break; g.beginPath(); for (let q = w[0]; q <= Math.min(t, w[1]); q += 0.008) { const p = nibAt(q); g.lineTo(p[0], p[1]); } g.stroke(); }
  g.restore();
}
