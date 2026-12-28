const DUR = 25, CX = 962, CY = 525, T_BREAK = 4.0, T_PEN = 5.7, T_CU = 8.8, T_MED = 15.2, T_GROW = 16.4, T_END = 21.3;
function magicLevel(t) { return t < T_BREAK ? 0.62 * ramp(t, -0.1, 1.5) + 0.3 * ramp(t, 3.2, T_BREAK) : t < T_GROW ? Math.max(0.1, 1.2 * Math.exp(-(t - T_BREAK) * 2.6)) : lerp(0.1, 1, ramp(t, T_GROW + 0.4, T_GROW + 2.6)) * (1 + 0.05 * Math.sin(t * 2.6)); }
function camera(t) {
  if (t >= T_CU && t < T_MED) { const k = (t - T_CU) / (T_MED - T_CU); return { x: 1386 - k * 5, y: 402, z: lerp(2.72, 2.9, k), cu: 1 }; }
  if (t >= T_END) { const k = ease((t - T_END) / (DUR - T_END)); return { x: 1380, y: 410, z: lerp(2.6, 2.86, k), cu: 1 }; }
  if (t >= T_PEN && t < T_CU) { const k = ease((t - T_PEN) / (T_CU - T_PEN)); return { x: lerp(1208, 1222, k), y: lerp(612, 606, k), z: lerp(1.46, 1.53, k) }; }
  let sx = 0, sy = 0; const b = t - T_BREAK; if (b > 0 && b < 0.6) { const a = 9 * (1 - b / 0.6) ** 2; sx = a * Math.sin(t * 90); sy = a * Math.cos(t * 77); }
  const k = t < T_PEN ? ease(t / T_PEN) : ease((t - T_MED) / (T_END - T_MED)), z = t < T_PEN ? lerp(1.02, 1.13, k) : lerp(1.2, 1.09, k);
  return { x: lerp(972, 1020, t < T_PEN ? k : 1 - k * 0.7) + sx, y: lerp(544, 552, k) + sy, z };
}
const Q = 1.5;
let S = {};
function init() {
  const hi = fn => { const c = canvas(W * Q, H * Q), g = c.getContext('2d'); g.scale(Q, Q); fn(g); return c; };
  S = { bg: hi(background), chair: hi(chair), table: hi(table), props: hi(props), stack: hi(stack), lampL: hi(lampLeft), lampR: hi(lampRight), pen: hi(g => { shadow(g, 1135, 836, 66, 8, 0.45); g.translate(1086, 822); g.rotate(0.14); pen(g); }), chr: canvas(), mask: canvas(), rim: canvas(), fx: canvas(), soft: canvas(960, 540), fin: canvas(480, 270), blm: canvas(480, 270) };
}
function toned(g, t, c, s) {
  const h = S.chr.getContext('2d'), b = s.blue; h.setTransform(1, 0, 0, 1, 0, 0); h.globalCompositeOperation = 'source-over'; h.globalAlpha = 1; h.clearRect(0, 0, W, H);
  const T = q => q.setTransform(c.z, 0, 0, c.z, W / 2 - c.x * c.z, H / 2 - c.y * c.z); T(h); figure(h, t, s, c.cu ? 'cu' : '');
  const m = S.mask.getContext('2d'); m.globalCompositeOperation = 'copy'; m.drawImage(S.chr, 0, 0);
  h.save(); h.setTransform(1, 0, 0, 1, 0, 0); h.globalCompositeOperation = 'destination-over'; h.fillStyle = TONE.ink; h.fillRect(0, 0, W, H); h.restore();
  const wash = (mode, style) => { h.globalCompositeOperation = mode; h.fillStyle = style; h.fillRect(-400, -400, W + 800, H + 800); }, mix = (a, d) => `rgb(${a.map((v, i) => Math.round(lerp(v, d[i], b))).join(',')})`;
  wash('multiply', lin(h, 1000, 0, 1620, 0, [0, mix([232, 230, 236], [222, 230, 246])], [0.5, mix([242, 236, 234], [224, 224, 240])], [1, mix([255, 241, 222], [240, 222, 214])]));
  wash('soft-light', rad(h, 1790, 640, 420, [0, 'rgba(255,205,120,.6)'], [1, 'rgba(255,205,120,0)']));
  if (b > 0.02) { wash('soft-light', rad(h, CX, CY, 620, [0, `rgba(90,200,255,${0.5 * b})`], [0.6, `rgba(80,185,255,${0.26 * b})`], [1, 'rgba(80,180,255,0)'])); wash('screen', rad(h, CX, CY, 480, [0, `rgba(70,170,235,${0.15 * b})`], [0.7, `rgba(50,130,215,${0.05 * b})`], [1, 'rgba(50,130,215,0)'])); }
  h.save(); h.setTransform(1, 0, 0, 1, 0, 0); h.globalCompositeOperation = 'source-over';
  const rim = (dx, dy, col, a, x0, x1) => { if (a < 0.02) return; const r = S.rim.getContext('2d'); r.globalCompositeOperation = 'copy'; r.drawImage(S.mask, 0, 0); r.globalCompositeOperation = 'destination-out'; r.drawImage(S.mask, dx, dy); r.globalCompositeOperation = 'source-in'; r.fillStyle = lin(r, x0, 0, x1, 0, [0, `rgba(${col},${a})`], [1, `rgba(${col},0)`]); r.fillRect(0, 0, W, H); h.globalCompositeOperation = 'screen'; h.filter = 'blur(1.2px)'; h.drawImage(S.rim, 0, 0); h.filter = 'none'; }, X = x => (x - c.x) * c.z + W / 2;
  rim(3.6 * c.z ** 0.8, 1.6 * c.z ** 0.8, '120,220,255', 0.8 * b, X(1180), X(1520)); rim(-2.6 * c.z ** 0.8, 1.4, '255,214,140', 0.42, X(1640), X(1420));
  h.globalCompositeOperation = 'destination-in'; h.drawImage(S.mask, 0, 0); h.restore(); h.globalCompositeOperation = 'source-over';
  g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.drawImage(S.chr, 0, 0); g.restore();
}
function draw(g, t) {
  const c = camera(t), cut = [0, T_PEN, T_CU, T_MED, T_END].filter(v => v <= t).pop(), step = t >= T_PEN && t < T_CU ? 24 : 12, tc = Math.max(cut, Math.floor(t * step + 1e-6) / step), s = state(tc), M = magicLevel(t), T = q => q.setTransform(c.z, 0, 0, c.z, W / 2 - c.x * c.z, H / 2 - c.y * c.z);
  const layer = (img, blur = 0) => { g.filter = blur ? `blur(${blur}px)` : 'none'; g.drawImage(img, 0, 0, W, H); g.filter = 'none'; }, add = (mode, fn) => { g.save(); g.globalCompositeOperation = mode; fn(); g.restore(); };
  const soft = (fn, blur, mode = 'screen', a = 1) => { const q = S.soft.getContext('2d'); q.setTransform(1, 0, 0, 1, 0, 0); q.clearRect(0, 0, 960, 540); q.setTransform(c.z / 2, 0, 0, c.z / 2, W / 4 - c.x * c.z / 2, H / 4 - c.y * c.z / 2); fn(q); g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.globalCompositeOperation = mode; g.globalAlpha = a; g.filter = `blur(${blur}px)`; g.drawImage(S.soft, 0, 0, W, H); g.restore(); };
  const bright = (fn, bloom) => { const q = S.fx.getContext('2d'); q.setTransform(1, 0, 0, 1, 0, 0); q.clearRect(0, 0, W, H); T(q); fn(q); const l = S.blm.getContext('2d'); l.clearRect(0, 0, 480, 270); l.filter = 'blur(6px)'; l.drawImage(S.fx, 0, 0, 480, 270); l.filter = 'none'; g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.imageSmoothingQuality = 'high'; g.globalCompositeOperation = 'screen'; g.globalAlpha = bloom; g.drawImage(S.blm, 0, 0, W, H); g.globalAlpha = 1; g.globalCompositeOperation = 'source-over'; g.drawImage(S.fx, 0, 0); g.globalCompositeOperation = 'screen'; g.globalAlpha = bloom * 0.14; g.drawImage(S.blm, 0, 0, W, H); g.restore(); };
  g.setTransform(1, 0, 0, 1, 0, 0); g.globalAlpha = 1; g.globalCompositeOperation = 'source-over'; g.fillStyle = '#120c10'; g.fillRect(0, 0, W, H); T(g);
  layer(S.bg, c.cu ? 9 : 1.3); layer(S.chair, c.cu ? 4 : 0);
  add('multiply', () => { g.fillStyle = `rgba(150,165,205,${0.42 * clamp(M)})`; g.fillRect(-400, -400, W + 800, H + 800); });
  add('screen', () => glow(g, CX, CY, c.cu ? 760 : 560, '60,150,230', 0.4 * M));
  if (c.cu) {
    toned(g, tc, c, s); soft(q => motes(q, t, 0.9 * clamp(M * 1.2 - 0.2)), 3);
  } else {
    const b = t - T_BREAK, m = t - T_GROW;
    if (b > -1.1 && b < 0) add('screen', () => { const k = ramp(b, -1.1, 0); streaks(g, CX, CY, t, Math.floor(t * 12), 60, 100 + 240 * k, 16, 0.45 * k); });
    if (b >= 0 && b < 0.42) add('lighter', () => { const e = 1 - Math.exp(-b * 6); streaks(g, CX, CY, t, 40 + Math.floor(b * 24), 120 + 260 * e, 360 + 620 * e, 46, 0.7 * (1 - b / 0.42)); });
    if (s.pose === 'OPEN') toned(g, tc, c, s); layer(S.table); layer(S.props); handwriting(g, tc); if (s.pose === 'OPEN') layer(S.pen);
    add('multiply', () => { g.fillStyle = `rgba(150,160,205,${0.26 * clamp(M)})`; trace(g, TABLE); g.closePath(); g.fill(); });
    add('screen', () => { g.translate(CX, 826); g.transform(1.7, 0.17, 0, 0.36, 0, 0); glow(g, 0, 0, 270, '90,195,250', 0.62 * M); glow(g, 0, 0, 110, '190,240,255', 0.4 * M); });
    if (b > 0) bright(q => { shards(q, t); if (b < 1.1) burst(q, b); }, b < 0.6 ? 0.9 : 0.5);
    if (s.pose === 'PEN') { const p = nibAt(tc), k = p[0] - 1130; shadow(g, 1100 + k, 905, 62, 15, 0.42); shadow(g, 1222 + k * 0.6, 893, 100, 17, 0.42); shadow(g, 1335, 915, 70, 13, 0.42); shadow(g, 1510, 912, 125, 17, 0.42); toned(g, tc, c, s); }
    if (b > 0) soft(q => mist(q, t), 2.4);
    if (b < 0) { gather(g, t, -0.6, 90, 1.5, 3, 330); bright(q => lattice(q, t), 0.95); if (t > 2.9) add('screen', () => { const k = ramp(t, 2.9, T_BREAK); glow(g, CX, CY, 60 + 170 * k, '215,246,255', 0.75 * k * (0.8 + 0.2 * Math.sin(t * 60))); }); }
    else if (b < 0.75) add('lighter', () => { const f = Math.exp(-b * 7), e = 1 - Math.exp(-b * 6); glow(g, CX, CY, 420, '190,238,255', 1.0 * f); });
    if (b > 0 && b < 0.6) soft(q => { const e = 1 - Math.exp(-b * 6), k = 1 - b / 0.6; for (const [w, a] of [[34, 0.16], [16, 0.22], [5, 0.34]]) { q.lineWidth = w * (0.4 + k); q.strokeStyle = `rgba(190,236,255,${a * k * k})`; q.beginPath(); q.ellipse(CX, CY, 80 + 360 * e, 76 + 330 * e, 0, 0, 7); q.stroke(); } }, 5);
    if (m > 0) {
      add('screen', () => { const r = rng(71); g.translate(CX, CY); for (let i = 0; i < 9; i++) { const a = r() * 6.283 + t * (i % 2 ? 0.05 : -0.04), w = 0.05 + r() * 0.09, l = 300 + r() * 230; g.beginPath(); g.moveTo(0, 0); g.lineTo(Math.cos(a - w) * l, Math.sin(a - w) * l); g.lineTo(Math.cos(a + w) * l, Math.sin(a + w) * l); g.closePath(); g.fillStyle = rad(g, 0, 0, l, [0, `rgba(130,215,255,${0.2 * clamp(M - 0.1)})`], [1, 'rgba(130,215,255,0)']); g.fill(); } });
      if (m < 4.4) gather(g, t, T_GROW + 0.5, 130, 2.3, 9, 300);
      soft(q => ring(q, t), 3); ringDust(g, t); soft(q => swirl(q, t, -1), 2); bright(q => flower(q, t), 0.8); soft(q => swirl(q, t, 1), 2);
      add('lighter', () => glow(g, CX, CY + Math.sin(t * 1.5) * 4, 40, '190,240,255', 0.4 * clamp(M)));
      const p = m - 2.55; if (p > 0 && p < 0.9) add('lighter', () => { const e = 1 - Math.exp(-p * 4.5); glow(g, CX, CY, 420, '150,225,255', 0.55 * Math.exp(-p * 5)); }); if (p > 0 && p < 0.9) soft(q => { const e = 1 - Math.exp(-p * 4.5), k = 1 - p / 0.9; for (const [w, a] of [[30, 0.16], [9, 0.3]]) { q.lineWidth = w; q.strokeStyle = `rgba(200,240,255,${a * k})`; q.beginPath(); q.arc(CX, CY, 150 + 230 * e, 0, 7); q.stroke(); } }, 4);
      motes(g, t, ramp(m, 1.8, 3.4));
    }
    layer(S.lampL); layer(S.stack); layer(S.lampR);
    add('screen', () => { g.save(); g.beginPath(); g.rect(590, 440, 220, 420); g.clip(); glow(g, 860, 580, 260, '70,170,235', 0.42 * M); g.restore(); glow(g, 120, 505, 300, '170,235,120', 0.13); glow(g, 1812, 600, 340, '185,240,120', 0.13); });
  }
  add('screen', () => { const r = rng(12); for (let i = 0; i < 40; i++) { const x = (r() * W + t * (4 + r() * 9)) % W, y = 120 + r() * 640 - ((t * (3 + r() * 6)) % 120); glow(g, x, y, 4 + r() * 4, x < 700 ? '190,215,255' : '255,225,170', 0.3 * (0.5 + 0.5 * Math.sin(t * 1.3 + i * 2))); } });
  g.setTransform(1, 0, 0, 1, 0, 0);
  if (c.cu && M > 0.2) add('screen', () => { const p = 0.94 + 0.06 * Math.sin(t * 3); glow(g, 120, 900, 1300, '70,170,245', 0.36 * M * p); for (let i = 0; i < 6; i++) puff(g, 100 + i * 330 + Math.sin(t * 0.7 + i) * 80, 1010 + Math.sin(t + i * 2) * 40, 460, 230, 0.32 * M); });
  const f = S.fin.getContext('2d'); f.filter = 'brightness(0.86) contrast(1.9) blur(5px)'; f.drawImage(g.canvas, 0, 0, 480, 270); f.filter = 'none';
  add('screen', () => { g.globalAlpha = 0.15; g.imageSmoothingQuality = 'high'; g.drawImage(S.fin, 0, 0, W, H); });
  add('multiply', () => { g.fillStyle = rad(g, W / 2, H * 0.52, 1180, [0, '#ffffff'], [0.62, '#fbf9fa'], [1, '#a39eaa']); g.fillRect(0, 0, W, H); });
  const fade = 1 - Math.min(ramp(t, -0.1, 0.4), 1 - ramp(t, DUR - 0.6, DUR - 0.05)); if (fade > 0) { g.fillStyle = `rgba(0,0,0,${fade})`; g.fillRect(0, 0, W, H); }
}
