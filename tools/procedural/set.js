const BINK = '#1a1210';
const PY = (y0, x) => 350 + (y0 - 350) * (1 + (x - 345) * 0.00026);
const quad = (g, p, c, w = 0) => { poly(g, p, c); if (w) ink(g, p.map(q => [...q, true]), w, { closed: true, color: BINK }); };
const shade = (hex, k) => { const n = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)), f = v => Math.round(k < 0 ? v * (1 + k) : v + (255 - v) * k); return `rgb(${n.map(f).join(',')})`; };
function grain(g, x, y, w, h, seed, a, slope = 0, dens = 1) {
  const r = rng(seed), n = Math.ceil(h / 5 * dens);
  for (let i = 0; i < n * 2.4; i++) {
    const yy = y + r() * h, xx = x + r() * w * 0.85, l = w * (0.08 + r() * 0.42), dark = r() < 0.62, am = r() * 1.8; g.strokeStyle = dark ? `rgba(30,14,8,${a * r()})` : `rgba(255,214,165,${a * 0.55 * r()})`; g.lineWidth = 0.5 + r() * 1.7;
    g.beginPath(); for (let k = 0; k <= 10; k++) { const px = xx + l * k / 10, py = yy + Math.sin(k * 0.55 + i) * am + slope * (px - x); k ? g.lineTo(px, py) : g.moveTo(px, py); } g.stroke();
  }
}
function wood(g, pts, c, seed, vertical, a = 0.3, w = 2.2) {
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  g.save(); trace(g, pts); g.closePath(); g.fillStyle = c; g.fill(); g.clip();
  if (vertical) { g.save(); g.translate(x0, y1); g.rotate(-Math.PI / 2); grain(g, 0, 0, y1 - y0, x1 - x0, seed, a); g.restore(); } else grain(g, x0, y0 - 4, x1 - x0, y1 - y0 + 8, seed, a, (pts[1][1] - pts[0][1]) / (pts[1][0] - pts[0][0] || 1) * 0.5);
  g.restore(); if (w) ink(g, pts.map(p => [...p, true]), w, { closed: true, color: BINK });
}
const BC = { mar: '#5b3a3b', dred: '#543535', pur: '#403a45', nav: '#37414f', tea: '#354449', gre: '#434d42', bro: '#574539', oli: '#514c3b', gry: '#4f4b47', red: '#603c34', tan: '#665141' };
function spine(g, x, w, yt, yb, c, r, lit) {
  const cv = 2.5, body = [[x, yt, true], [x + w * 0.5, yt - 1.2, false], [x + w, yt, true], [x + w, yb, true], [x + w * 0.5, yb + cv, false], [x, yb, true]], pts = sample(body, true, 5);
  g.save(); trace(g, pts); g.closePath(); g.fillStyle = shade(c, lit); g.fill(); g.clip();
  g.fillStyle = lin(g, x, 0, x + w, 0, [0, 'rgba(0,0,0,.3)'], [0.22, 'rgba(255,235,210,.16)'], [0.45, 'rgba(255,235,210,.03)'], [0.8, 'rgba(0,0,0,.12)'], [1, 'rgba(0,0,0,.42)']); g.fillRect(x, yt - 4, w, yb - yt + 10);
  for (let i = 0; i < 6; i++) { g.fillStyle = `rgba(${r() < 0.5 ? '0,0,0' : '255,230,200'},${0.05 + r() * 0.07})`; g.fillRect(x + r() * w, yt, 0.8 + r() * 1.6, yb - yt); }
  const h = yb - yt, k = r(), band = (q, t, a) => { g.strokeStyle = `rgba(196,164,104,${a})`; g.lineWidth = t; g.beginPath(); g.moveTo(x, yt + h * q); g.quadraticCurveTo(x + w / 2, yt + h * q + 3, x + w, yt + h * q); g.stroke(); };
  if (k < 0.45) { band(0.11, 2.4, 0.55); band(0.16, 1.4, 0.45); band(0.82, 1.6, 0.5); band(0.88, 3, 0.55); } else if (k < 0.8) { band(0.14, 3.4, 0.5); band(0.76, 1.6, 0.45); band(0.81, 1.6, 0.45); band(0.9, 2.4, 0.5); } else { band(0.2, 2, 0.5); band(0.86, 5, 0.42); }
  const dab = (y, hh, n) => { for (let i = 0; i < n; i++) { g.fillStyle = `rgba(196,165,105,${0.22 + r() * 0.4})`; g.fillRect(x + w * (0.24 + r() * 0.2), y + hh * i / n + r() * 1.5, w * (0.2 + r() * 0.26), Math.max(1.2, hh / n * (0.35 + r() * 0.35))); } };
  if (k > 0.35 && k < 0.92) dab(yt + h * (0.2 + r() * 0.08), h * (0.2 + r() * 0.24), 6 + Math.floor(r() * 4)); if (r() < 0.3) dab(yt + h * 0.7, h * 0.07, 3);
  g.restore(); ink(g, body, 1.9, { closed: true, color: BINK });
}
function row(g, x0, x1, a, b, seq, seed, lit, o = {}) {
  const r = rng(seed); let x = x0;
  const yT = q => PY(a, q), yB = q => PY(b, q);
  for (const [c, n, hh = 0.74] of seq) {
    if (c === 'gap') { x += n; continue; }
    if (c === 'leanL' || c === 'leanR') { const base = yB(x + 20), h = (base - yT(x)) * 0.78; g.save(); g.translate(x + (c === 'leanL' ? 34 : 8), base); g.rotate(c === 'leanL' ? -0.3 : 0.3); spine(g, -12, 25, -h, -3, BC[n], r, lit); g.restore(); x += c === 'leanL' ? 60 : 56; continue; }
    for (let i = 0; i < n; i++) {
      const w = 20.5 + r() * 6, yb = yB(x), h = (yb - yT(x)) * (hh + (r() - 0.5) * 0.035); if (x + w > x1) return;
      if (b > 380) quad(g, [[x, yb - h], [x + 15, yb - h - 10], [x + w + 15, yb - h - 10], [x + w, yb - h]], '#6f675d', 1.2); else if (i === n - 1 && r() < 0.5) quad(g, [[x + w, yb - h], [x + w + 26, yb - h + 6], [x + w + 26, yb - 4], [x + w, yb]], shade(BC[c], -0.45), 1.3);
      spine(g, x, w, yb - h, yb, BC[c], r, lit + (r() - 0.5) * 0.06); x += w;
    }
  }
}
function background(g) {
  g.fillStyle = '#231815'; g.fillRect(0, 0, W, H);
  g.fillStyle = lin(g, 135, 0, 330, 60, [0, '#a3b3c1'], [0.45, '#87919a'], [1, '#66666a']); g.fillRect(0, 0, 330, 720);
  g.fillStyle = lin(g, 0, 0, 0, 700, [0, 'rgba(58,56,62,.38)'], [0.3, 'rgba(70,72,78,.05)'], [0.62, 'rgba(120,130,135,.0)'], [0.85, 'rgba(196,172,122,.34)'], [1, 'rgba(196,172,122,.4)']); g.fillRect(100, 0, 230, 720);
  g.filter = 'blur(5px)'; poly(g, [[190, -10], [330, -10], [330, 250]], 'rgba(52,46,48,.42)'); g.filter = 'blur(2px)'; poly(g, [[108, 95], [140, 135], [140, 262], [108, 232]], 'rgba(214,230,242,.5)'); poly(g, [[108, 300], [140, 330], [140, 430], [108, 412]], 'rgba(214,230,242,.45)'); g.filter = 'none';
  g.fillStyle = lin(g, 0, 0, 0, 470, [0, '#86abd2'], [0.35, '#a4c3e1'], [0.68, '#cad5e4'], [0.8, '#bac7da'], [1, '#8ea5c2']); g.fillRect(0, 0, 84, 470);
  const r = rng(4); g.save(); g.beginPath(); g.rect(0, 0, 80, 462); g.clip(); g.filter = 'blur(6px)'; for (let i = 0; i < 26; i++) { g.fillStyle = `rgba(${r() < 0.5 ? '140,162,194' : '220,225,236'},.42)`; g.beginPath(); g.ellipse(r() * 90, 345 + r() * 110, 14 + r() * 20, 8 + r() * 11, 0, 0, 7); g.fill(); } g.restore();
  poly(g, [[98, 0], [131, 0], [143, 462], [106, 440]], '#a9bdcc'); poly(g, [[98, 0], [112, 0], [118, 448], [106, 440]], '#8ba2b5'); ink(g, '131,0! 143,462!', 2, { a: 0, b: 0, color: '#3a3a40' });
  wood(g, [[0, 66], [78, 69], [78, 89], [0, 87]], '#67656f', 3, false, 0.2, 2); wood(g, [[0, 262], [80, 266], [80, 285], [0, 282]], '#6b6972', 4, false, 0.2, 2); wood(g, [[70, 0], [99, 0], [107, 470], [84, 470]], '#5e5a63', 5, true, 0.2, 2.2);
  wood(g, [[0, 463], [108, 440], [112, 462], [0, 492]], '#8a8489', 6, false, 0.2, 2);
  wood(g, [[60, 690], [330, 640], [330, 700], [60, 700]], '#59443a', 7, false, 0.25, 2);
  // Shelf interiors
  const bays = [[345, 868, -0.05], [905, 1583, 0.02], [1622, 1930, 0.06]], levels = [-125, 68, 256, 441, 640];
  for (const [a, b] of bays) for (let i = 0; i < 4; i++) {
    const t0 = q => PY(levels[i], q) + 24, t1 = q => PY(levels[i + 1], q);
    g.fillStyle = lin(g, 0, t0(a), 0, t1(a), [0, '#1f1614'], [0.45, '#2f211c'], [1, '#3a2822']); poly(g, [[a, t0(a)], [b, t0(b)], [b, t1(b)], [a, t1(a)]], g.fillStyle);
    const d = 78, up = levels[i] < 350 ? 26 : 8; quad(g, [[a, t0(a)], [a + d, t0(a) + up], [a + d, t1(a)], [a, t1(a)]], '#46332b', 1.6); quad(g, [[a, t0(a)], [b, t0(b)], [b, t0(b) + up], [a + d, t0(a) + up]], '#33241f', 1.6);
  }
  row(g, 356, 866, -105, 68, [['pur', 5, 0.86], ['leanL', 'bro'], ['tea', 2, 0.86], ['leanR', 'dred'], ['nav', 3, 0.86], ['gre', 1], ['pur', 7, 0.85]], 11, -0.22);
  row(g, 915, 1580, -105, 68, [['mar', 3, 0.86], ['bro', 5, 0.86], ['gry', 3, 0.86], ['dred', 6, 0.86], ['oli', 4, 0.86], ['bro', 6, 0.86]], 12, -0.2);
  row(g, 360, 866, 92, 256, [['tea', 2, 0.68], ['pur', 5, 0.72], ['gap', 26], ['bro', 4, 0.64], ['mar', 4, 0.77], ['gre', 1, 0.8], ['mar', 1, 0.74], ['dred', 7, 0.83]], 13, -0.04);
  row(g, 916, 1322, 92, 256, [['gre', 3, 0.78], ['oli', 2, 0.74], ['leanL', 'bro'], ['red', 3, 0.76], ['gre', 1, 0.8], ['bro', 7, 0.9]], 14, 0.02);
  row(g, 1326, 1582, 92, 256, [['leanL', 'red'], ['gap', 8], ['leanR', 'red'], ['gap', 6], ['mar', 1, 0.9], ['gry', 1, 0.92], ['oli', 2, 0.9], ['bro', 3, 0.9]], 15, 0.04);
  row(g, 1630, 1930, 92, 256, [['mar', 4, 0.86], ['nav', 1, 0.8], ['nav', 1, 0.9], ['tea', 1, 0.86], ['gre', 7, 0.84]], 16, 0.05);
  row(g, 366, 866, 275, 441, [['pur', 4, 0.72], ['mar', 4, 0.72], ['tea', 2, 0.76], ['bro', 1, 0.75], ['tea', 2, 0.76], ['gap', 6], ['leanR', 'tea'], ['bro', 2, 0.74], ['gre', 2, 0.77], ['mar', 5, 0.72]], 17, -0.04);
  row(g, 912, 1582, 275, 441, [['bro', 3, 0.74], ['oli', 1, 0.64], ['gry', 3, 0.72], ['bro', 1, 0.78], ['tea', 1, 0.66], ['oli', 1, 0.66], ['gry', 2, 0.68], ['bro', 5, 0.74], ['mar', 4, 0.74], ['gry', 4, 0.74], ['bro', 5, 0.72]], 18, 0.02);
  row(g, 1696, 1930, 275, 441, [['bro', 1, 0.8], ['gry', 1, 0.78], ['tea', 1, 0.74], ['bro', 1, 0.78], ['dred', 9, 0.78]], 19, 0.05);
  row(g, 352, 866, 466, 640, [['mar', 10, 0.7], ['gry', 3, 0.7], ['dred', 9, 0.68]], 20, -0.02);
  row(g, 912, 1582, 466, 640, [['dred', 2, 0.72], ['bro', 3, 0.72], ['gry', 2, 0.7], ['gre', 3, 0.7], ['bro', 2, 0.74], ['mar', 2, 0.74], ['bro', 3, 0.7], ['oli', 9, 0.72]], 21, 0.05);
  row(g, 1650, 1930, 466, 640, [['bro', 3, 0.7], ['tan', 3, 0.7], ['oli', 2, 0.68], ['bro', 5, 0.7]], 22, 0.08);
  for (const [a, b, k] of bays) levels.slice(1).forEach((y, i) => { const h = i === 3 ? 48 : 23; wood(g, [[a - 3, PY(y, a)], [b + 3, PY(y, b)], [b + 3, PY(y + h, b)], [a - 3, PY(y + h, a)]], shade('#6a4a39', k + (i > 1 ? 0.05 : 0)), 30 + i + a, false, 0.34, 2.4); g.globalAlpha = 0.35; ink(g, [[a, PY(y, a) + 3, true], [b, PY(y, b) + 3, true]], 1.8, { color: '#a87f61', a: 0, b: 0 }); g.globalAlpha = 1; });
  for (const [x, w, k] of [[318, 28, -0.22], [868, 37, -0.03], [1583, 38, 0.04]]) { wood(g, [[x, -10], [x + w, -10], [x + w, 760], [x, 760]], shade('#6a4c3b', k), 60 + x, true, 0.34, 2.6); g.fillStyle = 'rgba(20,10,8,.35)'; g.fillRect(x + w - 8, -10, 8, 770); }
  wood(g, [[318, 708], [1930, 800], [1930, 880], [318, 800]], '#463229', 81, false, 0.3, 2.2);
  poly(g, [[318, 752], [1930, 862], [1930, 1000], [318, 1000]], '#3c2c26'); for (let i = 0; i < 22; i++) ink(g, [[330 + i * 74, 754 + i * 5, true], [230 + i * 74, 830 + i * 5, true]], 1.5, { color: BINK, a: 0, b: 0 }); ink(g, '318,752! 1930,862!', 2.2, { color: BINK, a: 0, b: 0 });
  // Room light: cool dawn from the window, warm lamps
  const mul = (s) => { g.globalCompositeOperation = 'multiply'; g.fillStyle = s; g.fillRect(318, 0, W, H); };
  mul(lin(g, 300, 0, W, 0, [0, '#c9cede'], [0.35, '#d8d2d8'], [0.7, '#f2e6da'], [1, '#ffeeda'])); mul(lin(g, 0, 0, 0, 720, [0, '#b9b2b6'], [0.32, '#e6e0e0'], [0.7, '#ffffff'], [1, '#e9e0da']));
  g.globalCompositeOperation = 'soft-light'; glow(g, 1780, 640, 520, '255,205,130', 0.42); glow(g, 130, 620, 340, '255,220,140', 0.5); g.globalCompositeOperation = 'screen'; glow(g, 1790, 610, 330, '200,185,110', 0.14);
  g.filter = 'blur(26px)'; poly(g, [[60, 60], [330, -40], [900, 640], [520, 700]], lin(g, 80, 0, 760, 640, [0, 'rgba(165,195,235,.30)'], [1, 'rgba(140,170,220,0)'])); g.filter = 'none'; g.globalCompositeOperation = 'source-over';
}
function chair(g) {
  wood(g, [[1338, 262], [1650, 264], [1650, 336], [1338, 336]], '#5f4333', 31, false, 0.34, 2.6); g.save(); g.globalAlpha = 0.45; g.filter = 'blur(3px)'; fill(g, '1520,262! 1560,280 1575,336! 1500,336!', '#2a1b17'); g.restore();
  for (const x of [1345, 1398, 1452, 1500, 1540, 1578, 1614]) wood(g, [[x, 336], [x + 27, 336], [x + 27, 860], [x, 860]], '#553b2d', x, true, 0.32, 2.2);
  wood(g, [[1290, 252], [1330, 250], [1330, 860], [1290, 860]], '#6f4f3c', 32, true, 0.34, 2.6); quad(g, [[1330, 250], [1340, 262], [1340, 860], [1330, 860]], '#432e25', 2); quad(g, [[1290, 252], [1300, 246], [1338, 250], [1340, 262], [1330, 250]], '#836049', 2);
  wood(g, [[1648, 250], [1686, 246], [1682, 860], [1644, 860]], '#725140', 33, true, 0.34, 2.6); quad(g, [[1686, 246], [1702, 243], [1698, 860], [1682, 860]], '#4a332a', 2); quad(g, [[1648, 250], [1664, 242], [1702, 243], [1686, 246]], '#836049', 2);
}
const TABLE = [[0, 684], [62, 675], [1925, 870], [1925, 1100], [1320, 1100], [0, 912]];
function table(g) {
  poly(g, [[0, 960], [900, 1090], [0, 1090]], '#5d5550'); for (let i = 0; i < 9; i++) ink(g, [[0, 1000 + i * 22, true], [500, 985 + i * 34, true]], 1.6, { color: '#38302d', a: 0, b: 0 }); g.fillStyle = 'rgba(25,16,16,.4)'; g.fillRect(150, 960, 700, 130);
  wood(g, [[194, 1010], [274, 1010], [274, 1090], [194, 1090]], '#4b3429', 90, true, 0.3, 2.6);
  wood(g, [[0, 938], [1240, 1113], [1240, 1180], [0, 990]], '#47322a', 91, false, 0.3, 2.4); wood(g, [[0, 912], [1320, 1098], [1320, 1126], [0, 940]], '#6f4a35', 92, false, 0.35, 2.6);
  g.save(); trace(g, TABLE); g.closePath(); g.clip(); g.fillStyle = lin(g, 0, 690, 260, 1090, [0, '#9c7050'], [0.35, '#a17653'], [0.7, '#8f6345'], [1, '#865c42']); g.fillRect(0, 660, W + 10, 460);
  g.save(); g.transform(1, 0.122, 0, 1, 0, 0); grain(g, -40, 560, W * 1.2, 560, 52, 0.3, 0, 1.2); g.restore();
  const mul = (x, y, rx, ry, col) => { g.save(); g.globalCompositeOperation = 'multiply'; g.translate(x, y); g.scale(rx, ry); g.fillStyle = rad(g, 0, 0, 1, [0, col], [1, 'rgba(255,255,255,0)']); g.fillRect(-1, -1, 2, 2); g.restore(); };
  mul(1000, 800, 720, 120, 'rgba(150,120,120,.75)'); mul(560, 1010, 640, 130, 'rgba(180,140,130,.45)');
  const lit = (x, y, rx, ry, a, col = '255,205,125') => { g.save(); g.globalCompositeOperation = 'soft-light'; g.translate(x, y); g.scale(rx, ry); g.fillStyle = rad(g, 0, 0, 1, [0, `rgba(${col},${a})`], [0.5, `rgba(${col},${a * 0.5})`], [1, `rgba(${col},0)`]); g.fillRect(-1, -1, 2, 2); g.restore(); };
  lit(170, 850, 460, 150, 0.62, '255,214,150'); lit(170, 830, 260, 70, 0.6, '255,222,165'); lit(1760, 1000, 560, 170, 0.6, '255,214,150'); lit(1740, 960, 300, 80, 0.55, '255,222,165'); lit(900, 760, 500, 60, 0.25, '150,180,230');
  g.save(); g.globalCompositeOperation = 'screen'; g.filter = 'blur(9px)'; for (const [x, y, w, h] of [[118, 890, 40, 120], [1700, 1010, 60, 110]]) { g.fillStyle = 'rgba(255,214,150,.20)'; g.beginPath(); g.ellipse(x, y, w, h, 0, 0, 7); g.fill(); } g.restore(); g.restore();
  ink(g, '0,684! 62,675! 1925,870!', 3, { a: 0.01, b: 0.01, color: BINK }); ink(g, '0,912! 1320,1098!', 2.6, { a: 0.01, b: 0.01, color: BINK }); g.globalAlpha = 0.5; ink(g, '0,908! 1320,1094!', 2, { a: 0, b: 0, color: '#d29a68' }); g.globalAlpha = 1;
}
function shadow(g, x, y, rx, ry, a = 0.42) { g.save(); g.translate(x, y); g.scale(rx, ry); g.fillStyle = rad(g, 0, 0, 1, [0, `rgba(30,12,10,${a})`], [0.6, `rgba(30,12,10,${a * 0.72})`], [1, 'rgba(30,12,10,0)']); g.fillRect(-1, -1, 2, 2); g.restore(); }
const BRASS = (g, x0, x1) => lin(g, x0, 0, x1, 0, [0, '#6b4a1d'], [0.14, '#a97c34'], [0.3, '#f6dc92'], [0.45, '#d3a64e'], [0.7, '#a87a33'], [0.88, '#dcb465'], [1, '#5f411a']);
function glass(g, d, cx, cy, x0, x1, y0, y1) {
  g.fillStyle = lin(g, 0, y0, 0, y1, [0, '#2f7d3f'], [0.3, '#4fa14c'], [0.62, '#79bd57'], [0.86, '#5da24a'], [1, '#3c7d3c']); trace(g, sample(d, true)); g.closePath(); g.fill();
  clipTo(g, d, () => {
    g.save(); g.translate(cx, cy); g.scale(1.5, 0.6); glow(g, 0, 0, 120, '236,250,160', 0.95); g.restore(); g.fillStyle = lin(g, x0, 0, x1, 0, [0, 'rgba(20,70,40,.55)'], [0.16, 'rgba(20,70,40,0)'], [0.8, 'rgba(20,70,40,0)'], [1, 'rgba(18,60,36,.6)']); g.fillRect(x0, y0, x1 - x0, y1 - y0);
    g.filter = 'blur(2.5px)'; g.fillStyle = 'rgba(225,250,215,.5)'; g.beginPath(); g.ellipse(lerp(x0, x1, 0.42), y0 + 15, (x1 - x0) * 0.3, 5, 0.01, 0, 7); g.fill(); g.filter = 'none';
    const r = rng(9); for (let i = 0; i < 60; i++) { g.fillStyle = `rgba(${r() < 0.5 ? '20,70,30' : '230,255,200'},.05)`; g.beginPath(); g.ellipse(x0 + r() * (x1 - x0), y0 + r() * (y1 - y0), 12 + r() * 30, 2 + r() * 3, 0, 0, 7); g.fill(); }
  });
}
function stem(g, x, y0, y1, k = 1) {
  const q = 12.5 * k; g.fillStyle = BRASS(g, x - q, x + q); g.fillRect(x - q, y0, 2 * q, y1 - y0); ink(g, [[x - q, y0, true], [x - q, y1, true]], 2.4, { a: 0, b: 0, color: BINK }); ink(g, [[x + q, y0, true], [x + q, y1, true]], 2.4, { a: 0, b: 0, color: BINK });
  const B = (w0, w1, a, b) => { const p = [[x - w0 * k, y1 + a * k, true], [x + w0 * k, y1 + a * k, true], [x + w1 * k, y1 + b * k, true], [x - w1 * k, y1 + b * k, true]]; shape(g, p, BRASS(g, x - w1 * k, x + w1 * k), 2.2); };
  B(15, 15, 0, 8); B(14, 20, 8, 44); B(22, 22, 44, 52);
  const d = [[x - 95 * k, y1 + 96 * k, false], [x - 78 * k, y1 + 76 * k, false], [x - 40 * k, y1 + 62 * k, false], [x - 22 * k, y1 + 51 * k, true], [x + 22 * k, y1 + 51 * k, true], [x + 40 * k, y1 + 62 * k, false], [x + 78 * k, y1 + 76 * k, false], [x + 95 * k, y1 + 96 * k, false], [x + 92 * k, y1 + 108 * k, false], [x + 50 * k, y1 + 119 * k, false], [x, y1 + 122 * k, false], [x - 50 * k, y1 + 119 * k, false], [x - 92 * k, y1 + 108 * k, false]];
  shape(g, d, BRASS(g, x - 95 * k, x + 95 * k), 2.6); clipTo(g, d, () => { g.fillStyle = lin(g, 0, y1 + 55 * k, 0, y1 + 122 * k, [0, 'rgba(255,240,180,.25)'], [0.55, 'rgba(90,55,15,0)'], [1, 'rgba(70,40,12,.55)']); g.fillRect(x - 100 * k, y1 + 50 * k, 200 * k, 80 * k); });
  ink(g, [[x - 93 * k, y1 + 98 * k, false], [x - 50 * k, y1 + 109 * k, false], [x, y1 + 112 * k, false], [x + 50 * k, y1 + 109 * k, false], [x + 93 * k, y1 + 98 * k, false]], 1.6, { color: '#6b4619' });
}
function lampLeft(g) {
  shadow(g, 170, 852, 150, 30, 0.4); stem(g, 143, 556, 738);
  for (let i = 0; i < 11; i++) { g.beginPath(); g.arc(209, 566 + i * 6.4, 2.6, 0, 7); g.fillStyle = '#d9ad58'; g.fill(); g.lineWidth = 1.1; g.strokeStyle = BINK; g.stroke(); } g.beginPath(); g.ellipse(209, 639, 5.5, 7.5, 0, 0, 7); g.fillStyle = '#d9ad58'; g.fill(); g.lineWidth = 1.7; g.stroke();
  const d = '-12,500! -6,476 14,454 40,446 95,444 190,447 240,452 268,466 290,494 304,524 308,546! 280,553 246,558 190,562 100,560 40,555 -12,549!'; shape(g, d, '#3c8f45', 0); glass(g, d, 120, 503, -12, 308, 444, 562); ink(g, d, 3, { closed: true, color: BINK });
  clipTo(g, d, () => fill(g, '238,448! 262,466 270,500 262,560! 312,560! 312,520 290,480 266,460', 'rgba(20,72,40,.38)')); ink(g, '-10,541 60,547 190,553 246,550 304,539', 1.6, { color: '#235c30' });
  shape(g, '262,508! 300,502 322,502 326,512 318,518 298,516 272,524!', BRASS(g, 255, 330), 2.2); shape(g, '252,506 262,503 270,512 268,525 258,528 251,520', '#d9ad58', 2.2);
}
function lampRight(g) {
  shadow(g, 1868, 1062, 200, 34, 0.42); stem(g, 1868, 684, 950, 1.36);
  shape(g, '1640,578! 1612,576 1600,584 1599,598 1608,606 1640,603!', BRASS(g, 1595, 1640), 2.4);
  const d = '1611,652! 1614,628 1628,592 1642,556 1660,526 1684,509 1716,504 1800,503 1960,506! 1960,692! 1840,688 1740,680 1660,670 1612,660!'; shape(g, d, '#3c8f45', 0); glass(g, d, 1812, 600, 1611, 2010, 503, 690); ink(g, d, 3, { closed: true, color: BINK });
  clipTo(g, d, () => fill(g, '1608,665! 1616,625 1645,556 1664,524 1684,512! 1664,545 1646,600 1638,668!', 'rgba(20,72,40,.4)')); ink(g, '1613,650 1660,660 1740,670 1840,678 1960,682', 1.7, { color: '#235c30' });
}
function stack(g) {
  shadow(g, 600, 822, 300, 52, 0.5);
  const B = [
    { c: '#6a3a3a', p: [[352, 752], [592, 788], [592, 842], [354, 806]], s: '592,780! 690,748 785,714 798,712 805,724 806,765 798,782 690,822 602,850! 592,846 588,815', u: [[340, 738], [596, 778]], l: [[340, 812], [600, 851]], th: 9 },
    { c: '#5a4c38', p: [[356, 672], [580, 700], [582, 757], [357, 728]], s: '580,692! 690,668 780,646 792,649 796,664 793,698 782,708 690,738 588,767! 580,764 576,730', u: [[345, 660], [584, 692]], l: [[345, 735], [588, 768]], th: 9 },
    { flip: 1 },
    { c: '#44525a', p: [[359, 543], [570, 557], [573, 612], [360, 598]], s: '572,549! 690,534 778,521 788,528 791,545 789,574 780,588 690,606 582,622! 573,619 568,585', u: [[347, 531], [578, 549]], l: [[348, 601], [582, 622]], th: 8 },
    { c: '#6f4a38', p: [[369, 479], [590, 489], [593, 541], [370, 528]], s: '590,487! 690,472 776,460 787,464 791,478 789,504 780,514 690,530 600,545! 592,541 587,515', u: [[357, 467], [594, 487]], l: [[357, 525], [600, 545]], th: 8, top: [[357, 467], [560, 453], [780, 460], [594, 487]] }
  ];
  B.forEach((b, i) => {
    const r = rng(i + 5);
    if (b.flip) {
      quad(g, [[363, 608], [625, 624], [775, 590], [560, 588]], '#7a5540', 2.4); quad(g, [[374, 612], [622, 632], [624, 684], [376, 662]], '#d9ccb0', 2); quad(g, [[640, 628], [770, 594], [779, 640], [642, 684]], '#e3d8be', 2);
      for (let k = 0; k < 26; k++) { const q = r(), a = r(); ink(g, [[380 + a * 60, 616 + q * 42 + a * 4, true], [560 + r() * 55, 628 + q * 44, true]], 0.9, { color: `rgba(95,72,52,${0.25 + r() * 0.45})`, a: 0.4, b: 0.4 }); ink(g, [[650, 630 + q * 48, true], [720 + r() * 45, 612 + q * 40, true]], 0.9, { color: `rgba(95,72,52,${0.25 + r() * 0.4})`, a: 0.4, b: 0.4 }); }
      shape(g, '362,608! 372,606 380,612 377,640 379,664 368,662 362,650 366,630', '#6b4634', 2.2); shape(g, '622,622! 645,618! 643,655 646,682! 626,690! 622,655', '#7d5842', 2.4); quad(g, [[362, 660], [626, 688], [780, 642], [782, 650], [628, 698], [362, 668]], '#6b4634', 2.2); quad(g, [[363, 605], [625, 622], [777, 588], [777, 595], [625, 631], [363, 613]], '#805a44', 2); return;
    }
    if (b.top) { quad(g, b.top, shade(b.c, 0.04), 2.4); g.save(); trace(g, b.top); g.clip(); g.fillStyle = lin(g, 360, 0, 780, 0, [0, 'rgba(255,225,180,.16)'], [1, 'rgba(0,0,0,.12)']); g.fillRect(340, 440, 460, 60); grain(g, 350, 450, 440, 40, 3, 0.18); g.restore(); }
    quad(g, b.p, '#ded2b6', 2); const [A, Bq, Cq, D] = b.p;
    g.save(); trace(g, b.p); g.clip(); for (let k = 0; k < 54; k++) { const q = r(), u0 = r() * 0.4, u1 = 0.55 + r() * 0.45; ink(g, [[lerp(A[0], Bq[0], u0), lerp(lerp(A[1], Bq[1], u0), lerp(D[1], Cq[1], u0), q), true], [lerp(A[0], Bq[0], u1), lerp(lerp(A[1], Bq[1], u1), lerp(D[1], Cq[1], u1), q), true]], 0.7 + r() * 0.8, { color: `rgba(98,74,54,${0.18 + r() * 0.42})`, a: 0.4, b: 0.4 }); }
    g.fillStyle = lin(g, 0, A[1], 0, Cq[1], [0, 'rgba(70,45,35,.42)'], [0.22, 'rgba(70,45,35,0)']); g.fillRect(330, A[1] - 6, 280, 100); g.fillStyle = lin(g, 480, 0, 595, 0, [0, 'rgba(70,45,35,0)'], [1, 'rgba(70,45,35,.3)']); g.fillRect(330, A[1] - 6, 280, 100); g.restore();
    for (const [q, d] of [[b.u, 1], [b.l, -1]]) quad(g, [q[0], q[1], [q[1][0], q[1][1] + b.th * d], [q[0][0], q[0][1] + b.th * d]], shade(b.c, d > 0 ? 0.1 : -0.12), 2);
    fill(g, b.s, b.c); clipTo(g, b.s, () => {
      const y0 = b.u[1][1] - 40, y1 = b.l[1][1]; g.save(); g.transform(1, -0.25, 0, 1, 0, 148); g.fillStyle = lin(g, 0, y0 + 40, 0, y1 + 4, [0, 'rgba(255,225,190,.28)'], [0.2, 'rgba(255,225,190,.10)'], [0.55, 'rgba(0,0,0,.02)'], [0.78, 'rgba(0,0,0,.26)'], [1, 'rgba(0,0,0,.5)']); g.fillRect(560, y0 - 40, 270, 200); grain(g, 560, y0, 270, 130, i + 60, 0.2); g.restore();
      for (const f of [0.17, 0.235, 0.86]) { const x = 590 + 205 * f, y = b.u[1][1] - (x - 590) * 0.3; ink(g, [[x - 3, y - 14, false], [x + 5, y + 24, false], [x + 2, y + 86, false]], 4.6, { color: '#a5854d', a: 0, b: 0 }); }
      if (i === 0) { g.strokeStyle = 'rgba(190,155,95,.6)'; g.lineWidth = 1.6; g.beginPath(); for (let k = 0; k < 12; k++) g.lineTo(616 + (r() - 0.5) * 8, 786 + k * 4); g.stroke(); }
    }); ink(g, b.s, 2.6, { closed: true, color: BINK });
  });
}
function paper(g, pts, seed, lines, written = lines) {
  quad(g, pts, '#ece3cd', 0); const [a, b, c, d] = pts; g.save(); trace(g, pts); g.clip(); g.fillStyle = lin(g, a[0], a[1], c[0], c[1], [0, 'rgba(255,250,235,.35)'], [1, 'rgba(210,175,130,.3)']); g.fillRect(1000, 820, 640, 230); g.restore();
  ink(g, pts.map(p => [...p, true]), 2.2, { closed: true, color: BINK }); const r = rng(seed);
  for (let i = 1; i <= written; i++) { const v = i / (lines + 1.2), L = [lerp(a[0], d[0], v), lerp(a[1], d[1], v)], R = [lerp(b[0], c[0], v), lerp(b[1], c[1], v)]; let u = 0.1; const e = 0.66 + r() * 0.24; while (u < e) { const l = 0.05 + r() * 0.13, q = []; for (let k = 0; k <= 9; k++) { const uu = u + l * k / 9; q.push([lerp(L[0], R[0], uu), lerp(L[1], R[1], uu) + Math.sin(k * 1.9 + r() * 2) * 1.7, false]); } ink(g, q, 1.7, { color: 'rgba(66,56,62,.8)' }); u += l + 0.025; } }
}
function props(g) {
  shadow(g, 1190, 975, 340, 62, 0.34);
  paper(g, [[1430, 902], [1545, 901], [1607, 1024], [1366, 1032]], 1, 6); paper(g, [[1290, 872], [1466, 880], [1427, 1006], [1236, 990]], 2, 7); paper(g, [[1276, 838], [1462, 862], [1370, 976], [1192, 902]], 3, 7);
  const fc = '820,932! 962,859! 970,858! 1143,884! 1328,909! 1226,1000! 1012,970!'; shape(g, fc, '#363e50', 2.8);
  clipTo(g, fc, () => { g.fillStyle = lin(g, 960, 858, 960, 965, [0, 'rgba(120,150,185,.28)'], [0.5, 'rgba(90,100,130,.05)'], [1, 'rgba(0,0,0,.15)']); g.fillRect(810, 850, 530, 160); grain(g, 820, 850, 340, 130, 77, 0.1, 0.12); });
  ink(g, '1143,884! 1012,970!', 2.2, { color: BINK }); ink(g, '1150,885! 1022,972!', 1.4, { color: BINK }); ink(g, '820,936! 1012,975! 1226,1005! 1328,914!', 2, { color: BINK });
  quad(g, [[1040, 966], [1228, 992], [1310, 911], [1312, 905], [1036, 958]], '#cfc4ac', 1.8); paper(g, [[1156, 882], [1308, 904], [1222, 985], [1037, 958]], 4, 7, 3);
  shape(g, '1070,928! 1108,906! 1119,909! 1082,933!', '#b4aa98', 1.9);
  shadow(g, 1720, 936, 100, 26, 0.46); const mug = '1645,814! 1646,870 1649,915 1655,932 1680,942 1705,944 1735,940 1750,928 1754,880 1755,814!', hd = '1753,836 1772,828 1786,838 1788,858 1780,886 1764,904 1751,908';
  ink(g, hd, 17, { a: 0, b: 0, color: BINK }); ink(g, hd, 11.5, { a: 0, b: 0, color: '#e9e2d6' });
  shape(g, mug, lin(g, 1645, 0, 1755, 0, [0, '#bdb8b6'], [0.12, '#f5efe4'], [0.55, '#f6eedf'], [0.75, '#cdbfb1'], [1, '#a5968e']), 2.8); clipTo(g, mug, () => { g.fillStyle = 'rgba(255,255,255,.75)'; fill(g, '1662,835! 1672,835! 1673,915! 1664,912!', 'rgba(255,255,255,.7)'); });
  g.beginPath(); g.ellipse(1700, 814, 55, 15, 0, 0, 7); g.fillStyle = '#fbf6ec'; g.fill(); g.lineWidth = 2.4; g.strokeStyle = BINK; g.stroke(); g.beginPath(); g.ellipse(1700, 816, 47, 10.5, 0, 0, 7); g.fillStyle = '#5d3f2f'; g.fill(); g.lineWidth = 1.6; g.stroke(); g.save(); g.beginPath(); g.ellipse(1700, 819, 40, 6.5, 0, 0, 7); g.fillStyle = 'rgba(150,105,75,.55)'; g.fill(); g.restore();
}
function pen(g) {
  shape(g, '0,-4! 58,-5.5 62,-4! 62,4! 58,5.5 0,4!', lin(g, 0, -6, 0, 6, [0, '#5b6680'], [0.4, '#2c3448'], [1, '#171c2a']), 1.8); shape(g, '62,-4.6! 68,-4.6! 68,4.6! 62,4.6!', '#c6a26f', 1.4);
  shape(g, '68,-5! 108,-4 114,0 108,4 68,5!', lin(g, 0, -6, 0, 6, [0, '#5b6680'], [0.4, '#2c3448'], [1, '#171c2a']), 1.8); shape(g, '0,-3.4! -10,-2.4! -22,0! -10,2.4! 0,3.4!', '#c6a26f', 1.4); ink(g, '72,-5.5 100,-5.5', 2.6, { a: 0, b: 0.3, color: '#c6a26f' });
}
