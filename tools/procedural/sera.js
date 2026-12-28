// Sera is drawn from rig_data.js: closed ink-free fills plus one stroke per line, all in the 650x900 bust box of the character card.
const HEAD_SCALE = 0.5993, HEAD_AT = [1229.86, 234.7], DEG = Math.PI / 180;
const smooth01 = v => ease(v);
const rotAbout = (p, c, a) => { const k = Math.cos(a), s = Math.sin(a), dx = p[0] - c[0], dy = p[1] - c[1]; return [c[0] + dx * k - dy * s, c[1] + dx * s + dy * k]; };

const P2 = s => s.trim().split(/\s+/).map(q => q.split(',').map(Number));
const interp = (c, x) => { if (x <= c[0][0]) return c[0][1]; for (let i = 1; i < c.length; i++) if (x <= c[i][0]) return lerp(c[i - 1][1], c[i][1], (x - c[i - 1][0]) / (c[i][0] - c[i - 1][0])); return c[c.length - 1][1]; };
const EYE = {
  right: {
    lash: P2('975,438 990,412 1012,385 1037,362 1006,354 970,354 1008,346 1035,330 1068,308 1100,292 1140,282 1200,277 1290,278 1380,286 1432,286 1476,260 1462,286 1452,297 1500,314 1584,321 1548,334 1520,352 1496,388 1470,425 1436,464 1448,430 1462,390 1472,354 1440,343 1390,336 1330,329 1230,326 1130,331 1082,346 1044,372 1012,402'),
    top: P2('975,430 1010,395 1050,360 1100,335 1160,326 1250,324 1340,329 1420,340 1478,356'),
    low: P2('975,440 1005,478 1050,512 1110,537 1180,550 1240,553 1300,547 1370,525 1430,480 1478,420'),
    line: P2('1106,534 1140,545 1190,552 1240,554 1290,549 1335,538 1372,522'),
    ticks: ['1366,520 1378,530 1388,540', '1402,504 1412,513 1420,523', '1430,482 1445,486 1456,494', '1384,508 1398,500 1412,492'],
    crease: P2('966,312 985,286 1010,266 1050,250 1100,240 1160,236 1240,238 1322,243'),
    iris: { x: 1220, y: 414, rx: 119, ry: 110, px: 1221, py: 402, prx: 25, pry: 41, hx: 1142, hy: 388 }, reach: 128
  },
  left: {
    lash: P2('160,377 190,366 214,356 236,344 218,314 240,326 262,326 310,317 380,319 440,334 500,362 543,398 566,440 575,474 556,452 532,426 500,402 452,381 392,370 322,363 272,370 242,384 248,412 262,450 288,505 262,474 240,440 222,410 208,384'),
    top: P2('205,390 240,378 280,366 330,361 392,368 452,380 505,405 545,438 575,474'),
    low: P2('205,395 240,440 265,480 300,530 350,572 430,588 490,580 530,562 562,520 578,470'),
    line: P2('346,570 375,582 420,590 465,586 500,578 536,560'),
    ticks: ['340,566 334,574 326,584', '318,548 308,555 298,564', '298,528 286,534 274,542'],
    crease: P2('296,282 340,283 390,287 440,300 490,322 530,346 556,364'),
    iris: { x: 432, y: 456, rx: 91, ry: 101, px: 443, py: 446, prx: 26, pry: 41, hx: 375, hy: 424, round: true }, reach: 96
  }
};
function drawEye(g, e, s) {
  const o = s.open * (1 - 0.42 * clamp(s.gy)) + 0.07 * clamp(-s.gy) * s.open, mid = x => lerp(interp(e.top, x), interp(e.low, x), 0.82), shut = x => (1 - Math.min(o, 1)) * (mid(x) - interp(e.top, x)) - Math.max(0, o - 1) * 34;
  const lid = e.top.map(([x, y]) => [x, y + shut(x)]), low = e.low.map(([x, y]) => [x, y + Math.max(0, o - 1) * 10]);
  if (o > 0.08) {
    g.save(); trace(g, lid.concat([...low].reverse())); g.closePath(); g.clip();
    g.fillStyle = '#fbfaf9'; g.fillRect(100, 200, 1500, 420);
    trace(g, lid.concat(lid.map(([x, y]) => [x, y + 34 * Math.min(1, o + 0.2)]).reverse())); g.closePath(); g.fillStyle = '#c9c3c4'; g.fill();
    const q = e.iris, dx = s.gx * e.reach, dy = s.gy * (s.gy > 0 ? 66 : 40);
    g.save(); g.translate(dx, dy); g.beginPath(); g.ellipse(q.x, q.y, q.rx, q.ry, 0, 0, 7); g.fillStyle = lin(g, 0, q.y - q.ry, 0, q.y + q.ry, [0, '#41536e'], [0.3, '#5f7694'], [0.5, '#7893b3'], [0.56, '#8faccb'], [1, '#a9c6e0']); g.fill();
    g.save(); g.clip(); g.fillStyle = 'rgba(66,88,118,.55)'; trace(g, [[q.x - q.rx, q.y - q.ry], [q.x + q.rx, q.y - q.ry], [q.x + q.rx, q.y - 8], [q.x + 40, q.y - 2], [q.x + 20, q.y - 40], [q.x - 30, q.y - 40], [q.x - 45, q.y + 4], [q.x - q.rx, q.y + 26]]); g.closePath(); g.fill();
    g.beginPath(); g.ellipse(q.x, q.y + q.ry * 0.62, q.rx * 0.62, q.ry * 0.26, 0, 0, 7); g.fillStyle = 'rgba(205,228,245,.6)'; g.fill();
    if (s.blue > 0) { g.globalAlpha = s.blue; g.globalCompositeOperation = 'screen'; g.fillStyle = lin(g, 0, q.y - 30, 0, q.y + q.ry, [0, 'rgba(60,170,235,0)'], [1, 'rgba(120,225,255,.75)']); g.fillRect(q.x - q.rx, q.y - q.ry, 2 * q.rx, 2 * q.ry); } g.restore();
    g.beginPath(); g.ellipse(q.x, q.y, q.rx - 6, q.ry - 6, 0, 0.72, 6.283 + 0.42); g.lineWidth = 14; g.strokeStyle = '#1d2433'; g.stroke();
    g.beginPath(); g.ellipse(q.px, q.py, q.prx + 9, q.pry + 9, 0, 0, 7); g.fillStyle = 'rgba(45,62,92,.55)'; g.fill(); g.beginPath(); g.ellipse(q.px, q.py, q.prx, q.pry, 0, 0, 7); g.fillStyle = '#1b2439'; g.fill();
    g.fillStyle = '#fff'; if (q.round) { g.beginPath(); g.arc(q.hx, q.hy, 18, 0, 7); g.fill(); } else { trace(g, [[q.hx - 24, q.hy - 14], [q.hx + 24, q.hy - 17], [q.hx + 26, q.hy + 8], [q.hx - 22, q.hy + 14]]); g.closePath(); g.fill(); }
    if (s.blue > 0) { crystalGlint(g, q.x + q.rx * 0.34, q.y + q.ry * 0.36, 26, s.blue); }
    g.restore(); g.restore();
    ink(g, e.line.map(([x, y]) => [x, y + Math.max(0, o - 1) * 10, false]), 10, { raw: true, a: 0.4, b: 0.3, color: '#2b1c1c' });
    for (const t of e.ticks) ink(g, P2(t), 9, { raw: true, a: 0.2, b: 0.6, color: '#3b2623' });
  }
  const thin = lerp(0.42, 1, clamp(o * 1.4)); trace(g, e.lash.map(([x, y]) => { const m = interp(e.top, x); return [x, m + (y - m) * (y > m + 4 ? thin : lerp(0.8, 1, clamp(o))) + shut(x)]; })); g.closePath(); g.fillStyle = '#1c1516'; g.fill();
  ink(g, e.crease.map(([x, y]) => [x, y + shut(x) * 0.18, false]), 8, { raw: true, a: 0.35, b: 0.5, color: '#4a2e2a' });
}
function crystalGlint(g, x, y, r, a) { g.save(); g.globalAlpha = a; g.fillStyle = '#eafaff'; g.translate(x, y); g.beginPath(); for (let k = 0; k < 12; k++) { const q = k * Math.PI / 6, d = k % 2 ? r * 0.28 : r; g.lineTo(Math.sin(q) * d, -Math.cos(q) * d); } g.fill(); g.restore(); }

function mouth(g, s) {
  const m = s.mouth, L = '#3a2321';
  if (m > 0.02) {
    trace(g, sample([[712, 1181, true], [760, 1176, false], [850, 1172, false], [950, 1180, false], [1018, 1196, true], [960, 1200 + 62 * m, false], [870, 1206 + 92 * m, false], [780, 1198 + 66 * m, false]], true)); g.closePath(); g.save(); g.fillStyle = '#7c3f3f'; g.fill(); g.clip();
    g.beginPath(); g.ellipse(870, 1212 + 96 * m, 90, 44 * m, 0, 0, 7); g.fillStyle = '#c27a70'; g.fill(); g.restore();
    ink(g, [[700, 1181, false], [760, 1176, false], [850, 1172, false], [950, 1180, false], [1026, 1198, false]], 11, { raw: false, a: 0.15, b: 0.3, color: L });
    ink(g, [[790, 1202 + 70 * m, false], [870, 1208 + 92 * m, false], [940, 1204 + 68 * m, false]], 6, { a: 0.4, b: 0.4, color: '#7a4a40' });
  } else { ink(g, P2('698,1181 725,1178 757,1184'), 20, { raw: true, a: 0.1, b: 0.15, color: L }); ink(g, P2('804,1184 850,1180 900,1181 960,1187 1000,1193 1030,1200'), 17, { raw: true, a: 0.1, b: 0.3, color: L }); }
  const d = 74 * m; fill(g, [[782, 1270 + d, true], [840, 1275 + d, false], [906, 1272 + d, true], [884, 1298 + d, false], [846, 1309 + d, false], [805, 1298 + d, false]], TONE.skinS);
}
function nose(g) { const L = '#4b302b'; ink(g, [[632, 662, false], [612, 742, false], [574, 832, false]], 15, { a: 0.5, b: 0.12, color: L }); ink(g, [[568, 852, false], [600, 912, false], [652, 968, false]], 16, { a: 0.12, b: 0.45, color: L }); ink(g, [[722, 926, false], [752, 928, false]], 8, { a: 0.3, b: 0.3, color: '#b98672' }); }
function blush(g) { for (const [x, y, r, a] of [[400, 760, 180, 0.13], [1290, 800, 280, 0.12]]) { g.fillStyle = rad(g, x, y, r, [0, `rgba(240,135,105,${a})`], [1, 'rgba(240,135,105,0)']); g.fillRect(x - r, y - r, 2 * r, 2 * r); } }


// The body breathes and leans; arms, neck and head hang on it.
function bodyMove(s) {
  return (x, y) => { const up = clamp((1000 - y) / 480), chest = clamp((760 - y) / 200); return [x + s.lean * up + (x - 300) * 0.007 * s.breath * chest + s.turn * up * (0.6 + 0.4 * Math.cos((x - 300) / 180)), y - 2.6 * s.breath * chest + s.sink * chest]; };
}

// The head turns by blending key drawings (card, turned, turned and raised, bowed); roll, position and hair sway come on top.
function headRig(s) {
  const up = Math.max(0, -s.pitch) / 11, dn = Math.max(0, s.pitch) / 27, w = { T: s.yaw / 16 - 0.875 * up, U: up, D: dn, H: dn < 1 ? 4 * dn * (1 - dn) : 0 }, body = bodyMove(s), n = body(290, 470), roll = s.roll * DEG;
  const ox = n[0] - 290 + s.hx, oy = n[1] - 470 + s.hy, put = (X, Y) => { const p = rotAbout([X, Y], [290, 440], roll); return [p[0] + ox, p[1] + oy]; };
  const sway = (y, y0, len, n, amp) => { const k = clamp((y - y0) / len); return amp * (4 * k * (1 - k) * n[0] + k * (2 * k - 1) * n[1] - Math.sin(roll) * (y - y0) * 0.8 * k); };
  const front = (x, y, X, Y) => {
    const p = put(X, Y), L = ease((134 - x) / 34), R = ease((x - 292) / 40), k = clamp((y - 170) / 110) ** 1.5 * (1 - L) * (1 - R);
    const d = L * sway(y, 200, 130, s.lockL, 0.45) + R * sway(y, 245, 265, s.lockR, 1) + k * (s.bang + 0.9 * Math.sin(s.t * 1.9 + x * 0.045) * (0.6 + s.wind * 1.6));
    return [p[0] + d, p[1] - Math.abs(d) * 0.12 - k * Math.abs(s.bang) * 0.25];
  };
  const tail = (x, y, X, Y) => {
    const p = put(X, Y), n = [0, 0, ...s.tail, 2 * s.tail[3] - s.tail[2]], k = clamp((y - 70) / 500, 0, 1.1) * 4, i = Math.min(3, Math.floor(k)), f = k - i, [a, b, c, e] = n.slice(i, i + 4);
    const d = b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - e + f * (3 * (b - c) + e - a)));
    return [p[0] + d - Math.sin(roll) * Math.max(0, y - 70) * 0.7, p[1] - Math.abs(d) * 0.16];
  };
  const F = {}; for (const k in HEAD.features) { const { at: [cx, cy], keys } = HEAD.features[k], v = [cx, cy, 1, 0, 0, 1]; for (const q in keys) keys[q].forEach((e, i) => { v[i] += w[q] * (e - [cx, cy, 1, 0, 0, 1][i]); }); F[k] = { cx, cy, v }; }
  const spot = (k, x, y) => { const { cx, cy, v } = F[k]; return put(v[0] + v[2] * (x - cx) + v[4] * (y - cy), v[1] + v[3] * (x - cx) + v[5] * (y - cy)); };
  const layers = {}; for (const k in HEAD.base) layers[k] = posed(k, w);
  return {
    body, layers, front, tail, spot, face: (x, y, X, Y) => put(X, Y),
    back: (x, y, X, Y) => { const p = put(X, Y); if (y > 368 && x > 368) p[0] += s.lockR[0] * 0.5 * clamp((y - 370) / 34); return p; },
    side: (x, y, X, Y) => { const p = put(X, Y), d = sway(y, 300, 220, s.lockL, 1); return [p[0] + d, p[1] - Math.abs(d) * 0.12]; },
    neck: (x, y, X, Y) => { const k = ease((508 - y) / 120), a = body(x, y), b = put(X, Y); return [lerp(a[0] + X - x, b[0], k), lerp(a[1] + Y - y, b[1], k)]; },
    // Draws a feature given in card coordinates where the blended pose puts it.
    on: (g, k, fn) => { const { cx, cy, v } = F[k]; g.save(); g.translate(290 + ox, 440 + oy); g.rotate(roll); g.translate(-290, -440); g.transform(v[2], v[3], v[4], v[5], v[0] - v[2] * cx - v[4] * cy, v[1] - v[3] * cx - v[5] * cy); fn(); g.restore(); }
  };
}

// Draws details placed on a moving surface: the local tilt of the surface becomes a canvas transform.
function onSurface(g, move, x, y, fn) {
  const a = move(x - 8, y), b = move(x + 8, y), c = move(x, y - 8), d = move(x, y + 8), m = move(x, y), ux = (b[0] - a[0]) / 16, uy = (b[1] - a[1]) / 16, vx = (d[0] - c[0]) / 16, vy = (d[1] - c[1]) / 16;
  g.save(); g.transform(ux, uy, vx, vy, m[0] - ux * x - vx * y, m[1] - uy * x - vy * y); fn(); g.restore();
}
const BROW = {
  right: { p: '219,252.4! 228,246.6 240,242.6 262,238.4 285,236 300,235.2 311,236! 300,237.2 285,239.6 262,245.4 240,250.2 228,252.8', c: 262, dir: 1 },
  left: { p: '124,244.6! 135,243.8 147,245.2 158,247.6 168,251.6 175,256.4 177.5,260! 170,257.8 160,254.4 150,250 140,246.8', c: 152, dir: -1 }
};
function features(g, s, H) {
  const old = inkScale; inkScale = 1;
  const small = fn => { g.save(); g.translate(100, 220); g.scale(1 / 7, 1 / 7); fn(); g.restore(); };
  for (const k of ['right', 'left']) H.on(g, k === 'right' ? 'eyeR' : 'eyeL', () => {
    g.globalAlpha = 0.75; fill(g, k === 'right' ? '227.5,263 231,257.5 240,253.6 255,251.8 243,257.5 238,266 233,270 229,268' : '150,254 160,255 172,259 181,269 184,276 178,272 168,264.5 158,258.8', TONE.skinS); g.globalAlpha = 1;
    small(() => drawEye(g, EYE[k], s));
  });
  for (const k of ['right', 'left']) H.on(g, k === 'right' ? 'browR' : 'browL', () => {
    const b = BROW[k], pts = sample(b.p, true).map(([x, y]) => { const inner = clamp(0.5 - b.dir * (x - b.c) / 90); return [x + b.dir * s.frown * -1.2 * inner, y - s.brow * 7 + s.frown * (3.2 * inner - 1.4 * (1 - inner))]; });
    trace(g, pts); g.closePath(); g.fillStyle = '#231c22'; g.fill();
  });
  H.on(g, 'nose', () => small(() => nose(g)));
  H.on(g, 'mouth', () => small(() => mouth(g, s)));
  inkScale = old;
}

// Arms bend at the shoulder, elbow, wrist and finger roots; weights fade between the parts, so a sleeve line never breaks at a joint.
const J = { sh: [80, 590], el: [8, 905], wr: [-184, 852], ix: [-338, 806], mi: [-322, 826], ri: [-298, 842], pi: [-262, 852], th: [-262, 772] };
function openArm(s, body) {
  const move = part => (x, y) => {
    let p = [x, y]; const turn = (c, a, w) => { if (w > 0) p = rotAbout(p, c, a * w); };
    if (part === 'mid') turn(J.mi, s.f[1], smooth01((834 - y) / 46)); else if (part === 'ring') turn(J.ri, s.f[2], smooth01((848 - y) / 50)); else if (part === 'pinky') turn(J.pi, s.f[3], smooth01((858 - y) / 48));
    else if (part === 'palm') { turn(J.ix, s.f[0], smooth01((-338 - x) / 34)); if (x < -254 && x > -328) turn(J.th, -s.f[4], smooth01((-256 - x) / 38) * smooth01((788 - y) / 12)); }
    const palm = part !== 'arm';
    if (palm) turn(J.wr, s.wrist, smooth01((-180 - x) / 26));
    turn(J.el, s.elbow, smooth01((-15 - x) / 85) * (x < -90 ? 1 : smooth01((y - 790) / 52)));
    turn(J.sh, s.shoulder, smooth01((y - 560) / 170));
    const w = smooth01((640 - y) / 90), b = body(x, y), c = body(80, 620); return [lerp(p[0] + c[0] - 80, p[0] + b[0] - x, w), lerp(p[1] + c[1] - 620, p[1] + b[1] - y, w)];
  };
  return move;
}
function penArm(s, body) {
  return hand => (x, y) => {
    const w = hand ? 1 : smooth01((36 - x) / 190), e = 0.45 * smooth01((y - 640) / 280), k = Math.max(w, e), b = body(x, y), u = smooth01((900 - y) / 330);
    let p = [x + s.pen[0] * k, y + s.pen[1] * k]; if (w > 0) p = rotAbout(p, [-160 + s.pen[0], 1090 + s.pen[1]], s.penRoll * w * w);
    return [lerp(p[0], p[0] + b[0] - x, u), lerp(p[1], p[1] + b[1] - y, u)];
  };
}
const NIB = [-196.5, 1144];
function fountainPen(g, move) {
  onSurface(g, move, -225, 1015, () => {
    g.translate(-256.5, 880); g.rotate(Math.atan2(264, 60)); const dark = lin(g, 0, -9, 0, 9, [0, '#262c3c'], [0.42, '#3f4760'], [0.62, '#8d93b0'], [0.72, '#4a5270'], [1, '#262c3c']), ringC = '#e5dcab', w = 2.2;
    const part = (d, c) => { fill(g, d, c); ink(g, d, w, { closed: true, color: TONE.ink }); };
    part('2,-4 8,-7.6 16,-8.6! 16,8.6! 8,7.6 2,4 0,0', '#59607c'); part('16,-9! 104,-10! 104,10! 16,9!', dark); part('104,-9! 214,-7.4! 214,7.4! 104,9!', dark); part('16,-9! 22,-9! 22,9! 16,9!', ringC); part('97,-10.6! 104,-10.6! 104,10.6! 97,10.6!', ringC);
    part('30,-14! 34,-15.4 84,-13.6! 86,-10.6! 32,-10.4!', ringC); part('214,-7.6! 221,-7.4! 221,7.4! 214,7.6!', ringC); part('221,-6! 238,-8.6 252,-5.4 271,0! 252,5.4 238,8.6 221,6!', '#f0e2b0'); ink(g, '247,0 270,0', 1.8, { a: 0, b: 0.2, color: TONE.ink }); g.beginPath(); g.arc(246, 0, 2, 0, 7); g.fillStyle = TONE.ink; g.fill();
  });
}

const tableEdge = x => 675 + (x - 62) * 0.10467;
function figure(g, t, s, view) {
  g.save(); g.translate(HEAD_AT[0] + (s.pose === 'PEN' ? LEAN[0] : 0), HEAD_AT[1] + (s.pose === 'PEN' ? LEAN[1] : 0)); g.scale(HEAD_SCALE, HEAD_SCALE);
  const H = headRig(s), body = H.body, Q = H.layers, hairTone = () => { g.fillStyle = lin(g, 120, 40, 420, 520, [0, 'rgba(130,140,180,.16)'], [0.45, 'rgba(70,80,120,0)'], [1, 'rgba(12,16,34,.26)']); g.fillRect(-200, -200, 1100, 1100); };
  const back = () => { layer(g, Q.tail, H.tail, { inside: hairTone }); layer(g, Q.back, H.back, { inside: hairTone }); };
  const torso = (rest = true) => {
    poly(g, sample('222,474 232,458 252,446 300,432 350,426 366,422.5 373,423 377.5,426.5 380.5,434 376,446 330,500 262,522 244,514', true).map(p => body(...p)), TONE.shirtS);
    layer(g, Q.neck, H.neck);
    if (rest) layer(g, TORSO.armR, body);
    for (const n of ['coat', 'gold', 'shirt', 'bands', 'tailR', 'tailL', 'loopR', 'loopL', 'knot', 'edge']) layer(g, TORSO[n], body);
    g.save(); g.beginPath(); const c = body(160, 896); g.ellipse(c[0], c[1], 11.5, 16, -0.1, 0, 7); g.fillStyle = TONE.gold; g.fill(); g.lineWidth = 2; g.strokeStyle = TONE.ink; g.stroke(); g.restore();
  };
  const head = () => {
    layer(g, Q.side, H.side, { inside: hairTone });
    layer(g, Q.face, H.face, { inside: () => { H.on(g, 'blush', () => { g.translate(100, 220); g.scale(1 / 7, 1 / 7); blush(g); }); g.beginPath(); Q.front.shape.forEach((q, i) => path(g, q, (x, y, X, Y) => { const p = H.front(x, y, X, Y); return [p[0] + 4.5, p[1] + 8.5]; }, Q.front.at.shape[i])); g.fillStyle = TONE.skinS; g.fill(); } });
    layer(g, Q.burn, H.face); features(g, s, H); layer(g, Q.ear, H.face); layer(g, Q.front, H.front, { inside: hairTone });
  };
  if (s.pose === 'PEN') {
    const A = penArm(s, body), hand = A(true), arm = A(false);
    layer(g, ARM_PEN.cuff, arm); layer(g, ARM_PEN.hand, hand); fountainPen(g, hand); layer(g, ARM_PEN.index, hand); layer(g, ARM_PEN.thumb, hand); layer(g, ARM_PEN.shirt, arm); layer(g, ARM_PEN.sleeve, arm); layer(g, ARM_PEN.band, arm);
    const e = x => (tableEdge(HEAD_AT[0] + LEAN[0] + x * HEAD_SCALE) - HEAD_AT[1] - LEAN[1]) / HEAD_SCALE - 1.5;
    const above = fn => { g.save(); trace(g, [[-300, -300], [1000, -300], [1000, e(1000)], [-300, e(-300)]]); g.closePath(); g.clip(); fn(); g.restore(); };
    above(() => { back(); torso(false); });
    for (const n of ['cuff', 'hand', 'shirt', 'sleeve', 'band']) layer(g, ARM_REST[n], body);
    for (const x of [344, 374]) { const c = body(x, x === 344 ? 1112 : 1106); g.beginPath(); g.arc(c[0], c[1], 9.6, 0, 7); g.fillStyle = TONE.brass; g.fill(); g.lineWidth = 2; g.strokeStyle = TONE.ink; g.stroke(); }
    layer(g, { shape: [], fills: [], base: 'coat', lines: TORSO.coat.lines.filter(l => l[0] === 'seamR').map(l => [...l.slice(0, 4), l[4].slice(0, 2 * l[4].filter((v, i) => i % 2 && v < 812).length)]) }, body);
    head();
  } else {
    back();
    if (view === 'cu') layer(g, TORSO.armLc, body);
    else { const A = openArm(s, body), arm = A('arm'); layer(g, ARM_OPEN.cuff, arm); for (const n of ['palm', 'mid', 'ring', 'pinky']) layer(g, ARM_OPEN[n], A(n)); layer(g, ARM_OPEN.shirt, arm); layer(g, ARM_OPEN.sleeve, arm); layer(g, ARM_OPEN.band, arm); }
    torso(); head();
  }
  g.restore();
}
