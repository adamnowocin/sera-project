// Checks the acting without rendering: continuous lines, eyes on their target, and enough movement. Usage: node check.cjs [out.json]
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');
(async () => {
  const browser = await chromium.launch(), page = await browser.newPage();
  page.on('pageerror', e => { console.error(e.message); process.exit(1); });
  await page.goto('file://' + path.join(__dirname, 'index.html'));
  const r = await page.evaluate(() => {
    const turn = (a, b, c) => { const u = Math.atan2(b[1] - a[1], b[0] - a[0]), v = Math.atan2(c[1] - b[1], c[0] - b[0]); return Math.abs(Math.atan2(Math.sin(v - u), Math.cos(v - u))) / DEG; };
    const even = p => { const o = [p[0]]; let left = 1.5; for (let i = 1; i < p.length; i++) { let a = p[i - 1]; const b = p[i]; for (let d = Math.hypot(b[0] - a[0], b[1] - a[1]); d >= left; d = Math.hypot(b[0] - a[0], b[1] - a[1])) { a = [a[0] + (b[0] - a[0]) * left / d, a[1] + (b[1] - a[1]) * left / d]; o.push(a); left = 1.5; } left -= Math.hypot(b[0] - a[0], b[1] - a[1]); } return o; };
    const kinks = {}, gaps = {}, gaze = [], track = [], g = canvas(8, 8).getContext('2d'); let lines = 0;
    let now = 0; const seen = {};
    layer = (g0, L, move = still) => {
      for (const [i0, l] of L.lines.entries()) {
        lines++; const name = l[0] + l[4].length, p = even(pairs(l[4], move, L.at && L.at.lines[i0])), q = even(pairs(l[4], still)); let worst = 0, own = 0;
        for (let i = 4; i < p.length - 2; i++) worst = Math.max(worst, turn(p[i - 2], p[i], p[i + 2])); for (let i = 4; i < q.length - 2; i++) own = Math.max(own, turn(q[i - 2], q[i], q[i + 2])); worst -= own;
        const raw = pairs(l[4], move, L.at && L.at.lines[i0]); let stretch = 0; for (let i = 1; i < raw.length; i++) stretch = Math.max(stretch, Math.hypot(raw[i][0] - raw[i - 1][0], raw[i][1] - raw[i - 1][1]));
        if (worst > 25 && worst > (kinks[name] || [0])[0]) kinks[name] = [+worst.toFixed(0), +now.toFixed(2)]; if (stretch > 8) gaps[name] = Math.max(gaps[name] || 0, stretch);
      }
    };
    for (let i = 0; i < DUR * 24; i++) {
      now = i / 24; const s = state(now), a = [35 + s.yaw - s.gx * 38, s.pitch + s.gy * 32], e = Math.hypot(a[0] - s.gaze[0], a[1] - s.gaze[1]);
      gaze.push([now, s.targetName, +e.toFixed(1), +s.open.toFixed(2)]);
      if (i % 2 === 0) figure(g, now, s, (now >= T_CU && now < T_MED) || now >= T_END ? 'cu' : '');
      const H = headRig(s), A = s.pose === 'PEN' ? penArm(s, H.body)(true)(-240, 1040) : openArm(s, H.body)('palm')(-300, 730); track.push([now, H.spot('nose', 184, 338), A, s.f[1]]);
    }
    return { lines, kinks, gaps, gaze, track, cuts: SHOTS.map(s => s.from) };
  });
  await browser.close();
  const off = r.gaze.filter(q => q[3] > 0.3 && q[2] > 6), by = {}; off.forEach(q => { (by[q[1]] ||= []).push(q[0].toFixed(2) + 's:' + q[2]); });
  console.log('lines checked', r.lines, '| kinks not on the card [deg, s]', r.kinks, '| segments over 8 px', r.gaps);
  console.log('frames with open eyes off target by more than 6 deg:', off.length, 'of', r.gaze.length); for (const k in by) console.log(' ', k, by[k].length, by[k].slice(0, 3).join(' '), '...', by[k].at(-1));
  const still = [], W = 12; for (let i = W; i < r.track.length; i++) { const a = r.track[i - W], b = r.track[i]; if (r.cuts.some(c => a[0] < c && b[0] >= c)) continue; let d = 0; for (let k = i - W + 1; k <= i; k++) d += Math.hypot(r.track[k][1][0] - r.track[k - 1][1][0], r.track[k][1][1] - r.track[k - 1][1][1]); still.push([b[0], d]); }
  const v = still.map(q => q[1]).sort((a, b) => a - b); console.log('head travel per half second (card px): min', v[0].toFixed(1), 'median', v[v.length >> 1].toFixed(1), 'max', v.at(-1).toFixed(1));
  if (process.argv[2]) fs.writeFileSync(process.argv[2], JSON.stringify(r));
})();
