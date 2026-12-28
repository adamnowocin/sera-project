// Renders the bust in the frame of the reference drawings (assets/characters/sera_head_keys), 1800x1800.
// Usage: node poses.cjs OUT_DIR [NAME=yaw,pitch[,roll[,open[,gx[,gy]]]] | torso]...   Default: every key pose, the half-bowed check and the torso.
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');
const ALL = ['card=0,0', 'turn=16,0', 'turn_up=14,-11,0,1.12,0,-0.2', 'down=0,27,0,1,0,0.7', 'half_down=6,14,0,1,0.1,0.4', 'torso'];
(async () => {
  const [out, ...list] = process.argv.slice(2);
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch(), page = await browser.newPage();
  page.on('pageerror', e => { console.error(e.message); process.exit(1); });
  await page.goto('file://' + path.join(__dirname, 'index.html'));
  for (const item of list.length ? list : ALL) {
    const [name, spec] = item.split('=');
    const png = await page.evaluate(v => {
      const c = canvas(1800, 1800), g = c.getContext('2d'); g.fillStyle = '#e9e5da'; g.fillRect(0, 0, 1800, 1800); g.scale(2, 2); g.translate(125, 95);
      if (!v) {
        poly(g, sample('222,474 232,458 252,446 300,432 350,426 366,422.5 373,423 377.5,426.5 380.5,434 376,446 330,500 262,522 244,514', true), TONE.shirtS);
        layer(g, HEAD.base.neck); for (const n of ['armLc', 'armR', 'coat', 'gold', 'shirt', 'bands', 'tailR', 'tailL', 'loopR', 'loopL', 'knot', 'edge']) layer(g, TORSO[n]);
      } else {
        const s = { ...state(1), pose: 'OPEN', t: 0, yaw: v[0], pitch: v[1], roll: v[2] || 0, open: v[3] ?? 1, gx: v[4] || 0, gy: v[5] || 0, hx: 0, hy: 0, lean: 0, turn: 0, sink: 0, breath: 0, bang: 0, frown: 0, brow: 0, mouth: 0, wind: 0, blue: 0, tail: [0, 0, 0, 0], lockL: [0, 0], lockR: [0, 0] };
        g.scale(1 / HEAD_SCALE, 1 / HEAD_SCALE); g.translate(-HEAD_AT[0], -HEAD_AT[1]); figure(g, 0, s, 'cu');
      }
      return c.toDataURL().split(',')[1];
    }, spec ? spec.split(',').map(Number) : null);
    fs.writeFileSync(path.join(out, name + '.png'), Buffer.from(png, 'base64'));
  }
  await browser.close();
})();
