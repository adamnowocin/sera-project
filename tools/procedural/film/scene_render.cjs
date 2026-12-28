// Usage: node scene_render.cjs WORK_DIR OUT_DIR [SCALE] [DRAWING...]   WORK_DIR holds drawings.json, drawings.bin and sheets.bin made by scene.py; SCALE 2 gives 4K from a 1080p clip.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
(async () => {
  const [dir, out, scale = '1', ...only] = process.argv.slice(2), read = f => fs.readFileSync(path.join(dir, f)), meta = JSON.parse(read('drawings.json')), bin = read('drawings.bin').toString('base64'), tones = read('sheets.bin').toString('base64');
  fs.mkdirSync(out, { recursive: true });
  const holds = meta.start.map((a, j) => [j, a, meta.start[j + 1] ?? meta.frames]).filter(h => !only.length || only.includes(String(h[0]))), browser = await chromium.launch();
  await Promise.all([0, 1, 2, 3].map(async w => {
    const page = await browser.newPage(); page.on('pageerror', e => { console.error(e.message); process.exit(1); });
    await page.goto('file://' + path.join(__dirname, 'scene.html')); await page.evaluate(a => loadScene(...a), [meta, bin, tones]);
    for (let i = w; i < holds.length; i += 4) {
      const [j, a, b] = holds[i], png = Buffer.from(await page.evaluate(p => window.shot(...p), [j, +scale]), 'base64');
      if (only.length) fs.writeFileSync(path.join(out, `d_${j}.png`), png); else for (let f = a; f < b; f++) fs.writeFileSync(path.join(out, `f_${String(f).padStart(4, '0')}.png`), png);
    }
  }));
  await browser.close();
})();
