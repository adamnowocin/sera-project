// Usage: node render.cjs KEYS_DIR SHEET.json OUT_DIR [LAST_FRAME]   KEYS_DIR holds keys.json and keys.bin made by build.py
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
(async () => {
  const [dir, sheetFile, out, last] = process.argv.slice(2), read = f => fs.readFileSync(path.join(dir, f)), sheet = JSON.parse(fs.readFileSync(sheetFile));
  fs.mkdirSync(out, { recursive: true });
  const total = +last || sheet.frames, holds = sheet.sheet.map(([f, key, t], i, a) => [f, [key, t], i + 1 < a.length ? a[i + 1][0] : total]).filter(h => h[0] < total);
  const browser = await chromium.launch(), meta = JSON.parse(read('keys.json')), bin = read('keys.bin').toString('base64');
  await Promise.all([0, 1, 2, 3].map(async w => {
    const page = await browser.newPage(); page.on('pageerror', e => { console.error(e.message); process.exit(1); });
    await page.goto('file://' + path.join(__dirname, 'index.html')); await page.evaluate(([m, b]) => loadKeys(m, b), [meta, bin]);
    for (let i = w; i < holds.length; i += 4) {
      const [a, p, b] = holds[i], png = Buffer.from(await page.evaluate(p => window.shot(...p), p), 'base64');
      for (let f = a; f < Math.min(b, total); f++) fs.writeFileSync(path.join(out, `f_${String(f).padStart(4, '0')}.png`), png);
    }
  }));
  await browser.close();
})();
