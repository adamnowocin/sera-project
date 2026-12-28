const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
(async () => {
  const [mode, out, list] = process.argv.slice(2);
  fs.mkdirSync(out, { recursive: true });
  const frames = mode === 'stills' ? list.split(',').map(Number) : Array.from({ length: 25 * 24 }, (_, i) => i / 24);
  const n = mode === 'stills' ? 1 : 4;
  const browser = await chromium.launch();
  await Promise.all(Array.from({ length: n }, async (_, w) => {
    const page = await browser.newPage();
    page.on('pageerror', e => { console.error(e.message); process.exit(1); });
    await page.goto('file://' + path.join(__dirname, 'index.html'));
    for (let i = w; i < frames.length; i += n) {
      const b = await page.evaluate(([t, k]) => window.frame(t, k), [frames[i], mode === 'stills' ? 'image/png' : 'image/jpeg']);
      fs.writeFileSync(path.join(out, mode === 'stills' ? `s_${frames[i]}.png` : `f_${String(i).padStart(4, '0')}.jpg`), Buffer.from(b, 'base64'));
    }
  }));
  await browser.close();
})();
