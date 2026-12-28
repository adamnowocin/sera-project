// Usage: node fit.cjs WORK_DIR   For every computed drawing: which neighbouring key it starts from and how far along the move it stands. Updates sheet.json.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
(async () => {
  const dir = process.argv[2], read = f => fs.readFileSync(path.join(dir, f)), sheet = JSON.parse(read('sheet.json'));
  const browser = await chromium.launch(), meta = JSON.parse(read('keys.json')), bin = read('keys.bin').toString('base64');
  const todo = sheet.sheet.map((e, j) => [e, j]).filter(([e]) => e[2]);
  await Promise.all([0, 1, 2, 3].map(async w => {
    const page = await browser.newPage(); page.on('pageerror', e => { console.error(e.message); process.exit(1); });
    await page.goto('file://' + path.join(__dirname, 'index.html')); await page.evaluate(([m, b]) => loadKeys(m, b), [meta, bin]);
    for (let i = w; i < todo.length; i += 4) {
      const [e, j] = todo[i], a = sheet.sheet[j - 1][1];
      const [c, key, t] = await page.evaluate(([b, s]) => window.fit(b, s), [read(`drawings/${String(j).padStart(3, '0')}.png`).toString('base64'), [[a, 1], [a + 1, -1]]]);
      e[1] = key; e[2] = t; console.log(j, key === a ? 'from previous' : 'from next', t, c.toFixed(2));
    }
  }));
  await browser.close(); fs.writeFileSync(path.join(dir, 'sheet.json'), JSON.stringify(sheet));
})();
