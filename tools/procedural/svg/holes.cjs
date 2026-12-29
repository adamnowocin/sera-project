// holes.cjs URL OUT.json [PART PARTS]: closed holes in the head that looks at the cursor, with the background showing through, on all ways between two drawings.
// Every entry is x, y and size in units of the drawing. Gaps between two locks are listed as well: look at each place that is new.
const { chromium } = require('playwright'), fs = require('fs');
const [url, out, part = 0, parts = 1] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 900, height: 900 } });
  await page.route('**/gaze.js*', async r => {
    const reply = await r.fetch(), body = (await reply.text()).replace('return { init, frame,', `return { poke(a, c, k) {
      from = a; to = c; t = k; route = []; behind = []; speed = 0; enter = [0, 0]; leave = [0, 0]; still = true; lean.x = lean.y = 0;
      const h = AIM[a], q = AIM[c]; sway = [aside(lerp(h[0], q[0], k), lerp(h[1], q[1], k)), SWAY[0] * lerp(h[1], q[1], k)]; draw(0); return view; }, ways() { return [...edges.keys()]; }, init, frame,`);
    await r.fulfill({ response: reply, body });
  });
  await page.goto(url + '#gaze'); await page.waitForFunction(() => { try { return Gaze.state.view.s !== 1 && Gaze.state.cached > 0; } catch (e) { return false; } }, null, { timeout: 60000 });
  const ways = (await page.evaluate(() => Gaze.ways())).map(w => w.split('-').map(Number)).filter(([a, b]) => a < b).filter((_, i) => i % parts == part), found = {};
  for (const [a, b] of ways) found[a + '-' + b] = await page.evaluate(([a, b]) => {
    const canvas = document.querySelector('#gaze canvas') || document.querySelector('canvas'), all = {};
    for (const t of [0, .25, .49, .51, .75, 1]) {
      const v = Gaze.poke(a, b, t), W = canvas.width, H = canvas.height, copy = Object.assign(document.createElement('canvas'), { width: W, height: H }), g = copy.getContext('2d');
      g.drawImage(canvas, 0, 0); const d = g.getImageData(0, 0, W, H).data, open = new Uint8Array(W * H), list = [];
      for (let i = 0; i < W * H; i++) open[i] = d[i * 4 + 3] < 150 ? 1 : 0;
      for (let i = 0; i < W * H; i++) {
        if (open[i] !== 1) continue;
        const todo = [i]; open[i] = 2; let n = 0, sx = 0, sy = 0, edge = false;
        while (todo.length) {
          const j = todo.pop(), x = j % W, y = j / W | 0; n++; sx += x; sy += y; edge ||= !x || !y || x === W - 1 || y === H - 1;
          for (const [k, ok] of [[j - 1, x], [j + 1, x < W - 1], [j - W, y], [j + W, y < H - 1]]) if (ok && open[k] === 1) { open[k] = 2; todo.push(k); }
        }
        if (!edge) list.push([sx / n - v.x, sy / n - v.y, n / v.s].map(q => Math.round(q / v.s)));
      }
      all[t] = list;
    }
    return all;
  }, [a, b]);
  fs.writeFileSync(out, JSON.stringify(found)); await browser.close();
})();
