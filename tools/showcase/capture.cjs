// capture.cjs gaze|room OUT_DIR : the page frame by frame as JPG files, 24 a second, for the films in showcase/. Time moves only when a frame is taken.
const { chromium } = require('playwright'), http = require('http'), fs = require('fs'), path = require('path'), root = path.join(__dirname, '../../web/sera');
const TYPE = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css' }, [what, out] = process.argv.slice(2); fs.mkdirSync(out, { recursive: true });
const WAY = [[0, .5, .5], [1, .5, .5], [2, .06, .45], [2.8, .06, .45], [4, .3, .04], [5.2, .9, .08], [5.8, .9, .08], [7, .95, .6], [8.2, .6, .97], [9.2, .12, .9], [9.7, .12, .9], [10.6, .5, .5], [11.5, .5, .5]];
const at = t => { const i = Math.max(0, WAY.findIndex((w, i) => WAY[i + 1] && t < WAY[i + 1][0])), [a, b] = [WAY[i], WAY[i + 1] || WAY[i]], k = Math.min(1, Math.max(0, (t - a[0]) / (b[0] - a[0] || 1))), s = k * k * (3 - 2 * k); return [a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s]; };
(async () => {
  const srv = http.createServer((q, r) => fs.readFile(path.join(root, decodeURIComponent(q.url.split('?')[0])), (e, d) => { r.writeHead(e ? 404 : 200, { 'content-type': TYPE[path.extname(q.url.split('?')[0])] || 'application/octet-stream' }); r.end(d); })); await new Promise(k => srv.listen(0, k));
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] }), p = await b.newPage({ viewport: what === 'gaze' ? { width: 640, height: 760 } : { width: 1280, height: 720 } });
  p.on('pageerror', e => { console.error(String(e)); process.exitCode = 1; });
  await p.addInitScript(() => { let q = [], t = 1000; window.requestAnimationFrame = f => q.push(f); window.cancelAnimationFrame = () => {}; performance.now = () => t; window.step = (dt, n = 1) => { while (n--) { t += dt * 1000; const r = q; q = []; r.forEach(f => f(t)); } }; });
  await p.goto(`http://127.0.0.1:${srv.address().port}/` + (what === 'gaze' ? 'index.html#gaze' : 'room.html'));
  const step = (dt, n) => p.evaluate(([dt, n]) => step(dt, n), [dt, n]), canvas = p.locator(what === 'gaze' ? '#gaze canvas' : '#drawn canvas'), box = await canvas.boundingBox();
  // The step and its picture in one go: the browser may empty a WebGL canvas in between.
  const shot = (i, dot) => p.evaluate(([sel, dot]) => { step(1 / 48, 2); const c = document.querySelector(sel), o = window.sheet ||= document.createElement('canvas'); o.width = c.width; o.height = c.height; const q = o.getContext('2d'); q.fillStyle = '#eae6dc'; q.fillRect(0, 0, o.width, o.height); q.drawImage(c, 0, 0); if (dot) { q.beginPath(); q.arc(dot[0] * o.width, dot[1] * o.height, 9, 0, 7); q.fillStyle = '#c0392b'; q.fill(); q.lineWidth = 3; q.strokeStyle = '#fff'; q.stroke(); } return o.toDataURL('image/jpeg', .95).split(',')[1]; }, [what === 'gaze' ? '#gaze canvas' : '#drawn canvas', dot]).then(d => fs.writeFileSync(path.join(out, `${String(i).padStart(4, '0')}.jpg`), Buffer.from(d, 'base64')));
  if (what === 'gaze') {
    await p.mouse.move(box.x + box.width / 2, box.y + box.height / 2); for (let i = 0; i < 400 && !(await p.evaluate(() => Gaze.state.cached > 20)); i++) { await step(1 / 30, 2); await p.waitForTimeout(40); }
    for (let i = 0; i < 24 * 11.5; i++) { const [x, y] = at(i / 24); await p.mouse.move(box.x + box.width * x, box.y + box.height * y); await shot(i, [x, y]); }
  } else {
    for (let i = 0; i < 900; i++) { const s = await p.evaluate(() => Drawn.state); if (s.loaded && s.loaded >= s.all && !s.busy) break; await step(1 / 30, 2); await p.waitForTimeout(40); }
    const from = +process.env.FROM || 0, to = +process.env.TO || 24 * 22; for (let i = 0; i < to; i++) { if (i === 12) await p.evaluate(() => Drawn.go('sofa')); i >= from ? await shot(i) : await step(1 / 48, 2); }
  }
  console.log(await p.evaluate(what => JSON.stringify(what === 'gaze' ? Gaze.state.cached : [Drawn.state.film, Drawn.state.loaded, Drawn.state.all, Drawn.state.busy]), what)); await b.close(); srv.close();
})();
