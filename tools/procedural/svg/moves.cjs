// The drawings of the Room tab as files, and the ways Sera takes in the Drawn room tab: moves.cjs WORK
// WORK/src: NAME/K.webp and NAME.json (the rest of the film), room.webp. WORK/ways.json: the ways between her place, the desk and the sofa, drawing by drawing (see passes.cjs), and how long the drawings of the films are held.
const { chromium } = require('playwright'), fs = require('fs'), path = require('path'), WEB = path.join(__dirname, '../../../web/sera'), { SPOT, passes } = require('./passes.cjs'), WORK = process.argv[2], SRC = path.join(WORK, 'src');
(async () => {
  global.window = {}; const read = n => { eval(fs.readFileSync(`${WEB}/data/${n}.js`, 'utf8')); return window[n.toUpperCase()]; };
  for (const n of ['walk', 'sit', 'lie', 'desk', 'write']) {
    const { image, ...rest } = read(n); fs.mkdirSync(`${SRC}/${n}`, { recursive: true });
    image.forEach((b, k) => b && fs.writeFileSync(`${SRC}/${n}/${k}.webp`, Buffer.from(b, 'base64'))); fs.writeFileSync(`${SRC}/${n}.json`, JSON.stringify(rest)); console.log(n, image.length);
  }
  fs.writeFileSync(`${SRC}/room.webp`, Buffer.from(read('set').room, 'base64'));
  const b = await chromium.launch(), p = await b.newPage({ viewport: { width: 900, height: 600 } });
  await p.goto(`file://${path.resolve(WEB)}/index.html#room`); await p.waitForFunction(() => typeof Steps !== 'undefined' && Steps.ring.length, null, { timeout: 30000 });
  const r = { ...await passes(p), ...await p.evaluate(async SPOT => {
    const films = {}; for (const f of ['desk', 'write', 'sit', 'lie']) { const { frames, soles } = await Figure.film(f, false); films[f] = { hold: frames, soles }; }
    return { stand: Object.fromEntries(Object.entries(SPOT).map(([k, [, , h]]) => { const d = Steps.ring[Steps.rest(h)]; return [k, [d.k, d.m ? 1 : 0]]; })), films };
  }, SPOT) };
  fs.writeFileSync(path.join(WORK, 'ways.json'), JSON.stringify(r)); await b.close();
})();
