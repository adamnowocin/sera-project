// sheets.cjs OUT_DIR [NAME ...] : the still pictures of showcase/ from the SVG files. NB3=picture.jpg : the drawing the standing figure was read from, cut to her.
const { chromium } = require('playwright'), fs = require('fs'), path = require('path'), root = path.join(__dirname, '../..'), [out, ...only] = process.argv.slice(2);
const svg = (f, keep) => { let s = fs.readFileSync(path.join(root, 'svg', f), 'utf8'); if (keep) for (const id of ['colours', 'shadows', 'lines', 'details', 'eyes_open', 'eyes_shut']) if (!keep.includes(id)) s = s.replace(`<g id="${id}"`, `<g visibility="hidden" id="${id}"`); return 'data:image/svg+xml;base64,' + Buffer.from(s).toString('base64'); };
const file = f => `data:image/${f.endsWith('png') ? 'png' : 'jpeg'};base64,` + fs.readFileSync(f).toString('base64'), fig = (src, h, text, more = '') => `<figure><img src="${src}" style="height:${h}px;${more}"><figcaption>${text}</figcaption></figure>`;
const zoom = (src, w, h, x, y, k, text) => `<figure><div style="width:${w}px;height:${h}px;overflow:hidden;position:relative;border-radius:6px"><img src="${src}" style="position:absolute;width:${952 * k}px;left:${-x * k + w / 2}px;top:${-y * k + h / 2}px"></div><figcaption>${text}</figcaption></figure>`;
const pose = 'poses/sera_stand.svg', eye = [372, 372], hand = [88, 1745];
const PAGES = {
  steps: () => [1500, `<div class="row">${fig(svg(pose, ['lines', 'details', 'eyes_open']), 1050, 'Lines')}${fig(svg(pose, ['colours']), 1050, 'Flat colour')}${fig(svg(pose, ['colours', 'shadows']), 1050, 'Shadows on top')}${fig(svg(pose, ['colours', 'shadows', 'lines', 'details', 'eyes_open']), 1050, 'Together')}</div>`],
  zoom: () => [1500, `<div class="row">${zoom(svg(pose, ['colours', 'shadows', 'lines', 'details', 'eyes_open']), 460, 460, 476, 330, .9, 'The same file, ×1')}${zoom(svg(pose, ['colours', 'shadows', 'lines', 'details', 'eyes_open']), 460, 460, ...eye, 6, 'Eye, ×7')}${zoom(svg(pose, ['colours', 'shadows', 'lines', 'details', 'eyes_open']), 460, 460, ...hand, 2.2, 'Hand, ×2.5')}</div>`],
  nb3_and_svg: () => [1240, `<div class="row">${fig(file(process.env.NB3), 1500, 'NanoBanana 3, 8K picture')}${fig(svg(pose, ['colours', 'shadows', 'lines', 'details', 'eyes_open']), 1500, 'SVG, 465 shapes')}</div>`],
  poses: () => [1720, `<div class="row low">${['stand', 'turned', 'side', 'back', 'walk_side', 'walk_turned'].map(n => fig(svg(`poses/sera_${n}.svg`), 620, n.replace('_', ', '))).join('')}</div><div class="row low">${[['writing', 480], ['seated', 505], ['laces', 415], ['asleep', 410]].map(([n, h]) => fig(svg(`poses/sera_${n}.svg`), h, n)).join('')}</div>`],
  heads: () => [1560, `<div class="grid">${process.env.HEADS.split(',').map(n => `<img src="${svg(`heads/head_${n}.svg`)}" width="${n ? 250 : 0}">`).join('')}</div>`],
  versions: () => [1500, `<div class="two">${process.env.VERSIONS.split(',').map(v => v.split('=')).map(([f, t]) => `<figure><img src="${file(f)}" style="width:720px"><figcaption>${t}</figcaption></figure>`).join('')}</div>`],
};
(async () => {
  const b = await chromium.launch(); fs.mkdirSync(out, { recursive: true });
  for (const n of only.length ? only : Object.keys(PAGES)) {
    const [w, body] = PAGES[n](), p = await b.newPage({ viewport: { width: w, height: 400 }, deviceScaleFactor: 1.5 });
    await p.setContent(`<style>body{margin:0;padding:26px;background:#eae6dc;font:500 19px/1.3 "DejaVu Sans",sans-serif;color:#2b2f3c;width:max-content;min-width:${w - 52}px}figure{margin:0;text-align:center}figcaption{margin-top:12px}.row{display:flex;gap:34px;justify-content:space-around;margin-bottom:20px}.low{align-items:end}.grid{display:grid;grid-template-columns:repeat(6,250px);gap:6px}.two{display:grid;grid-template-columns:repeat(2,720px);gap:18px}</style>${body}`);
    await p.evaluate(() => Promise.all([...document.images].map(i => i.decode()))); await p.locator('body').screenshot({ path: path.join(out, n + '.jpg'), type: 'jpeg', quality: 90 }); await p.close(); console.log(n);
  }
  await b.close();
})();
