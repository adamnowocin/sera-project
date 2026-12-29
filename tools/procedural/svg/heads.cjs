// heads.cjs OUT [NUMBER ...] : the head drawings of the page's tab "Gaze" as SVG files, all of them or the ones named. Layers from the back: pony_tail, collar_back, neck, clothes, chin_shadow, hair_behind, head, eyes, hair_over_eyes, hair_front.
// The clothes are the same in every file, only turned a little with her head. BLINK=1 shuts the eyes.
const { chromium } = require('playwright'), fs = require('fs'), path = require('path'), web = path.join(__dirname, '../../../web/sera');
const [out, ...only] = process.argv.slice(2); fs.mkdirSync(out, { recursive: true });

// A canvas that writes down what is drawn on it. It knows only what drawing.js uses.
function recorder() {
  const num = v => +(+v).toFixed(2), P = window.Path2D = class { constructor(d) { this.d = d || ''; } }; let count = 0;
  P.prototype.moveTo = function (x, y) { this.d += `M${num(x)} ${num(y)}`; }; P.prototype.lineTo = function (x, y) { this.d += `${this.d ? 'L' : 'M'}${num(x)} ${num(y)}`; };
  P.prototype.bezierCurveTo = function (...v) { this.d += 'C' + v.map(num).join(' '); }; P.prototype.closePath = function () { this.d += 'Z'; };
  P.prototype.ellipse = function (x, y, a, b, r) { const c = Math.cos(r) * a, s = Math.sin(r) * a, k = r * 180 / Math.PI; this.d += `M${num(x + c)} ${num(y + s)}A${num(a)} ${num(b)} ${num(k)} 1 1 ${num(x - c)} ${num(y - s)}A${num(a)} ${num(b)} ${num(k)} 1 1 ${num(x + c)} ${num(y + s)}Z`; };
  // The clothes follow her head a little: every point of a path moves on its own.
  const bent = (d, way) => {
    let x = 0, y = 0, out = '', sx = 0, sy = 0;
    for (const [, k, rest] of d.matchAll(/([a-zA-Z])([^a-zA-Z]*)/g)) {
      const v = (rest.match(/-?[\d.]+/g) || []).map(Number), K = k.toUpperCase(), low = k !== K, step = { M: 2, L: 2, C: 6 }[K];
      if (K === 'Z') { out += 'Z'; x = sx; y = sy; continue; }
      if (!step) throw Error(`no way to bend ${k}`);
      for (let i = 0; i < v.length; i += step) {
        const p = []; for (let j = i; j < i + step; j += 2) p.push([v[j] + (low ? x : 0), v[j + 1] + (low ? y : 0)]);
        [x, y] = p[p.length - 1]; if (K === 'M' && !i) { sx = x; sy = y; }
        out += (i ? K === 'M' ? 'L' : K : K) + p.map(q => way(...q).map(Math.round).join(' ')).join(' ');
      }
    }
    return out;
  };
  window.Recorder = class {
    bend(d) { return this.way ? bent(d, this.way) : d; }
    constructor(name) { this.name = name; this.defs = []; this.body = []; this.open = 0; this.stack = []; this.path = new P(); this.fillStyle = this.strokeStyle = '#000'; this.lineWidth = 1; }
    push(attr) { this.body.push(`<g ${attr}>`); this.open++; }
    save() { this.stack.push([this.open, this.fillStyle, this.strokeStyle, this.lineWidth]); this.open = 0; }
    restore() { this.body.push('</g>'.repeat(this.open)); [this.open, this.fillStyle, this.strokeStyle, this.lineWidth] = this.stack.pop(); }
    translate(x, y) { this.push(`transform="translate(${num(x)} ${num(y)})"`); } scale(x, y) { this.push(`transform="scale(${+x.toFixed(4)} ${+y.toFixed(4)})"`); }
    beginPath() { this.path = new P(); }
    clip(p, rule) { const id = `${this.name}c${count++}`; if (typeof p === 'string' || !p) p = this.path; this.defs.push(`<clipPath id="${id}"><path clip-rule="${rule || 'nonzero'}" d="${this.bend(p.d)}"/></clipPath>`); this.push(`clip-path="url(#${id})"`); }
    hold(d, more) { const id = `${this.name}m${count++}`; this.defs.push(`<mask id="${id}" maskUnits="userSpaceOnUse" x="-20000" y="-20000" width="60000" height="60000"><path fill="#fff"${more ? ` stroke="#fff" stroke-width="${more}"` : ''} fill-rule="evenodd" d="${this.bend(d)}"/></mask>`); this.push(`mask="url(#${id})"`); }
    color(c) { return typeof c === 'string' ? c : c.use(this); }
    fill(p, rule) { if (typeof p === 'string' || !p) { rule = p; p = this.path; } this.body.push(`<path fill="${this.color(this.fillStyle)}"${rule ? ` fill-rule="${rule}"` : ''} d="${this.bend(p.d)}"/>`); }
    stroke(p = this.path) { this.body.push(`<path fill="none" stroke="${this.color(this.strokeStyle)}" stroke-width="${num(this.lineWidth)}" d="${this.bend(p.d)}"/>`); }
    createLinearGradient(...at) { const stops = []; let id; return { addColorStop: (o, c) => stops.push(`<stop offset="${o}" stop-color="${c}"/>`), use: g => { if (!id) { id = `${g.name}r${count++}`; g.defs.push(`<linearGradient id="${id}" gradientUnits="userSpaceOnUse" x1="${at[0]}" y1="${at[1]}" x2="${at[2]}" y2="${at[3]}">${stops.join('')}</linearGradient>`); } return `url(#${id})`; } }; }
  };
  for (const k of ['moveTo', 'lineTo', 'bezierCurveTo', 'closePath', 'ellipse']) Recorder.prototype[k] = function (...v) { this.path[k](...v); };
}

const html = src => fs.readFileSync(path.join(web, src), 'utf8'), gaze = html('gaze.js'), read = name => Function(`return ${gaze.match(new RegExp(`${name} = (\\{[^}]*\\}|\\[[^\\]]*\\])`))[1]}`)();
const AIM = read('AIM'), ASIDE = read('ASIDE'), SWAY = read('SWAY'), SIDE = +/SIDE = (\d+)/.exec(gaze)[1];
const soft = k => k * k * (3 - 2 * k), stance = (yaw, pitch) => { const k = Math.min(1, Math.abs(yaw) / SIDE), [up, down, from, to] = ASIDE; return [yaw * (up + (down - up) * soft(Math.max(0, Math.min(1, (pitch - from) / (to - from))))), SWAY[0] * pitch - SWAY[1] * soft(k), SWAY[2] * k * Math.sign(yaw)]; };          // as in frame() of gaze.js
// A mask, not a clip: a clip cuts every shape on its own, and the dark ones below shine through along its edge.
const CUT = 'function cut(g, d, draw, more = 0) {', drawing = html('drawing.js').replace(CUT, `${CUT} if (g.defs) { g.save(); g.hold(d, more); draw(g); return g.restore(); }`);
if (!drawing.includes('g.defs')) throw Error('drawing.js has no cut');

(async () => {
  const b = await chromium.launch(), p = await b.newPage(); p.on('pageerror', e => { console.error(String(e)); process.exitCode = 1; });
  await p.goto('about:blank'); await p.evaluate(recorder);
  await p.addScriptTag({ content: html('data/head.js') }); await p.addScriptTag({ content: `${drawing};window.Drawing=Drawing` });
  const keys = await p.evaluate(async () => { const h = await Drawing.load(HEAD); window.unit = h.unit; return Object.keys(h.drawings); });
  for (const n of only.length ? only : keys) {
    const svg = await p.evaluate(([n, shut, [right, down, turn]]) => {
      const clothes = (g, part, dim) => { const [ox, oy] = Drawing.info('body').step; g.way = (a, b) => { const x = a / unit + ox, y = b / unit + oy, k = (x - 720) / 660, s = (x - 720) / 140, h = (y - 985) / 100, near = Math.max(0, 1 - k * k); return [a + unit * right * near, b + unit * (down * near + turn * s * Math.exp(0.5 - s * s / 2 - h * h))]; }; Drawing.body(g, part, dim); g.way = null; };
      const m = Drawing.info(n), { top, tail, over } = m, all = [], look = { x: 0, y: 0 };
      const layer = (id, draw, [x, y] = [0, 0]) => { const g = new Recorder(`${id[0]}${all.length}`); g.save(); if (x || y) g.translate(x, y); draw(g); g.restore(); if (g.body.join('')) all.push({ id, g }); }, hair = front => g => m.locks.forEach((v, i) => over[i] === front && Drawing.strands(g, v, !i));
      layer('pony_tail', g => Drawing.tail(g, tail ? undefined : n), tail || undefined); layer('collar_back', g => clothes(g, 'back')); layer('neck', g => Drawing.neck(g, n)); layer('clothes', g => clothes(g, 'front'));
      if (m.cut.shade) layer('chin_shadow', g => { g.save(); g.push(`mask="url(#chin)"`); clothes(g, 'front', true); g.restore(); g.defs.push(`<mask id="chin" maskUnits="userSpaceOnUse" x="0" y="0" width="1440" height="1404"><path fill="#fff" transform="translate(0 ${top}) scale(${1 / unit})" fill-rule="evenodd" d="${m.cut.shade}"/></mask>`); });
      layer('hair_behind', hair(0)); layer('head', g => Drawing.paint(g, n)); layer('eyes', g => Drawing.eyes(n).forEach(e => { g.save(); Drawing.eye(g, e, top, look, shut); g.restore(); }));
      layer('hair_over_eyes', g => Drawing.eyes(n).forEach((e, i) => { if (!e.locks) return; g.defs.push(`<clipPath id="over${i}"><path transform="translate(0 ${top}) scale(${1 / unit})" clip-rule="evenodd" d="${e.locks}"/></clipPath>`); g.body.push(`<use href="#head" clip-path="url(#over${i})"/>`); }));
      layer('hair_front', hair(1));
      const svg = `<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" viewBox="0 0 1440 1404" width="1440" height="1404">\n<defs>${all.flatMap(l => l.g.defs).join('')}</defs>\n${all.map(l => `<g id="${l.id}" inkscape:groupmode="layer" inkscape:label="${l.id}">\n${l.g.body.join('\n')}\n</g>`).join('\n')}\n</svg>\n`;
      // What a clip hides completely is left out.
      document.body.innerHTML = svg; const root = document.querySelector('svg'), box = e => e.getBoundingClientRect();
      for (const g of root.querySelectorAll('g[clip-path], g[mask]')) {
        const by = root.querySelector(/#[^)]+/.exec(g.getAttribute('clip-path') || g.getAttribute('mask'))[0]).firstElementChild.cloneNode(); g.append(by); const a = box(by); by.remove();
        for (const e of g.querySelectorAll('path')) { const q = box(e); if (q.right < a.left - 2 || q.left > a.right + 2 || q.bottom < a.top - 2 || q.top > a.bottom + 2) e.remove(); }
      }
      return new XMLSerializer().serializeToString(root).replace(/><g id/g, '>\n<g id');
    }, [n, process.env.BLINK ? 1 : 0, stance(...AIM[n])]);
    fs.writeFileSync(path.join(out, `head_${n}.svg`), svg);
  }
  await b.close(); console.log((only.length ? only : keys).length, 'files');
})();
