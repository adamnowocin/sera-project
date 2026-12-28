// heads.cjs OUT [NUMBER ...] : the head drawings of the page's tab "Gaze" as SVG files, all of them or the ones named; layers: figure, eyes and the hair that hangs over the eyes. BLINK=1 shuts the eyes.
const { chromium } = require('playwright'), fs = require('fs'), path = require('path'), web = path.join(__dirname, '../../../web/sera');
const [out, ...only] = process.argv.slice(2); fs.mkdirSync(out, { recursive: true });

// A canvas that writes down what is drawn on it. It knows only what drawing.js uses.
function recorder() {
  const num = v => +(+v).toFixed(2), P = window.Path2D = class { constructor(d) { this.d = d || ''; } }; let count = 0;
  P.prototype.moveTo = function (x, y) { this.d += `M${num(x)} ${num(y)}`; }; P.prototype.lineTo = function (x, y) { this.d += `${this.d ? 'L' : 'M'}${num(x)} ${num(y)}`; };
  P.prototype.bezierCurveTo = function (...v) { this.d += 'C' + v.map(num).join(' '); }; P.prototype.closePath = function () { this.d += 'Z'; };
  P.prototype.ellipse = function (x, y, a, b, r) { const c = Math.cos(r) * a, s = Math.sin(r) * a, k = r * 180 / Math.PI; this.d += `M${num(x + c)} ${num(y + s)}A${num(a)} ${num(b)} ${num(k)} 1 1 ${num(x - c)} ${num(y - s)}A${num(a)} ${num(b)} ${num(k)} 1 1 ${num(x + c)} ${num(y + s)}Z`; };
  window.Recorder = class {
    constructor(name) { this.name = name; this.defs = []; this.body = []; this.open = 0; this.stack = []; this.path = new P(); this.fillStyle = this.strokeStyle = '#000'; this.lineWidth = 1; }
    push(attr) { this.body.push(`<g ${attr}>`); this.open++; }
    save() { this.stack.push([this.open, this.fillStyle, this.strokeStyle, this.lineWidth]); this.open = 0; }
    restore() { this.body.push('</g>'.repeat(this.open)); [this.open, this.fillStyle, this.strokeStyle, this.lineWidth] = this.stack.pop(); }
    translate(x, y) { this.push(`transform="translate(${num(x)} ${num(y)})"`); } scale(x, y) { this.push(`transform="scale(${+x.toFixed(4)} ${+y.toFixed(4)})"`); }
    beginPath() { this.path = new P(); }
    clip(p, rule) { const id = `${this.name}c${count++}`; if (typeof p === 'string' || !p) p = this.path; this.defs.push(`<clipPath id="${id}"><path clip-rule="${rule || 'nonzero'}" d="${p.d}"/></clipPath>`); this.push(`clip-path="url(#${id})"`); }
    color(c) { return typeof c === 'string' ? c : c.use(this); }
    fill(p, rule) { if (typeof p === 'string' || !p) { rule = p; p = this.path; } this.body.push(`<path fill="${this.color(this.fillStyle)}"${rule ? ` fill-rule="${rule}"` : ''} d="${p.d}"/>`); }
    stroke(p = this.path) { this.body.push(`<path fill="none" stroke="${this.color(this.strokeStyle)}" stroke-width="${num(this.lineWidth)}" d="${p.d}"/>`); }
    createLinearGradient(...at) { const stops = []; let id; return { addColorStop: (o, c) => stops.push(`<stop offset="${o}" stop-color="${c}"/>`), use: g => { if (!id) { id = `${g.name}r${count++}`; g.defs.push(`<linearGradient id="${id}" gradientUnits="userSpaceOnUse" x1="${at[0]}" y1="${at[1]}" x2="${at[2]}" y2="${at[3]}">${stops.join('')}</linearGradient>`); } return `url(#${id})`; } }; }
  };
  for (const k of ['moveTo', 'lineTo', 'bezierCurveTo', 'closePath', 'ellipse']) Recorder.prototype[k] = function (...v) { this.path[k](...v); };
}

(async () => {
  const b = await chromium.launch(), p = await b.newPage(); p.on('pageerror', e => { console.error(String(e)); process.exitCode = 1; });
  await p.goto('about:blank'); await p.evaluate(recorder);
  const html = src => fs.readFileSync(path.join(web, src), 'utf8');
  await p.addScriptTag({ content: html('data/head.js') }); await p.addScriptTag({ content: html('drawing.js') + ';window.Drawing=Drawing' });
  const keys = await p.evaluate(async () => { const h = await Drawing.load(HEAD); window.unit = h.unit; return Object.keys(h.drawings); });
  for (const n of only.length ? only : keys) {
    const svg = await p.evaluate(([n, shut]) => {
      const layer = (id, body) => `<g id="${id}" inkscape:groupmode="layer" inkscape:label="${id}">\n${body.join('\n')}\n</g>`, look = { x: 0, y: 0 }, { top } = Drawing.info(n);
      const f = new Recorder('f'), e = new Recorder('e'), h = new Recorder('h'); Drawing.paint(f, n);
      for (const eye of Drawing.eyes(n)) { e.save(); Drawing.eye(e, eye, top, look, shut); e.restore(); if (!eye.locks) continue; h.defs.push(`<clipPath id="over${h.defs.length}"><path transform="translate(0 ${top}) scale(${1 / unit})" clip-rule="evenodd" d="${eye.locks}"/></clipPath>`); h.body.push(`<use href="#figure" clip-path="url(#over${h.defs.length - 1})"/>`); }
      return `<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" viewBox="0 0 1440 1404" width="1440" height="1404">\n<defs>${[...f.defs, ...e.defs, ...h.defs].join('')}</defs>\n${layer('figure', f.body)}\n${layer('eyes', e.body)}\n${layer('hair_over_eyes', h.body)}\n</svg>\n`;
    }, [n, process.env.BLINK ? 1 : 0]);
    fs.writeFileSync(path.join(out, `head_${n}.svg`), svg);
  }
  await b.close(); console.log((only.length ? only : keys).length, 'files');
})();
