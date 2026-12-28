// Shared by the poses and the room: films stored as curves, and eyes that follow a point.
const Figure = (() => {
  const DEG = 180 / Math.PI;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

  async function unpack(b64) {
    const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
    return new Uint8Array(await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  }

  // Whole numbers of any size, small ones in one byte.
  const numbers = (d, o) => () => { let v = 0, s = 0, b; do { b = d[o++]; v |= (b & 127) << s; s += 7; } while (b & 128); return v & 1 ? -(v + 1) / 2 : v / 2; };

  class Film {
    constructor(raw) {
      const cut = raw.indexOf(10);
      Object.assign(this, JSON.parse(new TextDecoder().decode(raw.subarray(0, cut))));
      this.data = raw.subarray(cut + 1); this.points = []; this.sheets = [];
    }

    static async open(b64) { return new Film(await unpack(b64)); }

    read(k) {
      if (this.points[k]) return this.points[k];
      if (this.last?.k === k) return this.last.p;
      const { at, layers } = this.drawings[k], d = this.data;
      let n = 0, i = 0;
      for (const [, sizes] of layers) for (const s of sizes) n += s;
      const p = new Float32Array(n * 2), next = numbers(d, at);
      for (const [, sizes] of layers) for (const s of sizes) for (let j = 0, x = 0, y = 0; j < s; j++) { x += next(); y += next(); p[i++] = x / 8 + 0.5; p[i++] = y / 8 + 0.5; }
      if (this.keep !== false || !k) this.points[k] = p; else this.last = { k, p };
      return p;
    }

    // All gradients of a drawing on one small picture, one colour per cell; a pattern stretches each over its shape.
    tones(k) {
      if (this.sheets[k]) return this.sheets[k];
      if (this.toned?.k === k) return this.toned.r;
      const { tone, layers } = this.drawings[k], W = 512, d = this.data, place = [];
      let x = 0, y = 0, row = 0;
      for (const [c] of layers) if (typeof c !== 'string') { if (x + c[2] > W) { x = 0; y += row; row = 0; } place.push([x, y]); x += c[2]; row = Math.max(row, c[3]); }
      if (!place.length) return null;
      const sheet = document.createElement('canvas'), t = sheet.getContext('2d'); sheet.width = W; sheet.height = y + row;
      const im = t.createImageData(W, sheet.height), out = im.data;
      let o = tone, n = 0;
      for (const [c] of layers) {
        if (typeof c === 'string') continue;
        const [px, py] = place[n++], [, , w, h] = c, size = w * h, v = new Int16Array(size * 3);
        for (let s = 0; s < 3; s++) for (let i = 0; i < size; i++) v[s * size + i] = (d[o++] << 24 >> 24) + (i % w ? v[s * size + i - 1] : i ? v[s * size + i - w] : 0);
        for (let i = 0; i < size; i++) { const g = v[i] & 255, a = ((py + (i / w | 0)) * W + px + i % w) * 4; out[a] = (g + (v[size + i] << 24 >> 24)) * 2; out[a + 1] = g * 2; out[a + 2] = (g + (v[size * 2 + i] << 24 >> 24)) * 2; out[a + 3] = 255; }
      }
      t.putImageData(im, 0, 0);
      const r = { sheet, place };
      if (this.keep !== false || !k) this.sheets[k] = r; else this.toned = { k, r };
      return r;
    }

    draw(q, k, lift) {
      const p = this.read(k), tones = this.tones(k), paint = tones && q.createPattern(tones.sheet, 'no-repeat');
      let i = 0, n = 0;
      for (const [color, sizes] of this.drawings[k].layers) {
        q.beginPath();
        for (const s of sizes) {
          for (let j = 0; j < s; j++, i += 2) { const x = p[i], y = p[i + 1], u = lift ? lift(x, y) : 0; j ? q.lineTo(x, y - u) : q.moveTo(x, y - u); }
          q.closePath();
        }
        if (typeof color === 'string') q.fillStyle = color;
        else { const [x, y, w, h, c] = color, [u, v] = tones.place[n++], up = lift ? lift(x + w * c / 2, y + h * c / 2) : 0; paint.setTransform(new DOMMatrix([c, 0, 0, c, x + 0.5 - c / 2 - u * c, y + 0.5 - c / 2 - v * c - up])); q.fillStyle = paint; }
        q.fill('evenodd');
      }
    }
  }

  const picture = async (b64, type = 'image/webp') => createImageBitmap(new Blob([Uint8Array.from(atob(b64), v => v.charCodeAt(0))], { type }));

  // A film kept as pictures: every drawing is a patch and the place where it lies. Only the drawings that come next are unpacked.
  class Reel {
    constructor(head) { Object.assign(this, head); this.open = new Map(); this.most = 12; }

    // The pictures of a drawing, or null while they are being unpacked.
    get(k) {
      let p = this.open.get(k);
      if (p) { this.open.delete(k); this.open.set(k, p); return p.image ? p : null; }
      p = {}; this.open.set(k, p);
      p.done = Promise.all([this.image, this.rim, this.her].map(list => list?.[k] ? picture(list[k]) : null)).then(([image, rim, her]) => Object.assign(p, { image, rim, her }));
      p.done.catch(err => { console.error(err); this.open.delete(k); });
      for (const [j, old] of this.open) { if (this.open.size <= this.most) break; if (j !== k && old.image) { this.open.delete(j); for (const q of [old.image, old.rim, old.her]) q?.close(); } }
      return null;
    }

    ahead(list) { for (const k of list) this.get(k); }
    ready(list) { this.ahead(list); return Promise.all(list.map(k => this.open.get(k)?.done)); }

    // In the pixels of the film. A patch with a rim lies on a picture of the same place and ends where both are equal; under paints what is seen past her outline.
    draw(q, k, under, air) {
      const p = this.get(k); if (!p) return false;
      const [x0, y0, x1, y1] = this.box[k];
      q.imageSmoothingQuality = 'high'; under?.(q); q.drawImage(p.image, x0, y0, x1 - x0, y1 - y0);
      if (air && p.her) { const [c, x, y] = this.breathe(p, k, air); q.drawImage(c, x, y, c.width / this.scale, c.height / this.scale); }
      if (p.rim) { q.globalCompositeOperation = 'destination-in'; q.drawImage(p.rim, x0, y0, x1 - x0, y1 - y0); q.globalCompositeOperation = 'source-over'; }
      return true;
    }

    // Her chest and belly rise over whatever is behind them; everything else stays where it is.
    breathe(p, k, { chest, belly, at }) {
      const K = this.scale, [x0, y0] = this.box[k], spots = [at.chest, at.belly];
      if (!p.air) {
        const side = (i, s, lo, hi) => clamp(Math.round((Math[s < 0 ? 'min' : 'max'](...spots.map(q => q[i] + s * 2.6 * q[i + 2])) - (i ? y0 : x0)) * K), lo, hi);
        const x = side(0, -1, 0, p.image.width), y = side(1, -1, 0, p.image.height), w = side(0, 1, 0, p.image.width) - x, h = side(1, 1, 0, p.image.height) - y;
        const read = b => { const c = document.createElement('canvas'), g = c.getContext('2d', { willReadFrequently: true }); c.width = w; c.height = h; g.drawImage(b, -x, -y); return g.getImageData(0, 0, w, h).data; };
        const canvas = document.createElement('canvas'); canvas.width = w; canvas.height = h;
        const bell = (i, n, o) => spots.map(q => Float32Array.from({ length: n }, (_, j) => Math.exp(-((((j + 0.5 + o) / K + (i ? y0 : x0) - q[i]) / q[i + 2]) ** 2))));
        p.air = { canvas, x, y, w, h, from: read(p.image), her: read(p.her).filter((_, i) => i % 4 === 3), to: new ImageData(w, h), across: bell(0, w, x), down: bell(1, h, y) };
      }
      const { canvas, x, y, w, h, from, her, to, across: [ax, bx], down: [ay, by] } = p.air, out = to.data;
      for (let j = 0, o = 0; j < h; j++) {
        const c = chest * K * ay[j], b = belly * K * by[j];
        for (let i = 0; i < w; i++, o += 4) {
          const d = c * ax[i] + b * bx[i], n = d | 0, f = d - n, s = Math.min(j + n, h - 2) * w + i, m = (her[s] * (1 - f) + her[s + w] * f) / 255, u = s * 4, v = u + w * 4;
          for (let e = 0; e < 4; e++) { const was = from[o + e]; out[o + e] = was + ((from[u + e] * (1 - f) + from[v + e] * f) - was) * m + 0.5; }
        }
      }
      canvas.getContext('2d').putImageData(to, 0, 0);
      return [canvas, x0 + x / K, y0 + y / K];
    }
  }

  // The irises of one drawing. (tx, ty) is the point looked at, in the pixels of the film; look keeps where each iris was.
  function eyes(g, film, face, at, tx, ty, look, k, shut, rise) {
    const b = face.back, dx = (at[2] || 0) - face.move[0], dy = (at[3] || 0) - face.move[1], tilt = Math.atan2(b[3], b[0]), c = Math.cos(-tilt), s = Math.sin(-tilt);
    const reach = 620 * Math.hypot(b[0], b[3]) / 0.39;
    g.save(); g.translate(dx, dy - rise);
    if (shut) film.draw(g, face.shut); else {
      g.transform(b[0], b[3], b[1], b[4], b[2], b[5]);
      face.eyes.forEach((e, i) => {
        const X = b[0] * e.cx + b[1] * e.cy + b[2] + dx, Y = b[3] * e.cx + b[4] * e.cy + b[5] + dy, ax = Math.atan2(tx - X, reach) * DEG, ay = Math.atan2(ty - Y, reach) * DEG, l = look[i];
        l.x += (clamp((ax * c - ay * s) / 30, -1, 1) - l.x) * k; l.y += (clamp((ax * s + ay * c) / 30, -1, 1) - l.y) * k;
        Drawing.iris(g, e, l, 0);
      });
    }
    g.restore();
  }

  // Where the middle of the face is, in the pixels of the film.
  const middle = (face, at) => { const b = face.back; return [b[0] * 280 + b[1] * 135 + b[2] + (at[2] || 0) - face.move[0], b[3] * 280 + b[4] * 135 + b[5] + (at[3] || 0) - face.move[1]]; };

  // Asleep: in for 1.7 s, out for 2.1 s, a short rest; the belly goes first and the chest follows.
  function sleep(t) { const a = (t % 4.3 + 4.3) % 4.3; return a < 1.7 ? smooth(0, 1.7, a) : 1 - smooth(1.7, 3.8, a); }
  const LYING = { high: 10, chest: [630, 470, 130, 95], belly: [800, 510, 110, 85] };
  const air = (time, w, at) => w && !App.still ? { chest: at.high * w * sleep(time - 0.3), belly: at.high * w * sleep(time), at } : null;
  function asleep(time, w) {
    const a = air(time, w, LYING); if (!a) return null;
    const { chest, belly, at: { chest: [cx, cy, cw, ch], belly: [bx, by, bw, bh] } } = a;
    return (x, y) => chest * Math.exp(-(((x - cx) / cw) ** 2) - ((y - cy) / ch) ** 2) + belly * Math.exp(-(((x - bx) / bw) ** 2) - ((y - by) / bh) ** 2);
  }

  // Written out in full, because the build for the server adds the version of each file here.
  const DATA = { poses: 'data/poses.js', nap: 'data/nap.js', walk: 'data/walk.js', front: 'data/front.js', idle: 'data/idle.js', desk: 'data/desk.js', write: 'data/write.js', sit: 'data/sit.js', lie: 'data/lie.js', couch: 'data/couch.js' };
  const films = {};
  const film = (name, keep = true) => films[name] ||= (async () => {
    await App.script(DATA[name]);
    const key = name.toUpperCase(), raw = window[key]; window[key] = null;
    if (typeof raw !== 'string') return new Reel(raw);
    const f = await Film.open(raw); f.keep = keep;
    for (const k in f.face) for (const e of f.face[k].eyes) e.path = Drawing.polygon(e.open[0]);
    return f;
  })().catch(err => { delete films[name]; throw err; });

  return { clamp, smooth, picture, eyes, middle, air, asleep, film };
})();
