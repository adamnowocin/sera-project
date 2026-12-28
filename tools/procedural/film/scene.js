// Draws a whole shot from the curves made by scene.py: drawing 0 is the empty set, drawing j + 1 is what the figure covers in the j-th drawing of the clip.
const SCENE = { meta: null, data: null };
const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0));
function loadScene(meta, b64, tones) {
  SCENE.meta = meta; SCENE.data = new Int16Array(bytes(b64).buffer); SCENE.tones = bytes(tones);
}
// A soft gradient: a small picture with one colour every 5 pixels, stretched over the shape.
function gradient(g, [x, y, w, h, at]) {
  const c = new OffscreenCanvas(w, h), q = c.getContext('2d'), d = q.createImageData(w, h);
  for (let i = 0; i < w * h; i++) { d.data.set(SCENE.tones.subarray(at + i * 3, at + i * 3 + 3), i * 4); d.data[i * 4 + 3] = 255; }
  q.putImageData(d, 0, 0);
  const p = g.createPattern(c, 'no-repeat');
  p.setTransform(new DOMMatrix([5, 0, 0, 5, x - 2, y - 2]));
  return p;
}
function drawLayers(g, k) {
  g.imageSmoothingQuality = 'high';
  const D = SCENE.data, { at, layers } = SCENE.meta.drawings[k];
  let o = at * 2;
  for (const [color, sizes] of layers) {
    g.beginPath();
    for (const n of sizes) {
      for (let j = 0; j < n; j++, o += 2) j ? g.lineTo(D[o] / 8 + 0.5, D[o + 1] / 8 + 0.5) : g.moveTo(D[o] / 8 + 0.5, D[o + 1] / 8 + 0.5);
      g.closePath();
    }
    g.fillStyle = typeof color === 'string' ? color : gradient(g, color); g.fill('evenodd');
  }
}
function drawScene(g, j, scale = 1) {
  g.setTransform(scale, 0, 0, scale, 0, 0);
  drawLayers(g, 0); drawLayers(g, j + 1);
}
