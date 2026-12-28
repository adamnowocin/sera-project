// Draws Sera's head from key drawings made of curves. t = 0 is the key itself, t = 0.4 is 40% of the way to the next key, t = -0.4 to the previous one.
const KEYS = { data: null, list: null };
function loadKeys(meta, b64) {
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  KEYS.data = new Int16Array(u.buffer); KEYS.list = meta.keys;
}
function drawHead(g, key, t = 0) {
  const col = t > 0 ? 2 : 4, k = Math.abs(t), D = KEYS.data, K = KEYS.list[key];
  let o = K.at;
  for (const [color, sizes] of K.layers) {
    g.beginPath();
    for (const n of sizes) {
      for (let j = 0; j < n; j++, o += 6) {
        const x = (D[o] + k * D[o + col]) / 16 + 0.5, y = (D[o + 1] + k * D[o + col + 1]) / 16 + 0.5;
        j ? g.lineTo(x, y) : g.moveTo(x, y);
      }
      g.closePath();
    }
    g.fillStyle = color; g.fill('evenodd');
  }
}
