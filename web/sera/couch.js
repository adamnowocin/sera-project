// The old sofa: the film of Sera taking off her boots and lying down, picture by picture as it was made. Lying down she breathes; sitting up is the way back.
window.Couch = (() => {
  const FPS = 24, SLOW = 14, LYING = { high: 9, chest: [630, 470, 130, 95], belly: [800, 510, 110, 85] };
  const { clamp, smooth } = Figure, page = document.createElement('canvas');
  let root, canvas, g, film, whole, i = 0, onward = 1, left = 0, shown = '', view;

  function step(dt) {
    const end = film.frames.length - 1;
    if (App.still) { i = onward > 0 ? end : 0; return; }
    left -= dt * FPS * (onward > 0 ? 1 : 2.2);
    while (left <= 0) {
      const j = clamp(i + onward, 0, end); if (j === i) { left = 0; break; }
      if (!film.get(j)) { left = 0; break; }
      i = j; left += film.frames[i];
    }
    film.ahead([1, 2, 3, 4, 5].map(n => clamp(i + n * onward, 0, end)));
  }

  function fit() {
    const [w, h] = film.size, s = Math.min(canvas.width / w, canvas.height / h);
    view = [s, 0, 0, s, (canvas.width - w * s) / 2, (canvas.height - h * s) / 2]; shown = '';
  }

  function frame(dt, time, resized) {
    if (resized || !view) fit();
    step(dt);
    const n = film.frames.length, still = onward > 0 ? smooth(n - SLOW, n - SLOW / 2, i) : 0, beat = still && !App.still ? Math.floor(time * 12) : 0, key = `${i}/${beat}`; if (key === shown) return;
    const [x0, y0, x1, y1] = film.box[i], s = view[0], w = Math.ceil((x1 - x0) * s), h = Math.ceil((y1 - y0) * s);
    if (page.width < w || page.height < h) { page.width = Math.max(page.width, w); page.height = Math.max(page.height, h); }
    const c = page.getContext('2d'); c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, page.width, page.height); c.setTransform(s, 0, 0, s, -x0 * s, -y0 * s);
    if (!film.draw(c, i, null, Figure.air(beat / 12, still, LYING))) return;
    g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = film.wall; g.fillRect(0, 0, canvas.width, canvas.height); g.setTransform(...view); g.imageSmoothingQuality = 'high';
    g.drawImage(whole, 0, 0, ...film.size); g.drawImage(page, 0, 0, w, h, x0, y0, w / s, h / s); shown = key;
  }

  function turn(way) { onward = way; left = 0; for (const b of root.querySelectorAll('[data-way]')) b.setAttribute('aria-pressed', +b.dataset.way === way); }

  async function init(section) {
    root = section; canvas = root.querySelector('canvas'); g = canvas.getContext('2d');
    film = await Figure.film('couch'); [whole] = await Promise.all([Figure.picture(film.whole), film.ready([0, 1, 2])]); film.whole = null;
    for (const b of root.querySelectorAll('[data-way]')) b.onclick = () => turn(+b.dataset.way);
    canvas.addEventListener('click', () => turn(-onward));
    turn(1);
  }

  return { init, frame, get state() { return { i, onward, n: film?.frames.length }; } };
})();
