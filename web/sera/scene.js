// The room alone on the whole screen (room.html), in place of app.js with its tabs.
const App = (() => {
  const base = new URL('.', document.currentScript.src), $ = q => document.querySelector(q);
  const section = $('#drawn'), canvas = $('#drawn canvas'), wait = $('#wait'), help = $('#help'), pointer = { x: 0, y: 0, at: -1e9 };
  let ready = false, last = 0;

  const script = src => new Promise((ok, no) => {
    const s = document.createElement('script');
    s.src = new URL(src, base); s.onload = ok; s.onerror = no;
    document.body.append(s);
  });

  function fit() {
    const r = Math.min(devicePixelRatio || 1, 2), w = Math.round(canvas.clientWidth * r), h = Math.round(canvas.clientHeight * r);
    if (canvas.width === w && canvas.height === h) return false;
    canvas.width = w; canvas.height = h; return true;
  }

  function place(e) {
    const b = canvas.getBoundingClientRect();
    pointer.x = (e.clientX - b.left) * canvas.width / b.width; pointer.y = (e.clientY - b.top) * canvas.height / b.height; pointer.at = performance.now();
  }

  function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.05), resized = fit(); last = now;
    if (ready) Drawn.frame(dt, now / 1000, resized);
    requestAnimationFrame(frame);
  }

  async function start() {
    fit(); requestAnimationFrame(frame);
    try { await Drawn.init(section, pointer); ready = true; wait.hidden = true; if (document.activeElement === document.body) canvas.focus({ preventScroll: true }); }
    catch (err) { console.error(err); wait.textContent = 'The drawings did not load. Please refresh the page.'; }
  }

  const close = () => { help.hidden = true; };
  $('#help button').onclick = () => { close(); canvas.focus({ preventScroll: true }); };
  for (const n of ['pointerdown', 'wheel']) canvas.addEventListener(n, () => { if (ready) close(); }, { passive: true });
  for (const n of ['pointermove', 'pointerdown']) addEventListener(n, place, { passive: true, capture: true });
  addEventListener('pointerdown', () => document.body.classList.remove('tabbing'));
  addEventListener('keydown', e => {
    if (e.key === 'Tab') document.body.classList.add('tabbing');
    if (e.key === 'Escape' || ready && /^(Arrow.+|[-+=0])$/.test(e.key)) close();
  });
  addEventListener('DOMContentLoaded', start);
  return { script, still: matchMedia('(prefers-reduced-motion: reduce)').matches };
})();
