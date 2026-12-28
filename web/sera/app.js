const App = (() => {
  const views = { gaze: () => Gaze, poses: () => window.Poses, room: () => window.Room, sofa: () => window.Couch, lines: () => window.Lines, drawn: () => window.Drawn };
  const wait = document.getElementById('wait');
  const pointer = { x: 0, y: 0, at: -1e9 };
  const ready = {}, base = new URL('.', document.currentScript.src);
  let current, last = 0;

  const script = src => new Promise((ok, no) => {
    const s = document.createElement('script');
    s.src = new URL(src, base); s.onload = ok; s.onerror = no;
    document.body.append(s);
  });

  function fit(canvas) {
    const r = Math.min(devicePixelRatio || 1, 2);
    const w = Math.round(canvas.clientWidth * r), h = Math.round(canvas.clientHeight * r);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; return true; }
    return false;
  }

  const screen = () => [...document.querySelectorAll(`#${current} canvas:not(.over)`)].find(c => !c.hidden);

  function place(e) {
    if (!current) return;
    const canvas = screen(), b = canvas.getBoundingClientRect();
    pointer.x = (e.clientX - b.left) * canvas.width / b.width;
    pointer.y = (e.clientY - b.top) * canvas.height / b.height;
    pointer.at = performance.now();
  }

  async function open(name) {
    if (!views[name]) name = 'gaze';
    if (current && current !== name && views[current]().leave) views[current]().leave();
    current = name;
    for (const id in views) {
      document.getElementById(id).hidden = id !== name;
      document.getElementById('tab-' + id).setAttribute('aria-selected', id === name);
      document.getElementById('tab-' + id).tabIndex = id === name ? 0 : -1;
    }
    document.getElementById('tab-' + name).scrollIntoView({ block: 'nearest', inline: 'nearest' });
    if (location.hash !== '#' + name) history.replaceState(null, '', '#' + name);
    if (ready[name]) { wait.hidden = ready[name] === 1 ? false : true; return; }
    wait.hidden = false; wait.textContent = 'Drawing Sera';
    ready[name] = 1;
    try {
      await views[name]().init(document.getElementById(name), pointer);
      ready[name] = 2;
      if (current === name) wait.hidden = true;
    } catch (err) {
      console.error(err);
      ready[name] = 0;
      if (current === name) wait.textContent = 'The drawings did not load. Please refresh the page.';
    }
  }

  function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.05); last = now;
    if (ready[current] === 2) {
      views[current]().frame(dt, now / 1000, fit(screen()));
    }
    requestAnimationFrame(frame);
  }

  addEventListener('pointermove', place, { passive: true, capture: true });
  addEventListener('pointerdown', place, { passive: true, capture: true });
  addEventListener('keydown', e => { if (e.key === 'Tab') document.body.classList.add('tabbing'); });
  addEventListener('pointerdown', () => document.body.classList.remove('tabbing'));
  addEventListener('hashchange', () => open(location.hash.slice(1)));
  const tabs = [...document.querySelectorAll('[role=tab]')];
  tabs.forEach((b, i) => {
    b.onclick = e => { open(b.dataset.view); if (e.detail) document.querySelector(`#${b.dataset.view} canvas[tabindex]`)?.focus({ preventScroll: true }); };
    b.onkeydown = e => {
      const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (d) { const t = tabs[(i + d + tabs.length) % tabs.length]; t.focus(); t.click(); }
    };
  });
  addEventListener('DOMContentLoaded', () => { open(location.hash.slice(1) || 'gaze'); requestAnimationFrame(frame); });
  return { script, still: matchMedia('(prefers-reduced-motion: reduce)').matches };
})();
