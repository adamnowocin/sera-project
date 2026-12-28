// Sera's room: a painted picture of a box in perspective. Metres: x to the right, y up, z from the back wall towards the viewer.
const RoomSet = (() => {
  const W = 1920, H = 1080, EYE = 2, BACK = 6.4, F = 1600, HORIZON = 190;
  const scale = z => F / (BACK - z);
  const at = (x, y, z) => { const s = scale(z); return [W / 2 + x * s, HORIZON + (EYE - y) * s]; };
  // The floor point under a point of the picture.
  const ground = (X, Y) => { const s = Math.max((Y - HORIZON) / EYE, F / BACK + 1); return [(X - W / 2) / s, BACK - F / s]; };

  // Where the pictures of the films lie in the room: pixels of the film per pixel of the room, and the corner of the film.
  const FILMS = { sit: [1.9, 695.49, 275], lie: [2.18, 760.38, 362], desk: [2.25, 64.03, 290], write: [2.70703, 64.03, 385] };

  // Things Sera walks around: x0, x1, z0, z1 on the floor.
  const BLOCKS = { sofa: [-0.23, 1.87, 0, 1.0], desk: [-2.6, -1.86, 0.72, 2.08], chair: [-1.75, -1.25, 1.18, 1.62], shelf: [-2.42, -1.28, 0, 0.34], wardrobe: [1.98, 2.6, 0.3, 1.5] };
  const FLOOR = [-2.42, 2.42, 0.2, 2.6];

  // How close the camera comes in each scene, and how Sera breathes: the rows of a standing picture between which her chest rises (above the floor, 700 pixels per metre) and by how much; lying down, the last drawings in which it begins, and where her chest and belly are in the film.
  const VIEW = { desk: [40, 262, 700, 930], write: [40, 340, 660, 910], sit: [870, 250, 1540, 850], lie: [870, 390, 1540, 850] }, ZOOM = 2.1;
  const BREATH = { chest: [-900, -700], rise: 2.4, slow: 14, lying: { high: 6.5, chest: [690, 440, 105, 75], belly: [830, 480, 90, 68] } };
  // The furniture she can use, at a point of the picture.
  const thing = (X, Y) => X > 895 && X < 1506 && Y > 535 && Y < 790 ? 'sofa' : (X < 440 && Y > 530 && Y < 930) || (X > 370 && X < 600 && Y > 490 && Y < 850) ? 'desk' : null;

  let room, bare, chair;
  const piece = async p => ({ ...p, image: await Figure.picture(p.image) });
  async function load() {
    await App.script('data/set.js');
    const s = window.SET; window.SET = null; [room, bare, chair] = await Promise.all([Figure.picture(s.room), piece(s.bare), piece(s.chair)]);
  }

  const paint = g => g.drawImage(room, 0, 0, W, H);
  // Sera walks behind the chair as well, so it is painted once more, over her. Bare is the wall and the floor behind the sofa: they show beside her outline when she sits on it.
  const put = p => g => g.drawImage(p().image, ...p().at, ...p().size), front = put(() => chair), empty = put(() => bare), CHAIR = [360, 470, 620, 870];

  function shade(g, x, z, rx, rz, a) { const [X, Y] = at(x, 0, z), s = scale(z), k = rz * EYE / (BACK - z) / rx; g.save(); g.translate(X, Y); g.scale(rx * s, rx * s * k); const q = g.createRadialGradient(0, 0, 0.2, 0, 0, 1); q.addColorStop(0, `rgba(38,22,14,${a})`); q.addColorStop(1, 'rgba(38,22,14,0)'); g.fillStyle = q; g.beginPath(); g.arc(0, 0, 1, 0, 7); g.fill(); g.restore(); }

  return { W, H, at, ground, scale, FILMS, BLOCKS, FLOOR, VIEW, ZOOM, BREATH, BACK, CHAIR, thing, load, paint, bare: empty, chair: front, shade };
})();
