// Head and shoulders: the irises follow the pointer at once, the head travels after them through the drawings of the clips.
// Between two drawings both are bent towards each other until their lines meet, so the head turns without steps. Her pony tail moves on its own behind the head;
// where it passes behind her neck it is one whole pony tail that slides.
// Her clothes are one drawing for every direction. The head, the neck and the pony tail are laid behind and before them, and the locks beside her face are drawn anew in every picture,
// so nothing that belongs to the head can change what she wears.
const Gaze = (() => {
  // Where the head points in every drawing: degrees to the right and down.
  const AIM = {
    26: [-30, 0], 70: [-8, -21], 71: [-12, -18], 72: [-19, -12], 73: [-23, -7], 401: [-30, -1], 402: [-31, -2], 403: [-31, -4], 404: [-32, -6], 405: [-33, -9], 406: [-33, -11], 407: [-34, -13],
    408: [-35, -16], 409: [-35, -18], 410: [-36, -20], 411: [-36, -22], 412: [-37, -24], 413: [-37, -26], 414: [-38, -28], 415: [-39, -30], 416: [-39, -32], 417: [-39, -34], 418: [-37, -34], 419: [-34, -33],
    420: [-29, -32], 421: [-24, -32], 422: [-20, -31], 423: [-16, -31], 424: [-12, -31], 425: [-9, -30], 426: [-5, -30], 427: [-1, -30], 428: [2, -30], 429: [6, -30], 430: [10, -30], 431: [14, -31],
    432: [17, -31], 433: [21, -31], 434: [24, -32], 435: [27, -32], 436: [30, -33], 437: [33, -34], 438: [36, -34], 439: [36, -32], 440: [35, -30], 441: [35, -27], 442: [34, -23], 443: [34, -20],
    444: [33, -18], 445: [32, -15], 446: [31, -13], 447: [31, -10], 448: [30, -8], 449: [29, -5], 450: [29, -2], 451: [28, 0], 452: [26, 1], 453: [24, 1], 454: [21, 1], 455: [18, 1],
    456: [15, 1], 457: [12, 2], 458: [9, 2], 459: [6, 2], 460: [3, 2], 461: [1, 2], 462: [-2, 2], 463: [-4, 2], 464: [-7, 2], 465: [-10, 2], 466: [-13, 2], 467: [-15, 2],
    468: [-18, 1], 469: [-21, 1], 470: [-24, 1], 471: [-27, 0], 601: [30, 2], 602: [33, 2], 603: [37, 3], 604: [40, 4], 605: [43, 5], 606: [45, 8], 607: [47, 11], 608: [49, 14],
    609: [50, 18], 612: [47, 22], 613: [42, 24], 614: [36, 25], 615: [30, 26], 616: [25, 27], 617: [20, 28], 618: [13, 28], 619: [7, 29], 620: [1, 29], 621: [-4, 28], 622: [-10, 28],
    623: [-17, 27], 624: [-24, 26], 625: [-28, 26], 626: [-31, 25], 627: [-32, 22], 628: [-33, 20], 629: [-33, 16], 630: [-34, 13], 631: [-35, 10], 632: [-36, 6], 642: [-34, 6], 643: [-29, 7],
    644: [-24, 7], 645: [-18, 8], 646: [-12, 9], 647: [-6, 9], 648: [0, 10], 649: [6, 10], 650: [10, 8], 651: [14, 7], 652: [19, 5], 653: [23, 3], 654: [26, 2],
  };
  // What catches her eye when she looks around on her own: degrees to the right and down, and how often.
  const SIGHTS = [[0, 1, 3], [-32, 1, 2], [32, 0, 2], [-16, 0, 1.5], [15, 0, 1.5], [-32, 26, 1], [26, 28, 1], [-4, 30, 1], [-2, -30, 1], [-37, -29, 1], [36, -30, 1]];
  const SIZE = 1440, DEG = 180 / Math.PI, TOP = 720, PUSH = 3000, SPRING = 7.5, BEND_LOW = 380, MEMORY = 260e6, ASIDE = [-0.5, 0.55, -12, 18], SWAY = [0.1, 13, 23], SIDE = 34;
  const VERT = `#version 300 es
    in vec2 at; in vec2 far; uniform float t; uniform vec4 view; uniform vec3 jaw, sway; uniform vec4 seat; uniform vec2 screen, face, lean; uniform float side, turn; uniform vec4 crop; out vec2 uv, rest;
    vec2 drift(vec2 p) { float a = (p.x - 720.) / 660., s = (p.x - 720.) / 140., h = (p.y - 985.) / 100.; return sway.xy * max(0., 1. - a * a) + vec2(0., turn * s * exp(.5 - s * s / 2. - h * h)); }
    void main() {
      vec2 into = mix(seat.xz, seat.yw, smoothstep(650., 790., at.x)); float low = sway.z > 1.5 ? smoothstep(into.x, into.y, at.y) : 0.;
      vec2 p = at + far * t, d = (p - face) / vec2(330., 400.);
      float depth = 1.15 * exp(-dot(d, d)) - .15, held = 1. - smoothstep(830., 1060., p.y);
      vec2 j = (p - jaw.xy) / vec2(125., 62.);
      p += lean * depth * held; p.y += jaw.z * exp(-dot(j, j));
      uv = (at * view.z / side - crop.xy) * crop.zw; rest = (p - drift(p - drift(p))) * view.z / side;
      p += drift(p) * (sway.z > 1.5 ? low : sway.z);
      gl_Position = vec4((p * view.z + view.xy) / screen * vec2(2., -2.) + vec2(-1., 1.), 0., 1.);
    }`;
  const BEND = `#version 300 es
    precision highp float; uniform sampler2D one, two; uniform vec4 pick; uniform float lies; in vec2 uv, rest; out vec4 color;
    void main() { color = texture(one, mix(uv, rest, lies)) * dot(vec4(texture(two, uv).rgb, 1.), pick); }`;
  // The two pictures become one. A gap between two locks closes softly where it gets thinner than a few pixels, with the darkest line beside it: it ends evenly and never in dots. A trace of colour with nothing beside it, from a fold of the mesh, goes.
  const MIX = `#version 300 es
    precision highp float; uniform sampler2D one, two; uniform float t, scale; out vec4 color;
    vec4 both(ivec2 p) {
      vec4 a = texelFetch(one, p, 0), b = texelFetch(two, p, 0), d = abs(a - b);
      float apart = smoothstep(.27, .42, max(max(d.r, d.g), max(d.b, d.a)));
      return mix(a, b, mix(smoothstep(.3, .7, t), smoothstep(.49, .51, t), apart));
    }
    vec4 dark(vec4 a, vec4 b) { return a.r + a.g + a.b < b.r + b.g + b.b ? a : b; }
    void main() {
      ivec2 p = ivec2(gl_FragCoord.xy); color = both(p);
      if (color.a > .98) return;
      int reach = int(ceil(5.5 * scale)) + 1; float gap = 99.; vec4 ink = vec4(0.); ivec2 way[4] = ivec2[4](ivec2(1, 0), ivec2(0, 1), ivec2(1, 1), ivec2(1, -1));
      for (int i = 0; i < 4; i++) {
        if (both(p + way[i] * reach).a < .98 && both(p + way[i] * (reach / 2)).a < .98) continue;
        bool left = false, right = false; vec4 c, d; float wide = 1. - color.a;
        for (int k = 1; k <= reach && !left; k++) { c = both(p + way[i] * k); left = c.a > .98; wide += 1. - c.a; }
        if (!left) continue;
        for (int k = 1; k <= reach && !right; k++) { d = both(p - way[i] * k); right = d.a > .98; wide += 1. - d.a; }
        wide *= length(vec2(way[i]));
        if (right && wide < gap) { gap = wide; ink = dark(c, d); }
      }
      color += ink * (1. - color.a) * (1. - smoothstep(3. * scale, 5.5 * scale, gap));
      if (color.a > 0. && color.a < .3) {
        bool alone = true;
        for (int y = -2; y <= 2 && alone; y++) for (int x = -2; x <= 2 && alone; x++) alone = both(p + ivec2(x, y)).a < .9;
        if (alone) color = vec4(0.);
      }
    }`;
  const ALL = `#version 300 es
    in vec2 at; void main() { gl_Position = vec4(at / 720. - 1., 0., 1.); }`;

  let canvas, g, gl, pointer, grid, loose, collar, edges, nodes, dist, next, bend, mix, mesh, count, ways = [], sheets = [], frames = [];
  let from = 462, to = 0, t = 0, speed = 0, route = [], behind = [], enter = [0, 0], leave = [0, 0], target = 462, held = 0, still = false;
  let view = { s: 1, x: 0, y: 0 }, side = 0, cache = new Map(), room = 8, blink = 9, nextBlink = 2, idle = { x: 0, y: 0, until: 0 }, wayOf = '';
  let seen = 0, voice = { shape: '.', chin: 0, stress: 0 }, nod = 0, chin = 0;
  let roam = false, steady = false, calm = 0, sway = [0, 0], turn = 0, blank, stand, whole, strands = [], roots = [], own = { head: [0, 0], base: [0, 0], eyes: [0, 0], left: 0, dart: 0, glanced: true };
  const look = [{ x: 0, y: 0 }, { x: 0, y: 0 }], lean = { x: 0, y: 0 };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), lerp = (a, b, k) => a + (b - a) * k, soft = k => k * k * (3 - 2 * k), aside = (yaw, pitch) => yaw * lerp(ASIDE[0], ASIDE[1], soft(clamp((pitch - ASIDE[2]) / (ASIDE[3] - ASIDE[2]), 0, 1)));
  const link = (a, b) => edges.get(a + '-' + b), length = (a, b) => link(a, b).far;

  function map(list, neck) {
    edges = new Map(); nodes = Object.keys(AIM).map(Number);
    for (const [i, [a, b, far, [x, y], there, back, ...tail]] of list.entries()) {
      const l = Math.max(far, 14), sides = neck[i];
      edges.set(a + '-' + b, { far: l, go: [x / l, y / l], move: [there, back], tail, sides }); edges.set(b + '-' + a, { far: l, go: [-x / l, -y / l], move: [back, there], tail: [...tail].reverse(), sides: [...sides].reverse() });
    }
    dist = {}; next = {};
    for (const a of nodes) { dist[a] = {}; next[a] = {}; for (const b of nodes) { const e = link(a, b); dist[a][b] = a === b ? 0 : e ? e.far : Infinity; if (e) next[a][b] = b; } }
    for (const k of nodes) for (const a of nodes) for (const b of nodes) if (dist[a][k] + dist[k][b] < dist[a][b]) { dist[a][b] = dist[a][k] + dist[k][b]; next[a][b] = next[a][k]; }
  }

  const path = (a, b) => { const out = []; while (a !== b) out.push(a = next[a][b]); return out; };

  function program(v, f) {
    const p = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const s = gl.createShader(kind); gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(p, s); }
    gl.bindAttribLocation(p, 0, 'at'); gl.bindAttribLocation(p, 1, 'far'); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {};
    for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; u[n] = gl.getUniformLocation(p, n); }
    return { p, u };
  }

  function texture(filter) {
    const x = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, filter);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    return x;
  }

  function setup() {
    bend = program(VERT, BEND); mix = program(ALL, MIX); cache.clear(); frames = []; wayOf = ''; stand = whole = null; strands = []; roots = [];
    blank = texture(gl.NEAREST); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    const at = [], tri = [], n = grid + 1;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) at.push(x * SIZE / grid, y * SIZE / grid);
    for (let y = 0; y < grid; y++) for (let x = 0; x < grid; x++) { const k = y * n + x; tri.push(k, k + 1, k + n, k + 1, k + n + 1, k + n); }
    count = tri.length;
    const points = gl.createBuffer(), order = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, points); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(at), gl.STATIC_DRAW);
    mesh = [0, 1, 2, 3, 4, 5].map(() => {
      const v = gl.createVertexArray(), far = gl.createBuffer(); gl.bindVertexArray(v);
      gl.bindBuffer(gl.ARRAY_BUFFER, points); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, far); gl.bufferData(gl.ARRAY_BUFFER, n * n * 8, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, order); return { v, far };
    });
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(tri), gl.STATIC_DRAW);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  async function init(root, p) {
    canvas = root.querySelector('canvas'); pointer = p;
    await App.script('data/head.js');
    const head = await Drawing.load(window.HEAD);
    delete window.HEAD;
    grid = head.grid; loose = head.loose; map(head.edges, head.neck.ways); collar = head.neck.row;
    gl = canvas.getContext('webgl2', { antialias: false, alpha: true });
    if (gl) {
      setup();
      canvas.addEventListener('webglcontextlost', e => e.preventDefault());
      canvas.addEventListener('webglcontextrestored', () => { setup(); side = 0; });
    } else g = canvas.getContext('2d');
    const wink = () => { if (blink > 1) blink = 0; };
    root.querySelector('[data-act=blink]').onclick = wink;
    const lock = root.querySelector('[data-act=still]');
    lock.onclick = () => { still = !still; lock.setAttribute('aria-pressed', still); };
    const free = root.querySelector('[data-act=roam]'), text = root.querySelector('.bar p').textContent;
    free.onclick = () => { roam = !roam; own.left = 0; free.setAttribute('aria-pressed', roam); Talk.hint(roam ? 'Sera looks around on her own.' : text); };
    const pose = root.querySelector('[data-act=steady]');
    pose.onclick = () => { steady = !steady; pose.setAttribute('aria-pressed', steady); };
    addEventListener('keydown', e => {
      const button = { KeyB: lock, KeyR: free, KeyS: pose }[e.code];
      if (button && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey && !root.hidden) button.click();
    });
    canvas.addEventListener('pointerdown', wink);
    Talk.init(root);
  }

  function fit() {
    view.s = Math.min(canvas.width / 1240, canvas.height / 1446); view.w = canvas.width; view.h = canvas.height;
    view.x = Math.round(canvas.width / 2 - 700 * view.s); view.y = Math.round(canvas.height - (SIZE - 27) * view.s);
    side = Math.ceil(SIZE * view.s); sheets = [0, 1].map(() => page(side, side)); budget();
    for (const d of cache.values()) drop(d);
    cache.clear(); if (stand && gl) for (const k in stand) gl.deleteTexture(stand[k]); if (gl) for (const l of [whole, ...strands, ...roots]) if (l) gl.deleteTexture(l.x); stand = whole = null; strands = []; roots = [];
    if (!gl) return;
    for (const f of frames) { gl.deleteTexture(f.x); gl.deleteFramebuffer(f.f); }
    frames = [0, 1].map(() => {
      const x = texture(gl.NEAREST), f = gl.createFramebuffer(); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, canvas.width, canvas.height);
      gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, x, 0); return { x, f };
    });
  }

  // How many drawings are kept ready.
  function budget() { room = clamp(Math.floor(MEMORY / (side * side * 5.4)), 6, 99); }

  const page = (w, h) => { const c = document.createElement('canvas'); c.width = Math.max(1, w); c.height = Math.max(1, h); return c.getContext('2d'); };
  const wipe = (q, k) => { q.setTransform(1, 0, 0, 1, 0, 0); q.clearRect(0, 0, q.canvas.width, q.canvas.height); q.setTransform(k, 0, 0, k, 0, 0); return q; };
  function drop(d) { if (gl) for (const x of [d.sheet, d.neck.x, d.dusk && d.dusk.x, d.tail]) if (x) gl.deleteTexture(x); }
  function kept(q, old) {
    if (!gl) { const c = page(q.canvas.width, q.canvas.height); c.drawImage(q.canvas, 0, 0); return c.canvas; }
    const x = old || texture(gl.LINEAR); gl.bindTexture(gl.TEXTURE_2D, x); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, q.canvas); return x;
  }

  // Something drawn on a piece of its own, just as large as its box: what it is and where it lies.
  function piece(b, draw, old) {
    const s = view.s, rim = Math.ceil(8 * s) + 1, x = Math.floor(b[0] * s) - rim, y = Math.floor(b[1] * s) - rim, w = Math.ceil(b[2] * s) - x + rim, h = Math.ceil(b[3] * s) - y + rim, q = old ? old.q : page(w, h);
    q.canvas.width = w; q.canvas.height = h; q.setTransform(s, 0, 0, s, -x, -y); draw(q); return { x: kept(q, old && old.x), at: [x, y, w, h], box: b, ...(old !== undefined && { q }) };
  }

  function sheet(n) {
    let d = cache.get(n);
    if (d) { cache.delete(n); cache.set(n, d); return d; }
    const s = view.s, q = wipe(sheets[0], s), { top, tail, box, cut } = Drawing.info(n), pony = tail ? whole ||= piece(Drawing.info('tail').box, u => Drawing.tail(u)) : piece(box.tail, u => Drawing.tail(u, n));
    Drawing.paint(q, n);
    d = { sheet: kept(q), pony, neck: piece(box.neck, u => Drawing.neck(u, n)), dusk: gl && cut.shade && piece(box.shade, u => Drawing.part(u, n, 'shade', '#f00')), tail: tail ? null : pony.x, eyes: Drawing.eyes(n).map(e => {
      const x = Math.floor(e.box[0] * s), y = Math.floor(e.box[1] * s), w = Math.ceil(e.box[2] * s) - x, h = Math.ceil(e.box[3] * s) - y, bare = page(w, h);
      bare.drawImage(q.canvas, -x, -y);
      return { e, top, x, y, w, h, bare: bare.canvas, out: page(w, h), key: '' };
    }) };
    cache.set(n, d);
    for (const [k, v] of cache) { if (cache.size <= room) break; if (k !== from && k !== to && k !== n) { cache.delete(k); drop(v); } }
    return d;
  }

  // Her clothes: what lies behind her neck, what lies before it, and the same in the shadow of her chin.
  function clothes() {
    stand = {}; for (const [k, of] of [['back', 'back'], ['front', 'front'], ['dim', 'front']]) { const c = wipe(sheets[0], view.s); Drawing.body(c, of, k === 'dim'); stand[k] = kept(c); }
  }

  // The locks on either side of her face, on their way from one drawing to the next.
  function locks() {
    const a = Drawing.info(from).locks, b = Drawing.info(to || from).locks, key = [from, to, t].join();
    [0, 1].forEach(i => {
      const old = strands[i] || null; if (old && old.key === key) return;
      const v = a[i].map((x, k) => lerp(x, b[i][k], to ? t : 0)), edges = v.slice(5, 65), [lo, hi] = [Math.min(...edges) - 14, Math.max(...edges) + 14], tall = Math.max(v[1], v[2], v[3]);
      strands[i] = Object.assign(piece([i ? lo : SIZE - hi, v[0] - 12, i ? hi : SIZE - lo, v[0] + tall], q => Drawing.strands(q, v, !i), old), { key });
      roots[i] = piece([i ? lo : SIZE - hi, v[0] - Drawing.ROOT, i ? hi : SIZE - lo, v[0] + 30], q => Drawing.root(q, v, !i), roots[i] || null);
    });
  }

  function eyes(d, shut) {
    d.eyes.forEach((p, i) => {
      const l = look[i], key = [l.x.toFixed(3), l.y.toFixed(3), shut.toFixed(2)].join();
      if (p.key === key) return;
      p.key = key;
      const q = wipe(p.out, 1), place = () => q.setTransform(view.s, 0, 0, view.s, -p.x, -p.y);
      q.drawImage(p.bare, 0, 0); place(); Drawing.eye(q, p.e, p.top, l, shut);
      q.save(); place(); if (Drawing.locks(q, p.e, p.top)) { q.setTransform(1, 0, 0, 1, 0, 0); q.drawImage(p.bare, 0, 0); } q.restore();
      patch(d, p);
    });
  }

  function patch(d, p) {
    if (gl) { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, d.sheet); gl.texSubImage2D(gl.TEXTURE_2D, 0, p.x, p.y, gl.RGBA, gl.UNSIGNED_BYTE, p.out.canvas); }
    else { const c = d.sheet.getContext('2d'); c.clearRect(p.x, p.y, p.w, p.h); c.drawImage(p.out.canvas, p.x, p.y); }
  }

  function mouth(d, n) {
    const m = Talk.mouth(n), key = voice.shape;
    if (!m || (d.said || '.') === key) return;
    d.said = key;
    const s = view.s;
    if (!d.mouth) {
      const x = Math.floor((m.line[0] - 16) * s), y = Math.floor((m.line[1] - 22) * s), w = Math.ceil((m.line[2] + 16) * s) - x, h = Math.ceil((m.lip[3] + 0.5 * m.w) * s) - y, c = document.createElement('canvas'), o = document.createElement('canvas');
      m.at = [x / s, y / s]; c.width = o.width = w; c.height = o.height = h;
      const q = c.getContext('2d'); q.translate(-x, -y); q.scale(s, s); Drawing.paint(q, n);
      d.mouth = { x, y, w, h, base: c, out: o.getContext('2d') };
    }
    const p = d.mouth, q = p.out;
    q.setTransform(1, 0, 0, 1, 0, 0); q.clearRect(0, 0, p.w, p.h); q.drawImage(p.base, 0, 0);
    if (key !== '.') { q.setTransform(s, 0, 0, s, -p.x, -p.y); Drawing.mouth(q, m, Talk.front, Talk.shape(key), p.base, s); }
    patch(d, p);
  }

  function goal(now) {
    if (now - pointer.at < 6000 || App.still) return pointer.at < 0 ? { x: canvas.width / 2, y: canvas.height / 2 } : pointer;
    if (now > idle.until) {
      const spots = [[0.5, 0.45], [0.5, 0.45], [0.12, 0.5], [0.88, 0.45], [0.45, 0.05], [0.2, 0.95], [0.5, 0.98], [0.85, 0.95]], [x, y] = spots[Math.random() * spots.length | 0];
      idle = { x: x * canvas.width, y: y * canvas.height, until: now + 1800 + Math.random() * 2600 };
    }
    return idle;
  }

  // She turns to something, stays on it with small darts of the eyes, and now and then only glances aside.
  function wander(dt) {
    const near = (a, b) => a + Math.random() * (b - a);
    own.left -= dt; own.dart -= dt;
    if (own.left < 0) {
      const [x, y] = own.head;
      if (own.glanced = !own.glanced && Math.random() < 0.45) {
        own.base = [x + near(13, 21) * (Math.abs(x) > 25 ? -Math.sign(x) : Math.random() < 0.5 ? -1 : 1), y + near(-5, 8)]; own.left = near(0.7, 1.5);
      } else {
        const list = SIGHTS.filter(q => Math.hypot(q[0] - x, q[1] - y) > 13);
        let n = Math.random() * list.reduce((s, q) => s + q[2], 0); const to = list.find(q => (n -= q[2]) < 0) || list[0], front = to === SIGHTS[0];
        own.head = own.base = front ? [0, 0] : [to[0] + near(-3, 3), to[1] + near(-2, 2)]; own.left = front ? near(1.6, 3.2) : near(1.8, 4.4);
        if (Math.hypot(to[0] - x, to[1] - y) > 25 && Math.random() < 0.6 && blink > 1) blink = 0;
      }
      own.eyes = own.base; own.dart = near(0.7, 1.6);
    } else if (own.dart < 0) { own.eyes = [own.base[0] + near(-4, 4), own.base[1] + near(-2.5, 2.5)]; own.dart = near(0.6, 1.7); }
  }

  function choose(yaw, pitch, dt) {
    const y = clamp(yaw * 0.9, -39, 39), p = clamp(pitch * 0.85, -30, 29), end = to || from;
    const score = n => Math.hypot(y - AIM[n][0], (p - AIM[n][1]) * 1.05) + 0.012 * dist[end][n];
    let best = target, low = score(target) - 2.5;
    for (const n of nodes) if (Drawing.stops(n) && score(n) < low) { low = score(n); best = n; }
    held = best === target ? 0 : held + dt;
    if (held < 0.04) return;
    held = 0; target = best;
    if (!to) { if (target !== from) { [to, ...route] = path(from, target); t = 0; behind = []; } return; }
    const l = length(from, to), ahead = (1 - t) * l + dist[to][target], back = t * l + dist[from][target] + Math.max(speed, 0) ** 2 / PUSH;
    if (ahead <= back && next[to][target] !== from) { route = path(to, target); return; }
    behind = route; [from, to] = [to, from]; t = 1 - t; speed = -speed; route = path(to, target); [enter, leave] = [leave.map(v => -v), enter.map(v => -v)];
  }

  // The sharper the bend in the way, the slower the head takes it.
  function bendSpeed(a, b, c) {
    const [p, q, r] = [AIM[a], AIM[b], AIM[c]], x = q[0] - p[0], y = q[1] - p[1], u = r[0] - q[0], v = r[1] - q[1], n = Math.hypot(x, y) * Math.hypot(u, v);
    return n < 4 ? TOP : lerp(BEND_LOW, TOP, clamp((x * u + y * v) / n + 0.5, 0, 1));
  }

  // Her head does not turn a corner at a drawing: it leaves every one the way it came, so between two of them it runs in a curve. enter, leave: how far it would stray from the straight line.
  function curve(dt) {
    const e = link(from, to), n = route.length && link(to, route[0]), k = 1 - Math.exp(-dt * 14);
    leave = leave.map((v, i) => v + ((n ? e.far * (n.go[i] - e.go[i]) / 2 : 0) - v) * k);
  }
  function onward(a, b, c) { const e = link(a, b), n = link(b, c); enter = enter.map((_, i) => n.far * (e.go[i] + leave[i] / e.far - n.go[i])); leave = [0, 0]; }
  const bow = i => to ? enter[i] * t * (1 - t) ** 2 - leave[i] * t * t * (1 - t) : 0;

  function travel(dt) {
    if (!to) { speed = 0; enter = [0, 0]; leave = [0, 0]; return; }
    curve(dt);
    let l = length(from, to), rest = (1 - t) * l, a = from, b = to, top = TOP;
    for (const c of route) { top = Math.min(top, Math.sqrt(bendSpeed(a, b, c) ** 2 + 2 * PUSH * rest)); rest += length(b, c); a = b; b = c; }
    speed = clamp(speed + clamp(SPRING * SPRING * rest - 2 * SPRING * speed, -1.6 * PUSH, PUSH) * dt, -TOP, top);
    t += speed * dt / l;
    while (t >= 1 && route.length) { const over = (t - 1) * l; onward(from, to, route[0]); from = to; to = route.shift(); l = length(from, to); t = over / l; behind = []; }
    if (t < 0) {
      if (behind.length) { const over = t * l, e = link(from, to), n = link(behind[0], from); leave = leave.map((_, i) => n.far * (e.go[i] + enter[i] / l - n.go[i])); enter = [0, 0]; route.unshift(to); to = from; from = behind.shift(); l = length(from, to); t = 1 + over / l; }
      else { t = 0; speed = 0; }
    }
    if (!route.length && (t >= 1 || ((1 - t) * l < 0.4 && speed < 12))) { from = to; to = 0; t = 0; speed = 0; }
  }

  // The layers of one picture, from the back to the front: texture, what of it, and how it moves.
  function layers(d, n, other, k) {
    const { box, tail, over, seat } = Drawing.info(n), still = Drawing.info('body').box, next = tail && Drawing.info(other).tail, by = tail ? next ? tail.map((v, i) => lerp(v, next[i], k)) : tail : [0, 0];
    const crop = ({ at: [x, y, w, h] }, [u, v] = [0, 0]) => [(x + u * view.s) / side, (y + v * view.s) / side, side / w, side / h], shift = ([x0, y0, x1, y1], [u, v]) => [x0 + u, y0 + v, x1 + u, y1 + v];
    const hair = front => strands.filter((_, i) => over[i] === front).map(l => ({ x: l.x, crop: crop(l), box: l.box, moves: true, slides: true }));
    return [{ x: d.pony.x, crop: crop(d.pony, by), box: shift(d.pony.box, by), moves: true, own: true, slides: !!next },
      { x: stand.back, box: still.back, follows: 1 }, { x: d.neck.x, crop: crop(d.neck), box: d.neck.box, moves: true, follows: 2, seat }, { x: stand.front, box: still.front, follows: 1 },
      ...(d.dusk ? [{ x: stand.dim, m: d.dusk.x, pick: [1, 0, 0, 0], crop: crop(d.dusk), box: box.shade, moves: true, lies: true }] : []),
      ...roots.map(l => ({ x: l.x, crop: crop(l), box: l.box, moves: true, slides: true })), ...hair(0), { x: d.sheet, box: box.head, moves: true }, ...hair(1)];
  }

  // Only the part of the canvas where a layer can be is drawn.
  function within(b, room) {
    if (!b) return gl.scissor(0, 0, canvas.width, canvas.height);
    const [x0, y0, x1, y1] = b;
    const s = view.s;
    gl.scissor(Math.floor(view.x + (x0 - room) * s), Math.floor(canvas.height - view.y - (y1 + room) * s), Math.ceil((x1 - x0 + 2 * room) * s) + 1, Math.ceil((y1 - y0 + 2 * room) * s) + 1);
  }

  function plain(n, d) {
    const { cut, over, tail } = Drawing.info(n), put = (x, [a, b] = [0, 0], [u, v] = [0, 0]) => { g.setTransform(1, 0, 0, 1, view.x, view.y); g.drawImage(x, a + u * view.s, b + v * view.s); }, hair = front => strands.forEach((l, i) => { if (over[i] === front) put(l.x, l.at); });
    g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, canvas.width, canvas.height);
    put(d.pony.x, d.pony.at, tail || [0, 0]); put(stand.back, [0, 0], sway); put(d.neck.x, d.neck.at); put(stand.front, [0, 0], sway);
    if (cut.shade) { g.save(); g.setTransform(view.s, 0, 0, view.s, view.x, view.y); Drawing.clip(g, n, 'shade'); put(stand.dim, [0, 0], sway); g.restore(); }
    roots.forEach(l => put(l.x, l.at)); hair(0); put(d.sheet); hair(1);
  }

  // The pony tail is bent on a coarser grid than the rest.
  function finer(v) {
    const n = grid + 1, m = grid / loose + 1, out = new Float32Array(n * n * 2);
    for (let y = 0, i = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const a = Math.min(x / loose | 0, m - 2), b = Math.min(y / loose | 0, m - 2), p = x / loose - a, q = y / loose - b, o = (b * m + a) * 2;
      for (let k = o; k < o + 2; k++) out[i++] = lerp(lerp(v[k], v[k + 2], p), lerp(v[k + 2 * m], v[k + 2 * m + 2], p), q);
    }
    return out;
  }

  // Her neck stays in the collar while her face goes a long way: its sides go straight from where they are in one drawing to where they are in the other.
  function upright(far, [x0, x1, y0, y1], sides) {
    const out = new Float32Array(far.length), n = grid + 1, rows = sides.length / 2, step = (v, a, b) => soft(clamp((v - a) / (b - a), 0, 1));
    for (let i = 0; i < n * n; i++) {
      const x = i % n * SIZE / grid, y = Math.floor(i / n) * SIZE / grid, right = step(x, 650, 790), k = clamp(Math.floor(i / n) - collar, 0, rows - 1);
      const own = 1 - step(y, lerp(x0, x1, right), lerp(y0, y1, right));
      out[2 * i] = far[2 * i] * own + lerp(sides[k], sides[k + rows], right) / 10; out[2 * i + 1] = far[2 * i + 1] * own;
    }
    return out;
  }

  function draw(shut) {
    const A = sheet(from), B = to ? sheet(to) : null;
    eyes(A, shut); mouth(A, from); if (B) { eyes(B, shut); mouth(B, to); }
    if (!stand) clothes();
    locks();
    if (!gl) return B && t > 0.5 ? plain(to, B) : plain(from, A);
    const way = from + '-' + to;
    if (B && way !== wayOf) {
      wayOf = way; const e = link(from, to);
      [...e.move, ...e.tail].forEach((at, i) => { gl.bindBuffer(gl.ARRAY_BUFFER, mesh[i].far); gl.bufferSubData(gl.ARRAY_BUFFER, 0, ways[at] ||= i < 2 ? Drawing.shifts(at, grid) : finer(Drawing.shifts(at, grid / loose))); });
      [from, to].forEach((n, i) => { gl.bindBuffer(gl.ARRAY_BUFFER, mesh[4 + i].far); gl.bufferSubData(gl.ARRAY_BUFFER, 0, upright(ways[e.move[i]], Drawing.info(n).seat, e.sides[i])); });
    }
    const a = Drawing.info(from), b = Drawing.info(to || from), { p, u } = bend, p1 = Talk.mouth(from), p2 = Talk.mouth(to || from), rest3 = [0, 0, 0];
    const jaw = p1 ? [lerp(p1.x, p2.x, t), lerp(p1.y, p2.y, t) + 84, chin] : rest3;
    gl.viewport(0, 0, canvas.width, canvas.height); gl.useProgram(p); gl.clearColor(0, 0, 0, 0); gl.uniform1i(u.one, 0); gl.uniform1i(u.two, 1);
    gl.uniform4f(u.view, view.x, view.y, view.s, 0); gl.uniform2f(u.screen, canvas.width, canvas.height); gl.uniform1f(u.side, side);
    gl.uniform2f(u.face, lerp(a.x, b.x, t), lerp(a.y, b.y, t) + 60);
    [[A, B ? t : 0], [B, 1 - t]].forEach(([d, k], i) => {
      if (!d) return;
      gl.bindFramebuffer(gl.FRAMEBUFFER, frames[i].f); gl.clear(gl.COLOR_BUFFER_BIT); gl.enable(gl.BLEND); gl.enable(gl.SCISSOR_TEST);
      for (const l of layers(d, i ? to : from, i ? from : to || from, k)) {
        within(l.box, l.moves ? 110 : 40); gl.bindVertexArray(mesh[l.own ? i + 2 : l.seat ? i + 4 : i].v);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, l.m || blank); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, l.x);
        gl.uniform4fv(u.pick, l.pick || [0, 0, 0, 1]); gl.uniform4fv(u.crop, l.crop || [0, 0, 1, 1]);
        gl.uniform1f(u.lies, l.lies ? 1 : 0); gl.uniform1f(u.t, l.moves && !l.slides ? k : 0); gl.uniform2fv(u.lean, l.moves ? [lean.x + bow(0), lean.y + nod + bow(1)] : [0, 0]); gl.uniform3fv(u.jaw, l.moves ? jaw : rest3); gl.uniform3f(u.sway, ...l.seat ? [sway[0] - aside(...AIM[i ? to : from]), 0] : sway, l.follows || 0); gl.uniform1f(u.turn, l.seat ? 0 : turn); gl.uniform4fv(u.seat, l.seat || [0, 0, 0, 0]);
        gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, 0);
      }
      gl.disable(gl.BLEND); gl.disable(gl.SCISSOR_TEST);
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.clear(gl.COLOR_BUFFER_BIT); gl.useProgram(mix.p); gl.uniform1i(mix.u.one, 0); gl.uniform1i(mix.u.two, 1); gl.uniform1f(mix.u.t, B ? t : 0); gl.uniform1f(mix.u.scale, view.s);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, frames[B ? 1 : 0].x); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, frames[0].x);
    gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, 0);
  }

  function prepare() {
    const lacks = n => !cache.has(n);
    for (const n of route.slice(0, 5)) if (lacks(n)) return sheet(n);
    if (to) return;
    const near = [...nodes].sort((a, b) => dist[from][a] - dist[from][b]).slice(0, room - 1).find(lacks);
    if (near) sheet(near);
  }

  function frame(dt, time, resized) {
    if (resized || view.w !== canvas.width || view.h !== canvas.height || !side) fit();
    let px, py, yaw, pitch;
    if (roam) {
      wander(dt); [yaw, pitch] = own.head;
      px = 700 + 640 * Math.tan(own.eyes[0] / DEG); py = 640 + 700 * Math.tan(own.eyes[1] / DEG);
    } else {
      const aim = goal(time * 1000); px = (aim.x - view.x) / view.s; py = (aim.y - view.y) / view.s;
      yaw = Math.atan2(px - 700, 640) * DEG; pitch = Math.atan2(py - 640, 700) * DEG;
    }
    if (still) speed = 0; else { choose(yaw, pitch, dt); travel(dt); }

    const a = AIM[from], b = AIM[to || from], hy = lerp(a[0], b[0], t), hp = lerp(a[1], b[1], t), ease = r => 1 - Math.exp(-dt * r);
    calm += ((steady ? 0 : 1) - calm) * ease(3); sway = [aside(hy, hp) * calm, (SWAY[0] * hp - SWAY[1] * soft(Math.min(1, Math.abs(hy) / SIDE))) * calm]; turn = SWAY[2] * clamp(hy / SIDE, -1, 1) * calm;
    if (!still) { lean.x += (clamp((yaw - hy) * 0.9, -14, 14) - lean.x) * ease(5); lean.y += (clamp((pitch - hp) * 0.7, -10, 10) - lean.y) * ease(5); }
    const A = Drawing.eyes(from), B = Drawing.eyes(to || from), middle = i => lerp(A[i].cx, B[i].cx, t), between = (middle(0) + middle(1)) / 2;
    look.forEach((l, i) => {         // almost side by side, as in the film: each eye aimed at a cursor this near would squint
      const x = lerp(between, middle(i), 0.3), y = lerp(A[i].cy, B[i].cy, t);
      l.x += (clamp((Math.atan2(px - x, 640) * DEG - hy) / 30, -1, 1) - l.x) * ease(16);
      l.y += (clamp((Math.atan2(py - y, 640) * DEG - hp) / 30, -1, 1) - l.y) * ease(16);
    });

    const m = Talk.mouth(from), m2 = Talk.mouth(to || from), nose = m ? [lerp(m.x, m2.x, t), lerp(m.y, m2.y, t) - 85] : [0, 0];
    voice = Talk.frame(dt, { x: px, y: py, yaw, pitch, nose, roam, moved: pointer.at !== seen, rest: (time * 1000 - pointer.at) / 1000 }); seen = pointer.at;
    nod += (voice.stress * 5 - nod) * ease(9); chin += (voice.chin * 1.3 - chin) * ease(30);

    blink += dt;
    if ((nextBlink -= dt) < 0) { nextBlink = 2 + Math.random() * 4; if (!App.still) blink = 0; }
    const shut = blink < 0.09 ? soft(blink / 0.09) : blink < 0.13 ? 1 : blink < 0.27 ? 1 - soft((blink - 0.13) / 0.14) : 0;
    draw(shut); prepare();
  }

  return { init, frame, leave: Talk.stop, get state() { return { roam, steady, sway, own, from, to, t, speed, route, target, look, lean, view, cached: cache.size, room }; } };
})();
