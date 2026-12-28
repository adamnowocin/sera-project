// The ways Sera takes in the Drawn room tab, from what she does in one place to what she does in the other: passes.cjs WORK [DATA]
// WORK/ways.json gets `ways` and `join`; with DATA only these and `spots` are changed in DATA/moves.js.
const fs = require('fs'), path = require('path'), WEB = path.join(__dirname, '../../../web/sera');
// Her places, and which way she looks there when she only stands. Home is where whole steps take her on every way that begins or ends there.
const SPOT = { home: [-0.62, 1.82, 0], desk: [-1.475, 1.88, 90], sofa: [0.542, 1.25, 0] };
// The drawings read from the films of these ways (pass.json): their number on the page and the place on the floor where the film has her.
const FILM = require('./pass.json');
// A way is made of rows of walk drawings (m: the mirror image; :160: so many milliseconds; *: she has changed legs, which nobody sees where both are stretched out), of parts of a film: [film, its frames], which stay exactly where the film has them, and of single drawings: [[drawing, x, z], ...].
// In a row the boot she stands on never moves. What is then missing to the place she goes to is made up only where a walking boot comes down: half of it in that drawing, when the other boot leaves the floor, and half in the next one, when this one is only on its heel. At most NUDGE metres in a drawing: a row that needs more has the wrong steps. Nothing is made up while she only turns, with both boots on the floor.
// NEXT: where the walk stands in the drawing next to one of a film, so that the foot she stands on stays where it is.
// join: the step of the scene she leaves at which she sets off, and the step of the other scene at which she joins it.
const NEXT = { hs69: [0.28, 1.545], sd120: [-1.406, 1.7], sd39: [0.452, 0.966], dh39: [-1.682, 1.663] }, STAND = '242', NUDGE = 0.03, SLOW = 160, STEP = 125;
const SIT = ['hs', '69 75 78 84 87'], ROUND = [[257, 0.515, 1.105], [254, 0.52, 1.085]], RISE = ['sd', '9 12 15 18 21 24 27 33 39'], DOWN = ['sd', '120 123 126 132 135 138 141'], UP = ['dh', '6 10 12 15 18 21 24 27 30 33 36 39'];
const PASS = {
  'home-sofa': { parts: ['241m:60 126m:163 127m:144 189m 190m 191m 192m 193m 194m 195m 196m 197m 198m 199m:150', SIT, ROUND], join: [0, 9] },
  'home-desk': { parts: ['1:163 2 3 4 5 6 7 8 9 10 11 12 13 14', DOWN], join: [0, 6] },
  'sofa-desk': { parts: [RISE, '125 126 127 128 59 60 61 62 118 119 10 11 12 38m 39m 40m 41m 42m 13* 14', DOWN], join: [23, 6] },
  'sofa-home': { parts: [RISE, '125 126 127 128 59 60:144 61 62 118 119 221m 222m 223m 224m 225m 226m:150 251:80 247:80 245:80 243:80 242:80'], join: [23, 0] },
  'desk-home': { parts: [UP, '60m 61m 62m 118m 119m 10m 11m 12m 13m 14m:150 257m:80 254m:80 251m:80 247m:80 242:80'], join: [20, 0] },
  'desk-sofa': { parts: [UP, '60m 61m 62m 118m 119m 10m 11m 12m 38 39 40 192m 193m 194m 195m 196m 197m 198m 199m:150', SIT, ROUND], join: [20, 9] },
};

async function passes(p) {
  const n = v => +v.toFixed(4), ways = {}, join = {};
  const filmed = ([film, pick]) => pick.split(' ').map((f, i, all) => { const { k, at: [x, z] } = FILM[`${film}_${f}`]; return [k, 0, x, z, Math.min(SLOW, Math.round(((all[i + 1] ?? +f + 3) - f) * 1000 / 24)), x, z]; });
  const seen = part => Array.isArray(part[0]) ? part.map(([k, x, z]) => [k, 0, x, z, STEP, x, z]) : filmed(part), end = (part, i) => part && NEXT[part[0] + part[1].split(' ').at(i)];
  const walked = (row, from, to) => p.evaluate(([row, from, to, STAND, STEP]) => {
    const list = row.split(' ').map(t => { const [, k, m, other, ms] = t.match(/^(\d+)(m?)(\*?):?(\d*)$/); return { d: Steps.nodes.get(+k + (m ? 1000 : 0)), k: +k, m: m ? 1 : 0, other, ms: +ms || STEP }; });
    const goal = to.next || to.spot, path = from.spot ? list : list.slice(1), first = from.spot ? Steps.nodes.get(+STAND) : list[0].d, walks = d => d && d.p !== null, lands = [];
    path.forEach((e, i) => { const d = i ? path[i - 1].d : first; e.on = e.other ? { ...d, feet: [d.feet[1], d.feet[0]] } : d; if (e.other || !walks(d) || !Steps.lands(d, e.d)) return; lands.push(e.k); e.made = 1; if (walks(e.d) && walks(path[i + 1]?.d)) path[i + 1].made = 1; });
    const parts = path.filter(e => e.made).length;
    const by = [0, 0]; let at, last;
    for (let t = 0; t < 8; t++) {
      let [x, z] = from.next || from.spot; at = [[x, z]];
      for (const e of path) { [x, z] = Steps.follow(e.on, x, z, e.d); if (e.made) { x += by[0]; z += by[1]; } at.push([x, z]); }
      last = [goal[0] - x, goal[1] - z]; by[0] += last[0] / parts; by[1] += last[1] / parts;
    }
    if (from.spot) at.shift();
    return { by, lands, rows: list.map(({ d, k, m, ms }, i) => [k, m, ...at[i], ms, ...Steps.under(d, ...at[i]).slice(0, 2)]) };
  }, [row, from, to, STAND, STEP]);
  for (const [way, { parts, join: at }] of Object.entries(PASS)) {
    const [from, to] = way.split('-'), rows = [];
    for (const [i, part] of parts.entries()) {
      if (typeof part !== 'string') { rows.push(...seen(part)); continue; }
      const r = await walked(part, { next: end(parts[i - 1], -1), spot: i ? null : SPOT[from] }, { next: end(parts[i + 1], 0), spot: SPOT[to] }), each = Math.hypot(...r.by);
      console.log(way, 'boot comes down in', r.lands.join(' '), 'moved', ...r.by.map(n)); if (each > NUDGE) throw Error(`${way}: ${n(each)} m in one drawing is seen as sliding`);
      rows.push(...r.rows);
    }
    ways[way] = rows.map(q => q.map((v, i) => i > 1 && i !== 4 ? n(v) : v)); join[way] = at;
    console.log(way, rows.reduce((s, q) => s + q[4], 0), 'ms', rows.length, 'drawings, joins', ...at);
  }
  return { ways, join, spots: Object.fromEntries(Object.entries(SPOT).map(([k, v]) => [k, v.slice(0, 2)])) };
}
module.exports = { SPOT, passes };

if (require.main === module) (async () => {
  const [, , WORK, DATA] = process.argv, b = await require('playwright').chromium.launch(), p = await b.newPage({ viewport: { width: 900, height: 600 } });
  await p.goto(`file://${path.resolve(WEB)}/index.html#room`); await p.waitForFunction(() => typeof Steps !== 'undefined' && Steps.ring.length, null, { timeout: 40000 });
  const r = await passes(p), into = (file, read, write) => { const t = fs.readFileSync(file, 'utf8'); fs.writeFileSync(file, write({ ...read(t), ...r })); }; await b.close();
  into(`${WORK}/ways.json`, JSON.parse, JSON.stringify);
  if (DATA) into(`${DATA}/moves.js`, t => JSON.parse(t.slice(t.indexOf('{'), t.lastIndexOf('}') + 1)), v => `window.MOVES=${JSON.stringify(v)};\n`);
})();
