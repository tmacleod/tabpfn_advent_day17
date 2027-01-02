// The ice, the robot and the rules, without any drawing. Needs DATA from rinks.js.
const START = [1.22, .75], ENDS = 6, CALLS = 1, SECONDS = 2, ALARM = 2.2, RADIUS = .022;
const raw = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
const pairs = (s, T) => { const a = new T(raw(s)), o = []; for (let i = 0; i < a.length; i += 2) o.push([a[i] / 1000, a[i + 1] / 1000]); return o; };
const unpacked = {};
function rink(k) {
  if (unpacked[k]) return unpacked[k];
  const r = DATA.rinks[k];
  return unpacked[k] = { k, tilt: r.tilt, mu: Float64Array.from(new Uint16Array(raw(r.mu)), v => v / 1e5), practice: pairs(r.practice, Int16Array), stops: pairs(r.stops, Int16Array), guess: pairs(r.guess, Int16Array), spread: pairs(r.spread, Uint16Array) };
}
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
function friction(R, x, y) {
  const [x0, x1, nx] = DATA.gx, [y0, y1, ny] = DATA.gy, i = clamp((x - x0) / (x1 - x0) * (nx - 1), 0, nx - 1.001), j = clamp((y - y0) / (y1 - y0) * (ny - 1), 0, ny - 1.001);
  const a = i | 0, b = j | 0, u = i - a, v = j - b, F = R.mu, q = a * ny + b;
  return (1 - u) * (1 - v) * F[q] + u * (1 - v) * F[q + ny] + (1 - u) * v * F[q + 1] + u * v * F[q + ny + 1];
}
// How the arm's push leaves the stone: measured once in the real simulator for 11 aims and 23 strengths, and read off between them.
function launch(aim, power) {
  const A = DATA.aims, P = DATA.powers, i = clamp((aim - A[0]) / (A[1] - A[0]), 0, A.length - 1.001), j = clamp((power - P[0]) / (P[1] - P[0]), 0, P.length - 1.001), a = i | 0, b = j | 0, u = i - a, v = j - b;
  return [0, 1, 2, 3].map(c => { const f = (m, n) => DATA.launch[(m * P.length + n) * 4 + c]; return (1 - u) * (1 - v) * f(a, b) + u * (1 - v) * f(a + 1, b) + (1 - u) * v * f(a, b + 1) + u * v * f(a + 1, b + 1); });
}
// A sliding stone: friction against the motion, the slope pulling downhill. Returns where it is every 1/100 s.
function slide(R, aim, power) {
  let [x, y, vx, vy] = launch(aim, power); const dt = .005, g = 9.81, tx = R.tilt[0] * g, ty = R.tilt[1] * g, path = [[...START]], push = 2 * Math.hypot(x - START[0], y - START[1]) / Math.hypot(vx, vy);
  for (let t = .01; t < push; t += .01) { const f = (t / push) ** 2; path.push([START[0] + (x - START[0]) * f, START[1] + (y - START[1]) * f]); }
  for (let n = 0; n < 6000; n++) {
    const m = friction(R, x, y), s = Math.hypot(vx, vy); if (s <= m * g * dt) break;
    const ax = -m * g * vx / s + tx, ay = -m * g * vy / s + ty; x += vx * dt + .5 * ax * dt * dt; y += vy * dt + .5 * ay * dt * dt; vx += ax * dt; vy += ay * dt; if (n % 2) path.push([x, y]);
  }
  path.push([x, y]); return path;
}
// The robot's stones come from the real simulator, which only saved where they stopped. Draw the browser's path, eased onto that exact spot.
function slideTo(R, aim, power, stop) {
  const p = slide(R, aim, power), e = p[p.length - 1], d = dist(START, e) || 1;
  return p.map(q => { const f = Math.min(1, dist(START, q) / d) ** 2; return [q[0] + (stop[0] - e[0]) * f, q[1] + (stop[1] - e[1]) * f]; }).concat([[...stop]]);
}
function random(seed) { let a = seed >>> 0; return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
// Everything about a match is settled by its number, so two people can play the same one.
function plan(number) {
  const r = random(number * 7919 + 17); for (let i = 0; i < 5; i++) r();
  const a = r() * 100 | 0, b = (a + 1 + (r() * 99 | 0)) % 100, change = 2 + (r() * 3 | 0), targets = [];
  for (let k = 0; k < ENDS; k++) { const S = rink(k < change ? a : b).stops; let q; do q = [1.5 + r() * .6, .67 + r() * .16]; while (!S.some(s => dist(s, q) < .03)); targets.push(q); }
  return { number, ice: [a, b], change, targets };
}
// The robot: play the shot TabPFN expects to stop nearest the target. "knows" is the rink whose practice stones it has seen, which may be out of date.
function robotShot(knows, now, target) {
  const K = rink(knows), N = rink(now); let i = 0, best = 9; K.guess.forEach((g, n) => { const d = dist(g, target); if (d < best) { best = d; i = n; } });
  const stop = N.stops[i], guess = K.guess[i], s = K.spread[i], surprise = Math.hypot((stop[0] - guess[0]) / s[0], (stop[1] - guess[1]) / s[1]);
  return { spread: [ALARM * s[0], ALARM * s[1]], aim: DATA.grid[2 * i], power: DATA.grid[2 * i + 1], stop, guess, surprise, alarmed: surprise > ALARM, miss: dist(stop, target) };
}
if (typeof module !== "undefined") module.exports = { START, ENDS, CALLS, SECONDS, rink, dist, slide, slideTo, launch, friction, plan, robotShot, random, clamp };
