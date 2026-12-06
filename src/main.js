// Page wiring: device, quality choice, input, frame loop.
import { Fluid, QUALITY_GRIDS } from './fluid.js';
import { Renderer, RENDER_PRESETS } from './render.js';
import { OrbitCamera, v3 } from './camera.js';
import { makeUi } from './ui.js';

const canvas = document.getElementById('c');
const msg = document.getElementById('msg');
const query = new URLSearchParams(location.search);
const fail = (text) => { msg.style.display = 'flex'; msg.textContent = text; throw new Error(text); };

if (!navigator.gpu) {
  // Firefox ships WebGPU switched off on Linux and Android.
  fail(/Firefox/.test(navigator.userAgent)
    ? 'WebGPU is switched off in this Firefox. Open about:config, set dom.webgpu.enabled to true, then reload.'
    : 'This page needs WebGPU. Try a current Chrome, Edge or Safari.');
}
const marks = [['script', Math.round(performance.now())]];
const mark = (name) => marks.push([name, Math.round(performance.now())]);
// What the page did and what happened to it, for the readings: [ms, text],
// the last 8.
const events = [];
const note = (text) => { events.push([performance.now(), text]); if (events.length > 30) events.shift(); };
const adapter = await (window.gpuAdapter || navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }));
if (!adapter) fail('WebGPU is available but no graphics adapter was found.');
// GPU timestamps give the time of a step directly. Without them it is taken
// from the times at which the browser reports submitted work as done.
const canTime = adapter.features.has('timestamp-query') && !query.has('notime');
const device = await adapter.requestDevice({ requiredFeatures: canTime ? ['timestamp-query'] : [] });
device.addEventListener('uncapturederror', (e) => console.error('GPU error:', e.error.message));
// A browser can take the GPU device away (the GPU process restarted, the
// page was in the background, memory ran out). Nothing is drawn after that,
// so the page starts again, when it is next visible. Three losses within a
// minute stop that with a message.
let lost = false;
const onLost = (info) => {
  if (lost || info.reason === 'destroyed') return;
  lost = true;
  const KEY = 'navier-lost', now = Date.now();
  let times = [];
  try { times = JSON.parse(sessionStorage.getItem(KEY) || '[]').filter((t) => now - t < 60e3); } catch { /* storage is off */ }
  if (times.length >= 2) {
    try { sessionStorage.removeItem(KEY); } catch { /* storage is off */ }
    msg.style.display = 'flex'; msg.textContent = 'The browser took the graphics device away three times in a minute. Reload the page to try again.';
    return;
  }
  try { sessionStorage.setItem(KEY, JSON.stringify([...times, now])); } catch { /* storage is off */ }
  if (document.hidden) document.addEventListener('visibilitychange', () => location.reload(), { once: true });
  else location.reload();
};
device.lost.then(onLost);
const gpu = [adapter.info?.vendor, adapter.info?.architecture || adapter.info?.device].filter(Boolean).join(' ') || 'unknown';
const context = canvas.getContext('webgpu');
const format = navigator.gpu.getPreferredCanvasFormat();
context.configure({ device, format, alphaMode: 'opaque' });
mark('device');


// Frame times the browser offers before the first frame is drawn. With no GPU
// work in the way they are one refresh apart.
const early = [];
let started = false;
const collectEarly = (now) => { if (!started) { early.push(now); requestAnimationFrame(collectEarly); } };
requestAnimationFrame(collectEarly);

const BALL = { radius: Number(query.get('r')) || 0.065, density: 500 };
// ?tank=0.9: the length of the tank in metres (0.6 to 1.2, 1.2 without it).
// Width, height and water depth keep their proportions, and so does the
// grid, so a shorter tank has smaller cells.
const TANK = Math.min(1.2, Math.max(0.6, Number(query.get('tank')) || 1.2)), TS = TANK / 1.2;
const ORDER = ['low', 'medium', 'high', 'ultra'];
const cellsOf = (k) => { const g = QUALITY_GRIDS[ORDER[k]]; return g.nx * g.ny * g.nz; };
// A grid and its renderer, with pipelines compiled off the main thread. still:
// it starts as still water with the ball above it. Otherwise its state is
// unset, and it takes over the running grid's state before its first step.
// gentle: the pipelines are compiled one at a time, for a build beside a
// running grid.
const build = async (k, still, gentle = false) => {
  const sim = await Fluid.create(device, { ...QUALITY_GRIDS[ORDER[k]], lx: TANK, depth: 0.36 * TS, autoThinc: true, nBodies: 1, maxRadius: BALL.radius, ...(query.has('fc') ? { fieldCentre: Number(query.get('fc')) } : {}) }, still, gentle);
  if (still) {
    const [lx, , lz] = sim.size;
    sim.setBody(0, { pos: [lx * 0.5, 0.5 * TS, lz * 0.5], radius: BALL.radius, density: BALL.density });
    sim.setControl(0, {});
  }
  return { k, sim, renderer: await Renderer.create(device, format, sim, RENDER_PRESETS[ORDER[k]], gentle) };
};

// Nothing is measured before the first frame. The page starts on the grid it
// ran last time. On a first visit that is 128 x 64 x 64, the smallest grid
// on which splashes and bubbles are resolved. The grid changes only if the
// device cannot hold 45 frames a second on it, or has time to spare for the
// next one. ?q=low|medium|high|ultra fixes the grid, ?hz= the refresh rate,
// and ?n= the steps per frame of the display-paced loop.
const STORE = 'navier2';
let saved = {};
try { saved = JSON.parse(localStorage.getItem(STORE) || '{}'); } catch { /* storage is off */ }
const fixed = ORDER.includes(query.get('q'));
let hz = Number(query.get('hz')) || (saved.hz >= 24 && saved.hz <= 360 ? saved.hz : 60);
let cur = await build(fixed ? ORDER.indexOf(query.get('q')) : (Number.isInteger(saved.k) && saved.k >= 0 && saved.k < ORDER.length && !query.has('fresh') ? saved.k : 2), true);
mark('built ' + ORDER[cur.k]);
let { sim, renderer } = cur;
let stepMs = 0, nSteps = Number(query.get('n')) || 1;
const [LX, LY, LZ] = sim.size;

// The display's refresh rate, from the frame times the browser offers. A
// frame the page was late for spans two refreshes or more, and frames can
// arrive unevenly, so the rate is the mean of the frame times within 30% of
// their median. The mean is needed because Firefox rounds frame times to
// 1 ms. The result is moved to a standard rate if one is within 4%.
// The first reading uses the frames offered while the pipelines were being
// compiled, before anything was drawn, and replaces the rate kept from the
// last visit. It is used only if six in ten of those frames were that evenly
// spaced (headless Chromium offers them in bursts). Later readings use 60 frames each and can
// only raise the rate: Firefox offers frames only as fast as the GPU finishes
// them, so under load a reading can be too low but not too high.
const RATES = [24, 30, 48, 50, 60, 72, 75, 85, 90, 100, 120, 144, 165, 180, 200, 240, 300, 360];
const snapHz = (v) => { const r = RATES.reduce((a, b) => (Math.abs(b - v) < Math.abs(a - v) ? b : a)); return Math.abs(r - v) <= 0.04 * r ? r : Math.round(v); };
let hzKnown = query.has('hz');
if (!query.has('hz')) {
  let t = early, first = true;
  const seen = (now) => {
    t.push(now);
    if (t.length >= 61 || (first && started && t.length >= 7)) {
      const d = t.slice(1).map((v, i) => v - t[i]).sort((a, b) => a - b);
      const mid = d[d.length >> 1], near = d.filter((v) => v > 0.7 * mid && v < 1.3 * mid);
      const v = snapHz(Math.min(360, Math.max(24, 1000 * near.length / near.reduce((a, b) => a + b, 0))));
      const quiet = first && t.length < 61, even = near.length >= 0.6 * d.length;
      if (quiet ? even : v > hz || !(saved.hz > 0 || hzKnown)) hz = v;
      if (!quiet || even) hzKnown = true;
      first = false;
      t = [];
    }
    requestAnimationFrame(seen);
  };
  requestAnimationFrame(seen);
}

const camera = new OrbitCamera();
camera.target = [LX / 2, 0.24 * TS, LZ / 2];
camera.yaw = 0.5; camera.pitch = 0.42; camera.dist = 2.15 * TS;
const lamp = { pos: [LX * 0.62, 1.15 * TS, LZ * 0.35], intensity: 4.5 * TS * TS };

let scale = Number(query.get('scale')) || 1;
const ui = makeUi(canvas, query);
const state = { grab: null, target: [0, 0, 0], time: 0, exposure: 0.32 };

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(2, Math.round(canvas.clientWidth * dpr)), h = Math.max(2, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  renderer.resize(w * scale, h * scale);
}

// On a narrow screen the camera backs away so the tank still fits.
const viewFor = (aspect) => {
  const d = camera.dist;
  camera.dist = d * Math.max(1, 1.1 / aspect);
  const v = camera.view(aspect);
  camera.dist = d;
  return v;
};

// ---- input ------------------------------------------------------------------
const pointers = new Map();
let pinch = 0;
// Orbit: how far the view turns per pixel of drag, about the vertical axis
// and about the horizontal one. A turn moves each point of the tank across
// the screen in proportion to how far it is in front of the axis and how
// near it is to the camera. The rate is the one at which the point that
// moves fastest, of those in view, keeps pace with the pointer, so nothing
// on the tank outruns the finger that turns it. (A fixed 0.006 rad per pixel
// moved the near corner 2.8 times as fast as the pointer on a window 1000
// pixels tall.) It is taken when the drag starts and kept for that drag.
const orbitRates = () => {
  const r = canvas.getBoundingClientRect();
  const view = viewFor(r.width / r.height);
  const t = Math.tan(view.fovY / 2), f = r.height / (2 * t);
  const N = 8, best = [0, 0], any = [0, 0];
  for (let i = 0; i <= N; i++) for (let j = 0; j <= N; j++) for (let k = 0; k <= N; k++) {
    if (i % N && j % N && k % N) continue;   // inside the tank
    const p = [(LX * i) / N, (LY * j) / N, (LZ * k) / N];
    const q = v3.sub(p, view.camPos), z = v3.dot(q, view.fwd);
    if (z <= view.near) continue;
    const o = v3.sub(p, camera.target);
    const lever = [-(o[0] * view.fwd[0] + o[2] * view.fwd[2]) / z, -v3.dot(o, view.fwd) / z];
    const seen = Math.abs(v3.dot(q, view.right)) <= z * t * view.aspect && Math.abs(v3.dot(q, view.up)) <= z * t;
    for (let a = 0; a < 2; a++) { any[a] = Math.max(any[a], lever[a]); if (seen) best[a] = Math.max(best[a], lever[a]); }
  }
  return best.map((b, a) => 1 / (f * (b || any[a])));
};
const rayAt = (e) => {
  const r = canvas.getBoundingClientRect();
  const view = viewFor(r.width / r.height);
  return { view, ray: camera.ray(view, ((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2) };
};
const hitSphere = (ray, c, rad) => {
  const oc = v3.sub(ray.origin, c), b = v3.dot(oc, ray.dir), h = b * b - v3.dot(oc, oc) + rad * rad;
  return h < 0 ? -1 : -b - Math.sqrt(h);
};
const onPlane = (ray, point, normal) => {
  const t = v3.dot(v3.sub(point, ray.origin), normal) / v3.dot(ray.dir, normal);
  return v3.add(ray.origin, v3.scale(ray.dir, t));
};
const ballPos = () => Array.from(sim.bodies.subarray(0, 3));
const clampBall = (p) => {
  const m = BALL.radius + sim.grid.dx;
  return [Math.min(LX - m, Math.max(m, p[0])), Math.min(LY - m, Math.max(m, p[1])), Math.min(LZ - m, Math.max(m, p[2]))];
};
const clampLamp = (p) => [Math.min(LX + 0.7, Math.max(-0.7, p[0])), Math.min(1.6, Math.max(LY + 0.1, p[1])), Math.min(LZ + 0.8, Math.max(-0.8, p[2]))];

canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size > 1) { state.grab = null; sim.setControl(0, {}); pinch = 0; return; }
  const { view, ray } = rayAt(e);
  const tb = hitSphere(ray, ballPos(), BALL.radius * 1.5);
  const tl = hitSphere(ray, lamp.pos, 0.09);
  if (tl > 0 && (tb < 0 || tl < tb)) state.grab = { kind: 'lamp', point: lamp.pos.slice(), normal: view.fwd };
  else if (tb > 0) {
    state.grab = { kind: 'ball', point: ballPos(), normal: view.fwd };
    state.target = ballPos();
    sim.setControl(0, { target: state.target, grab: 1 });
  } else state.grab = { kind: 'orbit', rates: orbitRates() };
});
canvas.addEventListener('pointermove', (e) => {
  const prev = pointers.get(e.pointerId);
  if (!prev) return;
  const dx = e.clientX - prev.x, dy = e.clientY - prev.y;
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y);
    if (pinch) camera.dist = Math.min(4, Math.max(0.9, camera.dist * pinch / d));
    pinch = d;
    return;
  }
  const gr = state.grab;
  if (!gr) return;
  if (gr.kind === 'orbit') {
    camera.yaw -= dx * gr.rates[0];
    camera.pitch = Math.min(1.45, Math.max(0.04, camera.pitch + dy * gr.rates[1]));
  } else {
    const { ray } = rayAt(e);
    const p = onPlane(ray, gr.point, gr.normal);
    if (gr.kind === 'lamp') lamp.pos = clampLamp(p);
    else { state.target = clampBall(p); sim.setControl(0, { target: state.target, grab: 1 }); }
  }
});
const release = (e) => {
  pointers.delete(e.pointerId); pinch = 0;
  if (state.grab?.kind === 'ball') sim.setControl(0, {});
  state.grab = null;
};
canvas.addEventListener('pointerup', release);
canvas.addEventListener('pointercancel', release);
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  camera.dist = Math.min(4, Math.max(0.9, camera.dist * Math.exp(e.deltaY * 0.001)));
}, { passive: false });

// ---- frame ------------------------------------------------------------------
// GPU time of the simulation pass and of the drawing, read back from five
// timestamps. Four readings can be in flight, so that every frame is timed
// and the spacing between the ends of consecutive frames is known.
const makeTimer = () => canTime && {
  set: device.createQuerySet({ type: 'timestamp', count: 5 }),
  resolved: device.createBuffer({ size: 40, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
  out: device.createBuffer({ size: 40, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
  busy: false,
};
const timers = [makeTimer(), makeTimer(), makeTimer(), makeTimer()], timer = timers[0], trialTimer = makeTimer();
let frameNo = 0;
// Resolve the timestamps of t in the encoder. then(times in ms, start, end)
// runs when they are back: [simulation pass, drawing, the part of the drawing
// that is done per pixel], and the GPU's clock at the start of the simulation
// pass and at the end of the drawing, in ms.
const readTimer = (encoder, t, then) => {
  encoder.resolveQuerySet(t.set, 0, 5, t.resolved, 0);
  encoder.copyBufferToBuffer(t.resolved, 0, t.out, 0, 40);
  t.busy = true;
  // The buffer is mapped after the encoder has been submitted.
  queueMicrotask(() => t.out.mapAsync(GPUMapMode.READ).then(() => {
    const v = new BigInt64Array(t.out.getMappedRange().slice(0));
    t.out.unmap(); t.busy = false;
    then([Number(v[1] - v[0]) / 1e6, Number(v[3] - v[2]) / 1e6, Number(v[3] - v[4]) / 1e6], Number(v[0]) / 1e6, Number(v[3]) / 1e6);
  }));
};
const stepTiming = (t) => ({ timestampWrites: { querySet: t.set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
// Without GPU timestamps: how long the GPU had a frame, from the times at
// which the browser reports submitted work as done. The GPU has a frame from
// the time it is sent, or from the end of the frame before it if that is
// later.
let doneAt = 0;
// steps: simulation steps to take before drawing. served(ms), if given,
// gets the time the GPU had the frame.
function frame(steps = nSteps, served = null) {
  resize();
  const encoder = device.createCommandEncoder();
  const tm = timer && timers.find((t) => !t.busy);
  const at = cur, timed = !!tm, no = ++frameNo;
  if (steps > 0) {
    state.time += steps * sim.opts.dt;
    sim.step(encoder, steps, timed ? stepTiming(tm) : undefined);
    const trial = ctl.trial;
    if (trial && !trialTimer.busy) {
      // The candidate grid takes the running state once and then steps beside
      // the running grid, timed.
      if (!trial.started) { trial.next.sim.adopt(encoder, sim); trial.started = true; }
      trial.next.sim.setDt(sim.opts.dt);
      trial.next.sim.step(encoder, 1, stepTiming(trialTimer));
      readTimer(encoder, trialTimer, ([ms]) => { if (ctl.trial === trial) tried(ms); });
    }
  }
  const view = viewFor(canvas.width / canvas.height);
  renderer.draw(encoder, view, lamp, context.getCurrentTexture().createView(), canvas.width, canvas.height, state.time, state.exposure, timed ? { querySet: tm.set, first: 2, last: 3, scene: 4 } : null, ui.cut(sim));
  if (timed) {
    const drawn = scale, sent = performance.now();
    readTimer(encoder, tm, ([step, draw, pixels], start, end) => {
      if (steps > 0 && end > start) {
        // How long after the frame was sent the GPU finished it. The GPU's
        // clock has its own zero: it is taken from the frame that started
        // soonest after it was sent, among the last 240.
        ctl.zeros.push(start - sent); if (ctl.zeros.length > 240) ctl.zeros.shift();
        ctl.tooks.push(end - sent - Math.min(...ctl.zeros)); if (ctl.tooks.length > 240) ctl.tooks.shift();
        // The GPU's time from the start of the frame's steps to the end of
        // its drawing, with whatever else the GPU did in between.
        ctl.works.push(end - start); if (ctl.works.length > 240) ctl.works.shift();
        // The time between the ends of this frame and the one before it.
        if (ctl.ended && ctl.ended[0] === no - 1 && end > ctl.ended[1]) { ctl.gaps.push(end - ctl.ended[1]); if (ctl.gaps.length > 240) ctl.gaps.shift(); }
        if (!ctl.ended || no > ctl.ended[0]) ctl.ended = [no, end];
      }
      if (at !== cur) return;
      // The drawing: a part that does not depend on the resolution (the
      // passes over the grid and the floor light) and a part per pixel.
      // drawFull is the time of both at full resolution.
      if (draw > 0 && draw < 1000 && pixels > 0 && pixels <= draw) {
        ctl.draws.push([draw - pixels, pixels / (drawn * drawn)]); if (ctl.draws.length > 5) ctl.draws.shift();
        ctl.drawFixed = median(ctl.draws.map((d) => d[0])); ctl.drawPixels = median(ctl.draws.map((d) => d[1]));
        ctl.drawFull = ctl.drawFixed + ctl.drawPixels;
      }
      if (steps > 0) reading(step / steps);
    });
  }
  // The readings of the ball and the fastest face go in the same encoder: a
  // frame is one command buffer.
  sim.readBodies(encoder);
  device.queue.submit([encoder.finish()]);
  if (served) {
    const sent = performance.now();
    device.queue.onSubmittedWorkDone().then(() => { const done = performance.now(); served(done - Math.max(sent, doneAt)); doneAt = done; });
  }
}

// ---- grid choice ------------------------------------------------------------
// The page keeps its grid unless it has to leave it. All decisions use the GPU
// time of the page's own steps and drawing, read from timestamps while it
// runs. Readings from the first SETTLE_MS on a grid are not used: pipelines
// are being used for the first time.
//
// A GPU that is not kept busy lowers its clocks, and a step then takes longer
// (a Radeon 760M: memory clock 1600 instead of 2800 MHz, steps 1.5 times
// longer, and 2.2 to 2.9 s of load to get back). DOWN_MS allows 5 s for that.
//
//   frame rate, display-paced loop: a frame is drawn every m-th refresh, with
//       m the smallest number for which the steps of a frame fit in 80% of
//       it, up to the m that still gives 45 frames a second. So a 120 Hz
//       display shows a grid that needs 9 ms per step at 60 frames a second.
//       m goes down again when steps and drawing at full resolution fit in
//       75% of the shorter frame.
//   down: the loop is slower than 45 frames a second with the drawing
//       resolution at its lowest, for 2 s, after DOWN_MS on the grid. At once
//       if a step alone takes 1.5 times the longest frame allowed. That grid
//       is then not taken again for a day.
//   up, free loop: the predicted step of the next grid fits in 55% of a
//       refresh: the median of the last five readings times the ratio between
//       the two grids (the last one measured with 10% added, or before any
//       measurement the growth in cells to the power 0.64). The next grid is
//       built beside the running one, takes the running state and steps it,
//       timed. If its step fits, the water moves to it.
//   up, display-paced loop: after DOWN_MS at full resolution on every refresh
//       without missing any, if the step time times the growth in cells fits
//       in 55% of a refresh.
//
// Without GPU timestamps the step time comes from the free loop itself (see
// probe below) and the display-paced loop only raises m and goes down. The
// grid, the refresh rate and the measured ratios are kept for the next visit.
const SETTLE_MS = 250, DOWN_MS = 5000, DAY_MS = 86400e3, FLOOR_FPS = 45, MIN_SCALE = 0.35;
const ctl = {
  samples: [], draws: [], drawFull: 0, drawFixed: 0, drawPixels: 0, since: performance.now(), busy: false, next: null, trial: null, from: null, changes: 0, capped: true, late: false,
  m: 1, wantM: 0, slow: false, zeros: [], tooks: [], works: [], gaps: [], ended: null, why: [], stalls: [],
  ratio: Array.isArray(saved.ratio) ? saved.ratio.slice(0, ORDER.length - 1) : [],
  best: saved.best && typeof saved.best === 'object' ? saved.best : {},   // grid -> [step ms, when]
};
const NEED = timer ? 5 : 3;
// Resolves when the GPU has finished the next frame the loop sends.
ctl.waiters = [];
const afterFrame = () => new Promise((resolve) => ctl.waiters.push(resolve));
const GROW = (a, b) => (cellsOf(b) / cellsOf(a)) ** 0.64;
const mMax = () => Math.max(1, Math.floor(hz / FLOOR_FPS));
// The longest step the page takes. Below that many steps a second simulated
// time runs slower than the clock.
const LONGEST = 1 / 50;
const nMinAt = (m) => Math.max(1, Math.ceil(m / (hz * LONGEST)));   // steps a frame that keep the step at LONGEST or shorter
const nMin = () => nMinAt(ctl.m);
const budget = () => 0.55 * 1000 / hz;
const median = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1];
const bestOf = (k) => { const b = ctl.best[k]; return b && Date.now() - b[1] < DAY_MS ? b : null; };
const remember = () => {
  saved = { k: cur.k, hz, ratio: ctl.ratio, best: ctl.best };
  try { localStorage.setItem(STORE, JSON.stringify(saved)); } catch { /* storage is off */ }
};
function reading(ms) {
  const now = performance.now();
  if (!(ms > 0) || now - ctl.since < SETTLE_MS) return;
  ctl.samples.push([now, ms]);
  while (now - ctl.samples[0][0] > DOWN_MS && ctl.samples.length > NEED) ctl.samples.shift();
  if (ctl.samples.length < NEED) return;
  stepMs = median(ctl.samples.slice(-NEED).map((v) => v[1]));
  if (fixed || ctl.busy || !hzKnown) return;
  const k = cur.k, interval = 1000 / hz, fits = (ms) => ms <= budget();
  if (ctl.from) {
    ctl.ratio[Math.min(k, ctl.from.k)] = k > ctl.from.k ? stepMs / ctl.from.ms : ctl.from.ms / stepMs;
    ctl.from = null;
  }
  const dwelt = now - ctl.since > DOWN_MS;
  // A step alone takes 1.5 times the longest frame allowed: this grid cannot
  // hold the lowest frame rate even with the GPU's clocks up.
  const longest = mMax() * interval;
  if (k > 0 && nMinAt(mMax()) * stepMs > 1.5 * longest) {
    let j = k - 1;
    while (j > 0 && stepMs / GROW(j, k) > 0.8 * longest) j--;
    ctl.best[k] = [1e6, Date.now()];
    change(j, `a step takes ${stepMs.toFixed(0)} ms`); return;
  }
  if (ctl.capped) {
    let m = 1;
    while (m < mMax() && nMinAt(m) * stepMs + ctl.drawFixed + ctl.drawPixels * MIN_SCALE * MIN_SCALE > 0.8 * m * interval) m++;
    if (m < ctl.m && !(ctl.drawFull > 0 && nMinAt(ctl.m - 1) * stepMs + ctl.drawFull <= 0.75 * (ctl.m - 1) * interval)) m = ctl.m;
    else if (m < ctl.m) m = ctl.m - 1;
    if (m !== ctl.m) { ctl.wantM = m; return; }
  }
  if (k < ORDER.length - 1 && !bestOf(k + 1)) {
    let go;
    // The display-paced loop goes by the slowest step of the last DOWN_MS,
    // which is the step of a drag if there was one.
    const slowest = Math.max(stepMs, ...ctl.samples.map((v) => v[1]));
    if (ctl.capped) go = dwelt && ctl.m === 1 && !ctl.late && fits(slowest * cellsOf(k + 1) / cellsOf(k));
    else go = fits(stepMs * (ctl.ratio[k] ? 1.1 * ctl.ratio[k] : GROW(k, k + 1)));
    if (go) { change(k + 1, `a step takes ${stepMs.toFixed(1)} ms`); return; }
  }
  if (saved.k !== k || saved.hz !== hz) remember();
}
// Build grid j beside the running one. A larger grid is timed first where
// the GPU has timestamps. The loop moves the state over at the start of a
// frame.
async function change(j, why = 'asked') {
  ctl.busy = true;
  mark('wanted ' + ORDER[j]);
  note(`${QUALITY_GRIDS[ORDER[cur.k]].nx} to ${QUALITY_GRIDS[ORDER[j]].nx} cells: ${why}`);
  const from = cur, t0 = performance.now();
  // A frame is drawn between two pipelines: a browser that compiles in the
  // process that runs the frames (Safari) then holds up one frame per
  // pipeline and not all of them in a row.
  const next = await build(j, false, afterFrame);
  await next.sim.prepareAdopt(from.sim);
  mark('built ' + ORDER[j]);
  const made = [...next.sim.built, ...next.renderer.built].sort((a, b) => b[1] - a[1]);
  note(`${QUALITY_GRIDS[ORDER[j]].nx} cells built in ${((performance.now() - t0) / 1000).toFixed(1)} s: ${made.length} shaders, the slowest ${made[0][0]} ${made[0][1].toFixed(0)} ms, ${made.filter((v) => v[1] >= 100).length} of 100 ms or more`);
  if (timer && !ctl.capped && j > from.k) ctl.trial = { next, samples: [], started: false }; else ctl.next = next;
}
function tried(ms) {
  const trial = ctl.trial;
  // The first reading includes the first use of the pipelines.
  if (trial.samples.push(ms) < 6) return;
  const t = median(trial.samples.slice(1));
  ctl.trial = null;
  ctl.ratio[cur.k] = t / stepMs;
  if (t > budget()) note(`${QUALITY_GRIDS[ORDER[trial.next.k]].nx} cells not taken: a step takes ${t.toFixed(1)} ms`);
  mark(`tried ${ORDER[trial.next.k]} ${t.toFixed(2)}`);
  if (t <= budget()) { ctl.next = trial.next; return; }
  ctl.best[trial.next.k] = [t, Date.now()];
  trial.next.sim.destroy(); trial.next.renderer.destroy();
  ctl.busy = false; ctl.changes++;
  remember();
}
function swap() {
  const next = ctl.next, old = cur;
  ctl.next = null;
  const encoder = device.createCommandEncoder();
  next.sim.adopt(encoder, old.sim);
  device.queue.submit([encoder.finish()]);
  ctl.from = ctl.capped || (timer && next.k > old.k) ? null : { k: old.k, ms: stepMs };
  ctl.samples = []; ctl.since = performance.now(); ctl.changes++;
  if (next.k < old.k) { ctl.fullScale = true; ctl.wantM = 1; }
  ctl.draws = []; ctl.drawFull = ctl.drawFixed = ctl.drawPixels = 0; ctl.tooks.length = ctl.works.length = ctl.gaps.length = 0;
  cur = next; sim = next.sim; renderer = next.renderer;
  // Frames already submitted still use the old grid.
  setTimeout(() => { old.sim.destroy(); old.renderer.destroy(); ctl.busy = false; }, 1000);
}

const app = {
  device, camera, lamp, state, frame, viewFor, ctl, marks, events, change, ui, onLost, timed: !!canTime, setScale: (v) => { scale = v; },
  get sim() { return sim; }, get renderer() { return renderer; }, get quality() { return ORDER[cur.k]; },
  get hz() { return hz; }, get nSteps() { return nSteps; }, get stepMs() { return stepMs; },
};
window.app = app;

// The loop is paced by the display: one frame every m-th refresh, with as
// many steps as fit, up to a step of 1/120 s. The step length is the measured
// time between frames, so simulated time is real time.
// ?free runs the loop free of the display instead: one step and one drawing,
// again as soon as the browser reports the GPU has finished them. That shows
// the throughput of a grid as a frame rate above the refresh rate. It needs a
// browser that reports finished work promptly (Chromium does, Firefox reports
// on a 100 ms timer).
if (!query.has('manual')) {
  let last = performance.now(), ema = 1000 / hz, shown = 0, ceiling = 1, ceilingUntil = 0, lastProbe = 0, lastDrop = 0, frames = 0, changes = 0, hold = 0, slowFor = 0;
  const fixedScale = query.has('scale'), fixedSteps = query.has('n');
  const REASONS = { fit: 'what the GPU has time for', over: 'the GPU needs more than a frame', uneven: 'uneven frames', dropped: 'dropped frames', slow: 'the loop is behind', up: 'the GPU has time to spare' };
  const isCapped = () => !query.has('free');
  // Step time without GPU timestamps, in the free loop: the loop takes two
  // steps of half the length per frame for 12 frames, and the step time is
  // how much longer a loop then takes than in the 16 frames before. The first
  // 4 frames of each stretch are left out, because two frames are in flight.
  // Three such readings follow a change of grid. After that it is repeated
  // every 10 s, and at once when the loop falls behind the display.
  const probe = { phase: 0, n: 0, a: 0, b: 0, left: 3, at: 0 };
  const probeSteps = (now, ms) => {
    if (timer || fixed) return 1;
    if (probe.phase === 0) {
      if (ema > 1.1 * 1000 / hz && now > probe.at - 8000) probe.at = now;   // m is 1 in the free loop
      if (now < probe.at || now - ctl.since < SETTLE_MS) return 1;
      probe.phase = 1; probe.n = probe.a = probe.b = 0;
      return 1;
    }
    probe.n++;
    if (probe.phase === 1) {
      if (probe.n > 4) probe.a += ms / 12;
      if (probe.n < 16) return 1;
      probe.phase = 2; probe.n = 0;
      return 2;
    }
    if (probe.n > 4) probe.b += ms / 8;
    if (probe.n < 12) return 2;
    reading(probe.b - probe.a);
    probe.phase = 0;
    if (--probe.left <= 0 && hzKnown) { probe.left = 3; probe.at = now + 10000; }
    return 1;
  };
  // Step time without GPU timestamps, in the display-paced loop: 8 frames
  // with the fewest steps a frame may have (lo) and 8 with one more, each
  // step of the length that keeps simulated time. The step time is the
  // difference between the two stretches in the time the GPU had a frame
  // (see frame), the median of each stretch without its first three frames:
  // the drawing and the delay of the browser's report are in both and leave
  // the difference. It is at most the loop's own time per step in either
  // stretch, which holds whatever the browser reports. Readings come three
  // in a row after a change of grid and every 10 s, and at once when the
  // loop falls behind the display, as in the free loop.
  const LEN = 8, SKIP = 3;
  const paced = { phase: 0, n: 0, a: [], b: [], ta: 0, tb: 0, left: 3, at: 0, run: 0, lo: 1, tag: null };
  const pacedSteps = (now, ms, lagging) => {
    paced.tag = null;
    if (timer || fixedSteps) return nSteps;
    if (paced.phase === 0) {
      if (lagging && now > paced.at - 8000) paced.at = Math.min(paced.at, now);
      if (now < paced.at || now - ctl.since < SETTLE_MS || ctl.busy) return nSteps;
      paced.phase = 1; paced.n = 0; paced.a = []; paced.b = []; paced.ta = paced.tb = 0; paced.run++; paced.lo = nMin();
    }
    if (paced.phase < 3) {
      const second = paced.phase === 2, n = ++paced.n;
      if (n > SKIP) { if (second) paced.tb += ms / (LEN - SKIP); else paced.ta += ms / (LEN - SKIP); }
      paced.tag = { run: paced.run, into: second ? paced.b : paced.a, use: n > SKIP };
      if (n >= LEN) { paced.phase++; paced.n = 0; }
      return paced.lo + (second ? 1 : 0);
    }
    // The times of the last frames are still on their way.
    const need = LEN - SKIP;
    if ((paced.a.length >= need && paced.b.length >= need) || ++paced.n > 30) {
      if (paced.a.length >= 3 && paced.b.length >= 3) reading(Math.min(median(paced.b) - median(paced.a), paced.ta / paced.lo, paced.tb / (paced.lo + 1)));
      paced.phase = 0;
      if (--paced.left <= 0) { paced.left = 3; paced.at = now + 10000; }
    }
    return nSteps;
  };
  const servedFor = (tag) => (tag ? (ms) => { if (tag.use && tag.run === paced.run) tag.into.push(ms); } : () => {});
  // The page left the screen (another tab or app, the lock screen) since
  // the last frame: the time until the next frame is not a stall.
  let away = false;
  for (const [target, name] of [[document, 'visibilitychange'], [window, 'pagehide'], [window, 'pageshow'], [window, 'blur'], [window, 'focus']]) target.addEventListener(name, () => { away = true; });
  // waited: how long the loop waited for the GPU to finish the last frame
  // after the display asked for this one.
  const tick = (now, capped, waited = 0) => {
    const first = !started;
    if (first) { mark('first frame sent'); device.queue.onSubmittedWorkDone().then(() => mark('first frame done')); }
    started = true;
    if (ctl.next) swap();
    if (!capped) ctl.m = 1;
    // In the display-paced loop without timestamps m goes up when the
    // resolution has fallen to half and refreshes are still missed.
    if (capped && !timer && !ctl.wantM && ctl.m < mMax() && scale <= 0.5 && ema > 1.1 * ctl.m * 1000 / hz && now > hold) ctl.wantM = ctl.m + 1;
    if (ctl.wantM) {
      if (capped && ctl.wantM !== ctl.m) { ctl.m = Math.min(mMax(), ctl.wantM); note(`a frame every ${ctl.m} refresh${ctl.m > 1 ? 'es' : ''}`); ctl.fullScale = true; ema = ctl.m * 1000 / hz; hold = now + 2000; ctl.tooks.length = ctl.works.length = ctl.gaps.length = 0; }
      ctl.wantM = 0;
    }
    // interval: the time a frame is meant to take.
    const interval = ctl.m * 1000 / hz;
    const gone = away, gap = now - last, ms = gone ? Math.min(gap, interval) : gap; last = now;
    away = false;
    // A frame that came a quarter of a second or more after the one before,
    // and which of the two the page waited for.
    if (!first && frames > 30 && gap >= 250) {
      if (gone) note(`off the screen for ${(gap / 1000).toFixed(1)} s`);
      else { ctl.stalls.push([now, gap]); note(`stall of ${(gap / 1000).toFixed(1)} s, ${waited > 0.5 * gap ? `${(waited / 1000).toFixed(1)} s of it waiting for the GPU to finish a frame` : 'the browser asked for no frame'}${ctl.busy ? ', while a grid was built' : ''}`); }
    }
    while (ctl.stalls.length && now - ctl.stalls[0][0] > 60e3) ctl.stalls.shift();
    ema += (Math.min(ms, 100) - ema) * 0.05;
    ctl.worst = Math.max(ctl.worst || 0, ms);
    // The browser's frame callbacks keep their rhythm when the GPU finishes
    // frames late, so with GPU timestamps the display-paced loop goes by the
    // GPU's own clock (values since the last change of resolution, grid or
    // m). gaps: the time between the ends of consecutive frames, each
    // counted as the whole number of frames nearest to it. gap90: nine in
    // ten gaps are no longer than this. The frames are uneven when that is
    // more than a frame, because then more than one frame in ten comes a
    // frame or more after its turn. A steady
    // delay between sending a frame and its end is not counted: a browser
    // that queues frames shows them evenly all the same.
    // cadence: the mean gap, which is how often the GPU finishes a frame.
    // need: the GPU's time for a frame, from the start of the steps to the
    // end of the drawing, at its full clock. A GPU with time to spare lowers
    // its clock (on the Radeon 760M the same step takes 7 ms and 13 ms in
    // alternate pairs of frames at 60 Hz), so the time that one frame in ten
    // stays under is taken. The GPU cannot keep up when that is more than a
    // frame: frames then queue, and one is dropped each time the queue is
    // full. dropping: over the last 240 frames the GPU finished more than
    // 1% fewer frames than the display showed, which is three frames or
    // more. One stall of a frame or two does not count.
    const share = (a, f) => a.slice().sort((x, y) => x - y)[Math.floor(f * (a.length - 1))];
    const timedLoop = capped && timer && ctl.gaps.length >= 20 && ctl.works.length >= 20;
    const gap90 = timedLoop ? share(ctl.gaps.map((g) => Math.max(1, Math.round(g / interval)) * interval), 0.9) : 0;
    const cadence = timedLoop ? ctl.gaps.reduce((a, g) => a + g, 0) / ctl.gaps.length : 0;
    const need = timedLoop ? share(ctl.works, 0.1) : 0;
    const dropping = ctl.gaps.length >= 240 && cadence > 1.01 * interval;
    const late = gap90 > 1.5 * interval || need > interval;
    const behind = Math.max(ema, cadence);
    ctl.capped = capped; ctl.late = late || behind > 1.055 * interval || scale < 1;
    if (capped && timer && late && scale <= MIN_SCALE && ctl.m < mMax() && now > hold && !ctl.wantM) ctl.wantM = ctl.m + 1;
    // Slower than the lowest frame rate with nothing left to give up. Uneven
    // frames alone do not send the page to a smaller grid.
    ctl.slow = scale <= MIN_SCALE && (capped ? ctl.m >= mMax() && behind > 1.1 * interval : ema > 1000 / FLOOR_FPS);
    // The time the loop has been that slow, less the time it has not: a
    // device that is too slow in every drag and fast enough between them
    // leaves the grid as one that is too slow throughout.
    slowFor = now - ctl.since > DOWN_MS ? Math.max(0, slowFor + (ctl.slow ? ms : -ms)) : 0;
    if (slowFor > 2000 && !fixed && !ctl.busy && cur.k > 0) { slowFor = 0; ctl.best[cur.k] = [1e6, Date.now()]; change(cur.k - 1, `${(1000 / behind).toFixed(0)} frames a second at the lowest resolution`); }
    if (ctl.fullScale) { ctl.fullScale = false; if (!fixedScale) { scale = 1; ceiling = 1; ceilingUntil = 0; } }
    if (capped && !fixedSteps) {
      nSteps = Math.max(nMin(), Math.round(120 * ctl.m / hz));
      while (nSteps > nMin() && nSteps * stepMs > 0.55 * interval) nSteps--;
      // Before any step has been timed, a loop that is behind takes the
      // fewest steps.
      if (!(stepMs > 0) && behind > 1.1 * interval) nSteps = nMin();
    }
    // Paused: the picture is still drawn, and Step takes one step of the
    // length of the last one.
    const paused = ui.view.paused;
    const steps = paused ? (ui.takeStep() ? 1 : 0) : capped ? pacedSteps(now, ms, behind > 1.1 * interval) : probeSteps(now, ms);
    // A step is the time between frames over the steps of a frame, and at
    // most LONGEST and what the solver's transport can follow at the speed
    // of the water (maxDt): where a frame is longer than its steps may be,
    // simulated time runs slower than the clock. (With steps of up to 1/30 s
    // a drag on a device that drew 30 frames a second left the water as a
    // mixture all through the tank.) In slow motion a step is that share of
    // it.
    if (!paused) {
      const want = ema / 1000 / steps, most = Math.min(LONGEST, sim.maxDt());
      ctl.limited = want > 1.05 * most;
      sim.setDt(ui.view.rate * Math.max(1 / 2000, Math.min(most, want)));
    }
    ui.frame(sim, renderer);
    frame(steps, capped && !timer ? servedFor(paused ? null : paced.tag) : null);
    // Resolution follows the loop time: it drops when the loop cannot keep up
    // with the display. A scale that failed is not tried again for 20
    // seconds. The resolution is left alone for DOWN_MS after the start and
    // after a change of grid, while the GPU may still be raising its clocks,
    // and while a second grid is being timed or the step time is being
    // probed, and for a second after either. The loop time of the first 30
    // frames includes pipeline compilation and is not used.
    if (changes !== ctl.changes) { changes = ctl.changes; probe.left = 3; probe.at = 0; paced.left = 3; paced.at = 0; paced.phase = 0; paced.run++; }
    if (ctl.trial || probe.phase || paced.phase) hold = Math.max(hold, now + 1000);
    hold = Math.max(hold, ctl.since + DOWN_MS);
    // The frames of that time are not counted afterwards either.
    if (now <= hold) ctl.tooks.length = ctl.works.length = ctl.gaps.length = 0;
    if (++frames < 30) ema = Math.min(ema, interval);
    else if (!fixedScale && now > hold) {
      // In the display-paced loop a longer loop means missed refreshes: the
      // resolution drops when more than one in ten is missed. It drops at
      // most once a second, so that a stall of a few frames costs one step
      // of resolution and not all of them.
      //
      // With GPU timestamps: the per-pixel part of the drawing takes
      // drawPixels times the square of the resolution, so the resolution at
      // which a frame would take the GPU 90% of a frame follows from need
      // (fit); the other 10% is left for the browser's own drawing of the
      // page. The resolution moves to fit, at once, when fit is 6% or more
      // away from it: down as soon as that is measured, up at most once in
      // 2.5 seconds. It goes down by a tenth, at most once a second, when
      // frames are uneven or dropped although the GPU's own time
      // fits (another program has the GPU, or the browser's drawing takes
      // more than the 10%), and the resolution that failed is not passed
      // again for 20 seconds.
      if (capped && timer) {
        const slowLoop = behind > 1.1 * interval || dropping;
        if (need > 0 && ctl.drawPixels > 0) {
          const fit = Math.sqrt(Math.max(scale * scale + (0.9 * interval - need) / ctl.drawPixels, 0));
          // The frames of the SETTLE_MS after a change are not counted: the
          // new drawing target is made in them.
          const cap = now < ceilingUntil ? ceiling : 1, reset = (why) => { hold = now + SETTLE_MS; ctl.why.push(why + Math.round(scale * 100)); if (ctl.why.length > 12) ctl.why.shift(); note(`resolution ${Math.round(scale * 100)}%: ${REASONS[why]}`); };
          if (fit * 1.06 <= scale && scale > MIN_SCALE) { scale = Math.max(MIN_SCALE, fit); ema = interval; reset('fit'); lastProbe = lastDrop = now; }
          else if ((late || slowLoop) && scale > MIN_SCALE && now - lastDrop > 1000) { ceiling = scale * 0.95; ceilingUntil = now + 20000; scale = Math.max(MIN_SCALE, scale * 0.9); ema = interval; reset(need > interval ? 'over' : late ? 'uneven' : dropping ? 'dropped' : 'slow'); lastProbe = lastDrop = now; }
          else if (!late && !slowLoop && Math.min(cap, fit) >= 1.06 * scale && now - lastProbe > 2500) { scale = Math.min(cap, fit); reset('up'); lastProbe = now; }
        }
      } else if (ema > (capped ? 1.1 : 1.17) * interval && scale > MIN_SCALE && now - lastDrop > 1000) {
        // Where the steps alone take 80% of the frame, no resolution but the
        // lowest can make the frame fit, and the resolution goes there at once.
        const stepsAlone = capped && stepMs > 0 && nMin() * stepMs > 0.8 * interval;
        ceiling = scale * 0.9; ceilingUntil = now + 20000; scale = stepsAlone ? MIN_SCALE : Math.max(MIN_SCALE, scale * 0.9); ema = interval; lastProbe = lastDrop = now;
        note(`resolution ${Math.round(scale * 100)}%: the loop is behind`);
      }
      else if (ema < (capped ? 1.055 : 0.9) * interval && now - lastProbe > 2500 && scale < 1) {
        const cap = now < ceilingUntil ? ceiling : 1;
        scale = Math.min(cap, scale * 1.06); lastProbe = now;
      }
    }
    if (now - shown > 400) {
      shown = now;
      // The frame rate that nine in ten frames keep: of the loop, of the
      // GPU's ends of frames, and of their gaps in whole refreshes.
      ctl.gap90 = gap90; ctl.cadence = cadence; ctl.need = need;
      ui.show({ sim, fps: 1000 / Math.max(behind, gap90), hz, every: ctl.m, scale, stepMs, steps: nSteps, time: state.time, limited: ctl.limited, now, gpu, timed: !!timer, events, stalls: ctl.stalls });
    }
  };
  // A message is delivered as its own task, so input is handled between loops.
  const channel = new MessageChannel();
  const yieldTask = () => new Promise((resolve) => { channel.port1.onmessage = resolve; channel.port2.postMessage(0); });
  const shownAgain = () => new Promise((resolve) => document.addEventListener('visibilitychange', resolve, { once: true }));
  const nextFrame = () => new Promise((resolve) => requestAnimationFrame(resolve));
  // In the free loop two frames are in flight: the next one is submitted
  // while the last is still running, so the GPU does not idle while the
  // browser reports the last one as done. ?depth=1 waits for each frame.
  const depth = Number(query.get('depth')) || 2, queued = [];
  // The GPU's end of the frame just sent. It also ends the waits of
  // afterFrame.
  let inFlight = false, wake = null;
  const sent = () => {
    const waiters = ctl.waiters.splice(0);
    inFlight = true;
    const end = () => { inFlight = false; for (const w of waiters) w(); if (wake) { wake(); wake = null; } };
    return device.queue.onSubmittedWorkDone().then(end, end);
  };
  (async () => {
    for (;;) {
      if (lost) return;
      while (document.hidden) { await shownAgain(); last = performance.now(); }
      app.capped = isCapped();
      if (app.capped) {
        // A frame every m-th refresh: the first one offered at least m - 0.5
        // refreshes after the last.
        queued.length = 0;
        let t = await nextFrame();
        while (t - last < (ctl.m - 0.5) * 1000 / hz) t = await nextFrame();
        // One frame in flight: a frame is sent when the display asks for
        // one and the GPU has finished the last. A frame sent behind an
        // unfinished one is shown no sooner and adds its length to the
        // delay between the hand and the picture; and Safari on iOS stops
        // for seconds with more than one command buffer in flight (WebKit
        // bug 311598).
        let waited = 0;
        if (inFlight) { await new Promise((resolve) => { wake = resolve; }); waited = performance.now() - t; t = performance.now(); }
        tick(t, true, waited); sent(); continue;
      }
      tick(performance.now(), false);
      queued.push(sent());
      if (queued.length >= depth) await queued.shift();
      await yieldTask();
    }
  })();
}
