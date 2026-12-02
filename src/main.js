// Page wiring: device, quality choice, input, frame loop.
import { Fluid, QUALITY_GRIDS } from './fluid.js';
import { Renderer, RENDER_PRESETS } from './render.js';
import { OrbitCamera, v3 } from './camera.js';

const canvas = document.getElementById('c');
const hud = document.getElementById('hud');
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
const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) fail('WebGPU is available but no graphics adapter was found.');
// GPU timestamps give the time of a step directly. Without them it is taken
// from the times at which the browser reports submitted work as done.
const canTime = adapter.features.has('timestamp-query') && !query.has('notime');
const device = await adapter.requestDevice({ requiredFeatures: canTime ? ['timestamp-query'] : [] });
device.addEventListener('uncapturederror', (e) => console.error('GPU error:', e.error.message));
const context = canvas.getContext('webgpu');
const format = navigator.gpu.getPreferredCanvasFormat();
context.configure({ device, format, alphaMode: 'opaque' });
mark('device');


// How long the browser takes to report an empty submission as done: the
// shorter of two, taken before any other GPU work exists. The free loop waits
// for that report once per frame. The page waits at most 8 ms for the answer:
// a browser that has not answered by then is too slow for the free loop at
// any refresh rate from 60 Hz up (Firefox answers on a 100 ms timer).
let doneMs = Infinity;
await Promise.race([new Promise((resolve) => setTimeout(resolve, 8)), (async () => {
  for (let i = 0; i < 2; i++) { const t0 = performance.now(); device.queue.submit([]); await device.queue.onSubmittedWorkDone(); doneMs = Math.min(doneMs, performance.now() - t0); }
})()]);
mark('done delay');

const BALL = { radius: Number(query.get('r')) || 0.065, density: 500 };
const ORDER = ['low', 'medium', 'high', 'ultra'];
const cellsOf = (k) => { const g = QUALITY_GRIDS[ORDER[k]]; return g.nx * g.ny * g.nz; };
// A grid and its renderer, with pipelines compiled off the main thread. still:
// it starts as still water with the ball above it. Otherwise its state is
// unset, and it takes over the running grid's state before its first step.
const build = async (k, still) => {
  const sim = await Fluid.create(device, { ...QUALITY_GRIDS[ORDER[k]], autoThinc: true, nBodies: 1, maxRadius: BALL.radius, ...(query.has('fc') ? { fieldCentre: Number(query.get('fc')) } : {}) }, still);
  if (still) {
    const [lx, , lz] = sim.size;
    sim.setBody(0, { pos: [lx * 0.5, 0.5, lz * 0.5], radius: BALL.radius, density: BALL.density });
    sim.setControl(0, {});
  }
  return { k, sim, renderer: await Renderer.create(device, format, sim, RENDER_PRESETS[ORDER[k]]) };
};

// Nothing is measured before the first frame. The page starts on the grid it
// settled on last time (the smallest one on a first visit) and at the refresh
// rate it saw then (60 Hz on a first visit). Both are then measured while it
// runs, and the grid changes under the moving water when the measurement says
// so. ?q=low|medium|high|ultra fixes the grid, ?hz= the refresh rate, and
// ?n= the steps per refresh of the display-paced loop.
let saved = {};
try { saved = JSON.parse(localStorage.getItem('navier') || '{}'); } catch { /* storage is off */ }
const fixed = ORDER.includes(query.get('q'));
let hz = Number(query.get('hz')) || (saved.hz >= 24 && saved.hz <= 360 ? saved.hz : 60);
let cur = await build(fixed ? ORDER.indexOf(query.get('q')) : (Number.isInteger(saved.k) && saved.k >= 0 && saved.k < ORDER.length && !query.has('fresh') ? saved.k : 0), true);
mark('built ' + ORDER[cur.k]);
let { sim, renderer } = cur;
let stepMs = 0, nSteps = Number(query.get('n')) || 1;
const [LX, LY, LZ] = sim.size;

// The display's refresh rate, from 60 frames the browser offers. A frame the
// page was late for spans two refreshes or more, so the rate is the mean of
// the frame times within 1.4 times the short end (their 10th percentile).
// The mean is needed because Firefox rounds frame times to 1 ms. Firefox
// also offers frames only as fast as the GPU finishes them (14 ms apart on a
// 120 Hz display under load), so a reading can be too low but not too high.
// The rate therefore only rises. It falls to what is offered only after ten
// lower readings in a row with the drawing resolution already at its lowest,
// which is the case after a move to a slower display. No grid is chosen
// before the first reading. On a first visit the picture is drawn at half
// resolution until then (about 60 frames), to keep the load low.
let hzKnown = query.has('hz') || saved.hz > 0;
if (!query.has('hz')) {
  let t = [], lower = 0;
  const seen = (now) => {
    t.push(now);
    if (t.length === 61) {
      const d = t.slice(1).map((v, i) => v - t[i]).sort((a, b) => a - b);
      const short = d.filter((v) => v <= 1.4 * d[6]);
      const v = Math.min(360, Math.max(24, Math.round(1000 * short.length / short.reduce((a, b) => a + b, 0))));
      lower = v < 0.97 * hz && scale <= 0.35 ? lower + 1 : 0;
      if (!hzKnown || v > 1.03 * hz || lower >= 10) { hz = v; lower = 0; }
      if (!hzKnown && !query.has('scale')) scale = 1;
      hzKnown = true;
      t = [];
    }
    requestAnimationFrame(seen);
  };
  requestAnimationFrame(seen);
}

const camera = new OrbitCamera();
camera.target = [LX / 2, 0.24, LZ / 2];
camera.yaw = 0.5; camera.pitch = 0.42; camera.dist = 2.15;
const lamp = { pos: [LX * 0.62, 1.15, LZ * 0.35], intensity: 2.4 };

let scale = Number(query.get('scale')) || (hzKnown ? 1 : 0.5);
const state = { grab: null, target: [0, 0, 0], time: 0, exposure: 0.42 };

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
  } else state.grab = { kind: 'orbit' };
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
    camera.yaw -= dx * 0.006;
    camera.pitch = Math.min(1.45, Math.max(0.04, camera.pitch + dy * 0.006));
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
// GPU time of a compute pass, read back from two timestamps. One reading is
// in flight at a time.
const makeTimer = () => canTime && {
  set: device.createQuerySet({ type: 'timestamp', count: 2 }),
  resolved: device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
  out: device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
  busy: false,
};
const timer = makeTimer(), trialTimer = makeTimer();
// Steps of s in the encoder, timed with t. then(ms per step) runs when the
// reading is back.
const timedSteps = (encoder, s, steps, t, then) => {
  s.step(encoder, steps, { timestampWrites: { querySet: t.set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
  encoder.resolveQuerySet(t.set, 0, 2, t.resolved, 0);
  encoder.copyBufferToBuffer(t.resolved, 0, t.out, 0, 16);
  t.busy = true;
  // The buffer is mapped after the encoder has been submitted.
  queueMicrotask(() => t.out.mapAsync(GPUMapMode.READ).then(() => {
    const v = new BigInt64Array(t.out.getMappedRange().slice(0));
    t.out.unmap(); t.busy = false;
    then(Number(v[1] - v[0]) / 1e6 / steps);
  }));
};
// steps: simulation steps to take before drawing.
function frame(steps = nSteps) {
  resize();
  const encoder = device.createCommandEncoder();
  const at = cur;
  if (steps > 0) {
    state.time += steps * sim.opts.dt;
    if (timer && !timer.busy) timedSteps(encoder, sim, steps, timer, (ms) => { if (at === cur) reading(ms); });
    else sim.step(encoder, steps);
    const trial = ctl.trial;
    if (trial && !trialTimer.busy) {
      // The candidate grid takes the running state once and then steps beside
      // the running grid, timed.
      if (!trial.started) { trial.next.sim.adopt(encoder, sim); trial.started = true; }
      trial.next.sim.setDt(sim.opts.dt);
      timedSteps(encoder, trial.next.sim, 1, trialTimer, (ms) => { if (ctl.trial === trial) tried(ms); });
    }
  }
  const view = viewFor(canvas.width / canvas.height);
  renderer.draw(encoder, view, lamp, context.getCurrentTexture().createView(), canvas.width, canvas.height, state.time, state.exposure);
  device.queue.submit([encoder.finish()]);
  sim.readBodies();
}

// ---- grid choice ------------------------------------------------------------
// The grid is the finest one whose step fits in 55% of a refresh (the rest
// of the frame is for drawing), judged while the page runs from the GPU time
// of its own steps. Readings from the first SETTLE_MS on a grid are not used:
// pipelines are being used for the first time.
//
// A GPU that is not kept busy lowers its clocks, and a step then takes longer
// (a Radeon 760M: memory clock 1600 instead of 2800 MHz, steps 1.5 times
// longer, and 2.2 to 2.9 s of load to get back; DOWN_MS allows for 5 s). The
// free loop keeps the GPU busy. The display-paced loop does not, so its
// readings say how fast the GPU chooses to run, not how fast it can, unless
// the page is missing refreshes or has lowered the drawing resolution to
// hold them ("busy" below).
//
//   up, free loop: the predicted step of the next grid fits: the median of
//       the last five readings times the ratio between the two grids. The
//       ratio is the last one measured, with 10% added; before any
//       measurement it is the least a larger grid has cost on the GPUs
//       timed, the growth in cells to the power 0.64. The next grid is built
//       beside the running one,
//       takes the running state and steps it, timed. If its step fits, the
//       water moves to it. If not, it is dropped, and the measured ratio keeps
//       it from being built again until the GPU is faster.
//   up, display-paced loop: a prediction from an idle GPU would be too slow,
//       so the next grid is taken without one, after DOWN_MS on the running
//       grid (at once for the first change of a visit). The median step of
//       each grid's last DOWN_MS / 2 is kept for a day. A grid whose kept time did
//       not fit is not taken again in that time, and a grid is not taken if
//       the running grid's kept time, read while busy and scaled by cells to
//       the power 0.64, does not fit.
//   down: after DOWN_MS on a grid, the median reading of the last
//       DOWN_MS / 2 is more than 1.1 times the budget, and the GPU was busy. In the display-paced loop also when
//       the drawing resolution is at its lowest and more than one refresh in
//       ten is still missed. The resolution starts again at full after a
//       change to a smaller grid.
//
// The 10% between up and down keeps a grid at the edge from being changed
// back and forth by noise. Without GPU timestamps the step time comes from
// the free loop itself (see probe below) and a larger grid is not timed
// before the water moves to it. The grid, the refresh rate and the measured
// ratios and times are kept for the next visit.
const SETTLE_MS = 250, DOWN_MS = 5000, DAY_MS = 86400e3;
const ctl = {
  samples: [], since: performance.now(), busy: false, next: null, trial: null, from: null, changes: 0, capped: true, late: false,
  ratio: Array.isArray(saved.ratio) ? saved.ratio.slice(0, ORDER.length - 1) : [],
  best: saved.best && typeof saved.best === 'object' ? saved.best : {},   // grid -> [step ms, when, GPU busy]
};
const NEED = timer ? 5 : 3;
const GROW = (a, b) => (cellsOf(b) / cellsOf(a)) ** 0.64;
const nMin = () => Math.max(1, Math.ceil(50 / hz));       // keeps the step at 1/50 s or shorter
const budget = () => 0.55 * 1000 / hz;
const median = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1];
const bestOf = (k) => { const b = ctl.best[k]; return b && Date.now() - b[1] < DAY_MS ? b : null; };
const remember = () => {
  saved = { k: cur.k, hz, ratio: ctl.ratio, best: ctl.best };
  try { localStorage.setItem('navier', JSON.stringify(saved)); } catch { /* storage is off */ }
};
function reading(ms) {
  const now = performance.now();
  if (!(ms > 0) || now - ctl.since < SETTLE_MS) return;
  ctl.samples.push([now, ms]);
  while (now - ctl.samples[0][0] > DOWN_MS && ctl.samples.length > NEED) ctl.samples.shift();
  if (ctl.samples.length < NEED) return;
  stepMs = median(ctl.samples.slice(-NEED).map((v) => v[1]));
  if (fixed || ctl.busy || !hzKnown) return;
  const k = cur.k, fits = (ms) => nMin() * ms <= budget();
  if (ctl.from) {
    ctl.ratio[Math.min(k, ctl.from.k)] = k > ctl.from.k ? stepMs / ctl.from.ms : ctl.from.ms / stepMs;
    ctl.from = null;
  }
  // The typical step of the second half of the last DOWN_MS, by when a GPU
  // that was idle has raised its clocks.
  const least = median(ctl.samples.filter((v) => now - v[0] < DOWN_MS / 2).map((v) => v[1]));
  const dwelt = now - ctl.since > DOWN_MS, busy = !ctl.capped || ctl.late;
  // stuck: the drawing resolution is at its lowest and more than one refresh
  // in ten is still missed. Less drawing lets the GPU lower its clocks, which
  // makes the steps longer, so the resolution cannot fix a grid that is too
  // large for the display-paced loop.
  const stuck = ctl.capped && ctl.stuck;
  if (ctl.capped && dwelt) ctl.best[k] = [stuck ? 1e6 : least, Date.now(), busy];
  if (k > 0 && dwelt && busy && (stuck || nMin() * least > 1.1 * budget())) {
    // The finest smaller grid that fits even if its step shrinks as little
    // as it has between two grids.
    let j = k - 1;
    while (j > 0 && !stuck && !fits(least / GROW(j, k))) j--;
    change(j); return;
  }
  if (k < ORDER.length - 1) {
    let go;
    if (ctl.capped) {
      const up = bestOf(k + 1), own = bestOf(k);
      go = (dwelt || ctl.changes === 0) && fits(stepMs) && (up ? fits(up[0]) : !(own && own[2] && !fits(own[0] * GROW(k, k + 1))));
    } else go = fits(stepMs * (ctl.ratio[k] ? 1.1 * ctl.ratio[k] : GROW(k, k + 1)));
    if (go) { change(k + 1); return; }
  }
  if (saved.k !== k || saved.hz !== hz) remember();
}
// Build grid j beside the running one. A larger grid is timed first where
// the GPU has timestamps. The loop moves the state over at the start of a
// frame.
async function change(j) {
  ctl.busy = true;
  mark('wanted ' + ORDER[j]);
  const from = cur;
  const next = await build(j, false);
  await next.sim.prepareAdopt(from.sim);
  mark('built ' + ORDER[j]);
  if (timer && !ctl.capped && j > from.k) ctl.trial = { next, samples: [], started: false }; else ctl.next = next;
}
function tried(ms) {
  const trial = ctl.trial;
  // The first reading includes the first use of the pipelines.
  if (trial.samples.push(ms) < 6) return;
  const t = median(trial.samples.slice(1));
  ctl.trial = null;
  ctl.ratio[cur.k] = t / stepMs;
  mark(`tried ${ORDER[trial.next.k]} ${t.toFixed(2)}`);
  if (nMin() * t <= budget()) { ctl.next = trial.next; return; }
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
  if (next.k < old.k) ctl.fullScale = true;
  cur = next; sim = next.sim; renderer = next.renderer;
  // Frames already submitted still use the old grid.
  setTimeout(() => { old.sim.destroy(); old.renderer.destroy(); ctl.busy = false; }, 1000);
}

const app = {
  device, camera, lamp, state, frame, viewFor, ctl, marks, setScale: (v) => { scale = v; },
  get sim() { return sim; }, get renderer() { return renderer; }, get quality() { return ORDER[cur.k]; },
  get hz() { return hz; }, get nSteps() { return nSteps; }, get stepMs() { return stepMs; }, get doneMs() { return doneMs; },
};
window.app = app;

// The loop runs free: one step and one drawing, again as soon as the GPU has
// finished them. The step length is the measured time of a loop, so simulated
// time is real time, and the frame rate shown is the real throughput. The
// display shows the newest frame at each refresh.
// The other loop waits for the display and takes as many steps per refresh as
// fit, up to a step of 1/120 s. It is used with ?cap, and when the browser's
// report that the GPU has finished arrives too late to pace a frame.
// ?free forces the free loop.
if (!query.has('manual')) {
  let last = performance.now(), ema = 1000 / hz, shown = 0, ceiling = 1, ceilingUntil = 0, lastProbe = 0, lastDrop = 0, frames = 0, changes = 0, hold = 0;
  const fixedScale = query.has('scale'), fixedSteps = query.has('n');
  const isCapped = () => query.has('cap') || (!query.has('free') && doneMs > 500 / hz);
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
      if (ema > 1.1 * 1000 / hz && now > probe.at - 8000) probe.at = now;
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
  const tick = (now, capped) => {
    if (ctl.next) swap();
    const interval = 1000 / hz;
    const ms = now - last; last = now;
    ema += (Math.min(ms, 100) - ema) * 0.05;
    ctl.capped = capped; ctl.late = ema > 1.055 * interval || scale < 1;
    ctl.stuck = scale <= 0.35 && ema > 1.1 * interval;
    if (ctl.fullScale) { ctl.fullScale = false; if (!fixedScale) { scale = 1; ceiling = 1; ceilingUntil = 0; } }
    if (capped && !fixedSteps) {
      nSteps = Math.max(nMin(), Math.round(120 / hz));
      while (nSteps > nMin() && nSteps * stepMs > budget()) nSteps--;
    }
    const steps = capped ? nSteps : probeSteps(now, ms);
    // Below 30 loops a second the simulation runs slower than real time.
    sim.setDt(Math.min(1 / 30, Math.max(1 / 2000, ema / 1000 / steps)));
    frame(steps);
    // Resolution follows the loop time: it drops when the loop cannot keep up
    // with the display. A scale that failed is not tried again for 20
    // seconds. The resolution is left alone for DOWN_MS after the start and
    // after a change of grid, while the GPU may still be raising its clocks,
    // and while a second grid is being timed or the step time is being
    // probed, and for a second after either. The loop time of the first 30
    // frames includes pipeline compilation and is not used.
    if (changes !== ctl.changes) { changes = ctl.changes; probe.left = 3; probe.at = 0; }
    if (ctl.trial || probe.phase) hold = Math.max(hold, now + 1000);
    hold = Math.max(hold, ctl.since + DOWN_MS);
    if (++frames < 30) ema = Math.min(ema, interval);
    else if (!fixedScale && now > hold) {
      // In the display-paced loop a longer loop means missed refreshes: the
      // resolution drops when more than one in ten is missed. It drops at
      // most once a second, so that a stall of a few frames costs one step
      // of resolution and not all of them.
      if (ema > (capped ? 1.1 : 1.17) * interval && scale > 0.35 && now - lastDrop > 1000) { ceiling = scale * 0.9; ceilingUntil = now + 20000; scale = Math.max(0.35, scale * 0.9); ema = interval; lastProbe = lastDrop = now; }
      else if (ema < (capped ? 1.055 : 0.9) * interval && now - lastProbe > 2500 && scale < 1) {
        const cap = now < ceilingUntil ? ceiling : 1;
        scale = Math.min(cap, scale * 1.06); lastProbe = now;
      }
    }
    if (now - shown > 400) {
      shown = now;
      const g = sim.grid;
      hud.textContent = `${(1000 / ema).toFixed(0)} fps   display ${hz} Hz   ${g.nx}×${g.ny}×${g.nz} cells   ${Math.round(scale * 100)}% resolution\ndrag the ball or the lamp, drag elsewhere to orbit`;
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
  (async () => {
    for (;;) {
      while (document.hidden) { await shownAgain(); last = performance.now(); }
      app.capped = isCapped();
      if (app.capped) { queued.length = 0; tick(await nextFrame(), true); continue; }
      tick(performance.now(), false);
      queued.push(device.queue.onSubmittedWorkDone());
      if (queued.length >= depth) await queued.shift();
      await yieldTask();
    }
  })();
}
