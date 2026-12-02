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
const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) fail('WebGPU is available but no graphics adapter was found.');
// GPU timestamps give the time of a step directly. Without them it is measured
// from the page, through whatever completion signal the browser has.
const canTime = adapter.features.has('timestamp-query');
const device = await adapter.requestDevice({ requiredFeatures: canTime ? ['timestamp-query'] : [] });
device.addEventListener('uncapturederror', (e) => console.error('GPU error:', e.error.message));
const context = canvas.getContext('webgpu');
const format = navigator.gpu.getPreferredCanvasFormat();
context.configure({ device, format, alphaMode: 'opaque' });

const BALL = { radius: Number(query.get('r')) || 0.065, density: 500 };
const makeSim = (q, dt) => {
  const sim = new Fluid(device, { ...QUALITY_GRIDS[q], dt, autoThinc: true, nBodies: 1, maxRadius: BALL.radius, ...(query.has('fc') ? { fieldCentre: Number(query.get('fc')) } : {}) });
  const [lx, , lz] = sim.size;
  sim.setBody(0, { pos: [lx * 0.5, 0.5, lz * 0.5], radius: BALL.radius, density: BALL.density });
  sim.setControl(0, {});
  return sim;
};

// The page runs at the display's refresh rate, whatever it is: the median
// length of a frame over 30 frames, each taken as the mean of 10 because
// Firefox rounds frame times to 1 ms. A hidden tab gets no frames, so after
// 1.5 s without them 60 Hz is assumed. ?hz= overrides it.
const measureHz = () => new Promise((resolve) => {
  const t = [];
  setTimeout(() => resolve(60), 1500);
  const tick = (now) => {
    t.push(now);
    if (t.length < 31) { requestAnimationFrame(tick); return; }
    const d = t.slice(10).map((v, i) => (v - t[i]) / 10).sort((a, b) => a - b);
    resolve(Math.min(360, Math.max(24, Math.round(1000 / d[10]))));
  };
  requestAnimationFrame(tick);
});
// A hidden tab is throttled by the browser, so nothing measured in it means
// anything. Measuring waits until the page is visible.
if (document.hidden && !(query.has('q') && query.has('hz'))) {
  await new Promise((resolve) => document.addEventListener('visibilitychange', function seen() {
    if (!document.hidden) { document.removeEventListener('visibilitychange', seen); resolve(); }
  }));
}
const hz = Number(query.get('hz')) || await measureHz();

// Quality: the finest grid this GPU can step within the frame, then as many
// steps per frame as still fit (up to a step of 1/120 s). The step time is
// measured on each grid in turn, from the smallest up.
// ?q=low|medium|high|ultra and ?n=steps override the choice.
const ORDER = ['low', 'medium', 'high', 'ultra'];
const cellsOf = (q) => QUALITY_GRIDS[q].nx * QUALITY_GRIDS[q].ny * QUALITY_GRIDS[q].nz;
// GPU time of two stretches of work in one command buffer, in ms.
const gpuClock2 = canTime && (() => {
  const set = device.createQuerySet({ type: 'timestamp', count: 3 });
  const resolved = device.createBuffer({ size: 24, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const mark = (enc, i) => enc.beginComputePass({ timestampWrites: { querySet: set, beginningOfPassWriteIndex: i } }).end();
  return async (before, work) => {
    const out = device.createBuffer({ size: 24, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = device.createCommandEncoder();
    mark(enc, 0); before(enc); mark(enc, 1); work(enc); mark(enc, 2);
    enc.resolveQuerySet(set, 0, 3, resolved, 0);
    enc.copyBufferToBuffer(resolved, 0, out, 0, 24);
    device.queue.submit([enc.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    const t = new BigInt64Array(out.getMappedRange().slice(0));
    out.destroy();
    return [Number(t[1] - t[0]) / 1e6, Number(t[2] - t[1]) / 1e6];
  };
})();
const gpuClock = gpuClock2 && (async (work) => (await gpuClock2(() => {}, work))[1]);
// GPU time of one step in ms, at the clock speed the GPU reaches under load.
// A GPU lowers its clock when it is idle, and a browser can leave it idle
// between two readings (Firefox reports results on a 100 ms timer; a Radeon
// 760M then runs a step 2.3 times slower, and needs 75 to 100 ms of work to
// raise the clock again). So the timed steps come straight after RAMP_MS of
// untimed steps in the same submission. guess is a step time to size that
// stretch with; its measured length decides whether the reading counts.
const RAMP_MS = 250;
const stepTime = async (sim, guess) => {
  const time = async (n) => {
    const t0 = performance.now();
    const enc = device.createCommandEncoder(); sim.step(enc, n); device.queue.submit([enc.finish()]);
    // Reading a buffer back cannot finish before the steps have run. (A hidden
    // Firefox tab reports submitted work as done at once.)
    await sim.read(sim.fastBuf, Uint32Array);
    return performance.now() - t0;
  };
  // First use of the pipelines.
  await time(4);
  if (gpuClock2) {
    let t = guess || await gpuClock((enc) => sim.step(enc, 8)) / 8;
    for (let i = 0; i < 4 && t > 0.01 && t < 1000; i++) {
      const [ramp, timed] = await gpuClock2((enc) => sim.step(enc, Math.ceil(RAMP_MS / t)), (enc) => sim.step(enc, 8));
      t = timed / 8;
      if (ramp >= 0.8 * RAMP_MS) return t;
    }
  }
  // Difference of two batch sizes, which removes the fixed delay a browser
  // adds before it reports the work as done. Firefox reports on a 100 ms
  // timer, so the batch grows until the difference is 8 times that delay.
  const delay = Math.min(await time(0), await time(0));
  for (let n = 16; ; n *= 4) {
    const a = await time(6), b = await time(6 + n);
    if (b - a >= 8 * delay || n >= 1024) return Math.max(0.05, (b - a) / n);
  }
};
// How long the browser takes to report an empty submission as done. The free
// loop waits for that report once per frame.
const doneDelay = async () => {
  const t = [];
  for (let i = 0; i < 3; i++) { const t0 = performance.now(); device.queue.submit([]); await device.queue.onSubmittedWorkDone(); t.push(performance.now() - t0); }
  return t.sort((a, b) => a - b)[1];
};
let quality = query.get('q');
let sim, stepMs = 0, nSteps = Number(query.get('n')) || 0;
const rate = hz;
const interval = 1000 / rate;
const doneMs = await doneDelay();
const budget = 0.55 * interval;                      // the rest of the frame is for drawing
const nMin = Math.max(1, Math.ceil(50 / rate));      // keeps the step at 1/50 s or shorter
const nPref = Math.max(nMin, Math.round(120 / rate));
if (!ORDER.includes(quality)) {
  let k = 0;
  const say = (q) => { const g = QUALITY_GRIDS[q]; hud.textContent = `timing this GPU on ${g.nx}×${g.ny}×${g.nz} cells`; };
  say(ORDER[0]);
  sim = makeSim(ORDER[0], 1 / 120);
  stepMs = await stepTime(sim);
  while (k < ORDER.length - 1) {
    // A step costs less per cell on a larger grid: between 0.64 and 1 times
    // the growth in cells on the GPUs timed. The next grid is tried if the
    // low end of that range fits the budget, and kept if its own time does.
    const least = stepMs * (cellsOf(ORDER[k + 1]) / cellsOf(ORDER[k])) ** 0.64;
    if (nMin * least > budget) break;
    say(ORDER[k + 1]);
    const next = makeSim(ORDER[k + 1], 1 / 120);
    const ms = await stepTime(next, least);
    if (nMin * ms > budget) break;
    sim = next; stepMs = ms; k++;
  }
  quality = ORDER[k];
}
if (!nSteps) { nSteps = nPref; while (nSteps > nMin && stepMs && nSteps * stepMs > budget) nSteps--; }
const simDt = 1 / (rate * nSteps);
if (!sim) sim = makeSim(quality, simDt);
else sim.reset();
sim.setDt(simDt);
const renderer = new Renderer(device, format, sim, RENDER_PRESETS[quality]);
const [LX, LY, LZ] = sim.size;

const camera = new OrbitCamera();
camera.target = [LX / 2, 0.24, LZ / 2];
camera.yaw = 0.5; camera.pitch = 0.42; camera.dist = 2.15;
const lamp = { pos: [LX * 0.62, 1.15, LZ * 0.35], intensity: 2.4 };

let scale = Number(query.get('scale')) || 1;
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
// steps: simulation steps to take before drawing.
function frame(steps = nSteps) {
  resize();
  const encoder = device.createCommandEncoder();
  if (steps > 0) { sim.step(encoder, steps); state.time += steps * sim.opts.dt; }
  const view = viewFor(canvas.width / canvas.height);
  renderer.draw(encoder, view, lamp, context.getCurrentTexture().createView(), canvas.width, canvas.height, state.time, state.exposure);
  device.queue.submit([encoder.finish()]);
  sim.readBodies();
}

const app = { device, sim, renderer, camera, lamp, state, frame, viewFor, quality, hz, rate, nSteps, stepMs, doneMs, gpuClock, setScale: (s) => { scale = s; } };
window.app = app;

// The loop runs free: one step and one drawing, again as soon as the GPU has
// finished them. The step length is the measured time of a loop, so simulated
// time is real time, and the frame rate shown is the real throughput. The
// display shows the newest frame at each refresh.
// The other loop waits for the display and takes nSteps steps per refresh. It
// is used with ?cap, and when the browser's report that the GPU has finished
// arrives too late to pace a frame (Firefox reports on a 100 ms timer).
// ?free forces the free loop.
if (!query.has('manual')) {
  const capped = query.has('cap') || (!query.has('free') && doneMs > 0.5 * interval);
  app.capped = capped;
  let last = performance.now(), ema = interval, shown = 0, ceiling = 1, ceilingUntil = 0, lastProbe = 0, frames = 0;
  const fixedScale = query.has('scale');
  const tick = (now) => {
    const ms = now - last; last = now;
    ema += (Math.min(ms, 100) - ema) * 0.05;
    const steps = capped ? nSteps : 1;
    // Below 30 loops a second the simulation runs slower than real time.
    sim.setDt(Math.min(1 / 30, Math.max(1 / 2000, ema / 1000 / steps)));
    frame(steps);
    // Resolution follows the loop time: it drops when the loop cannot keep up
    // with the display. A scale that failed is not tried again for 20
    // seconds. The first frames include pipeline compilation and are ignored.
    if (++frames < 90) ema = Math.min(ema, interval);
    else if (!fixedScale) {
      if (ema > 1.17 * interval && scale > 0.35) { ceiling = scale * 0.9; ceilingUntil = now + 20000; scale = Math.max(0.35, scale * 0.9); ema = interval; lastProbe = now; }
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
  if (capped) {
    const loop = (now) => { tick(now); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  } else {
    // A message is delivered as its own task, so input is handled between loops.
    const channel = new MessageChannel();
    const yieldTask = () => new Promise((resolve) => { channel.port1.onmessage = resolve; channel.port2.postMessage(0); });
    const shownAgain = () => new Promise((resolve) => document.addEventListener('visibilitychange', resolve, { once: true }));
    // Two frames are in flight: the next one is submitted while the last is
    // still running, so the GPU does not idle while the browser reports the
    // last one as done. ?depth=1 waits for each frame.
    const depth = Number(query.get('depth')) || 2, queued = [];
    (async () => {
      for (;;) {
        while (document.hidden) { await shownAgain(); last = performance.now(); }
        tick(performance.now());
        queued.push(device.queue.onSubmittedWorkDone());
        if (queued.length >= depth) await queued.shift();
        await yieldTask();
      }
    })();
  }
}
