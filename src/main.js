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
const device = await adapter.requestDevice();
device.addEventListener('uncapturederror', (e) => console.error('GPU error:', e.error.message));
const context = canvas.getContext('webgpu');
const format = navigator.gpu.getPreferredCanvasFormat();
context.configure({ device, format, alphaMode: 'opaque' });

const BALL = { radius: Number(query.get('r')) || 0.065, density: 500 };
// lite: one step of 1/60 s per frame instead of two of 1/120 s, for slow GPUs.
const makeSim = (q, lite = false) => {
  const sim = new Fluid(device, { ...QUALITY_GRIDS[q], ...(lite ? { dt: 1 / 60, thinc: 4 } : {}), nBodies: 1, maxRadius: BALL.radius, depth: 0.33, ...(query.has('fc') ? { fieldCentre: Number(query.get('fc')) } : {}) });
  const [lx, , lz] = sim.size;
  sim.setBody(0, { pos: [lx * 0.5, 0.42, lz * 0.5], radius: BALL.radius, density: BALL.density });
  sim.setControl(0, {});
  return sim;
};

// Quality: the largest grid whose step fits the frame, measured on this GPU.
// ?q=low|medium|high|lite overrides the choice.
let quality = query.get('q');
let lite = quality === 'lite';
let sim, stepMs = 0;
if (!quality) {
  sim = makeSim('low');
  const time = async (n) => {
    const t0 = performance.now();
    const enc = device.createCommandEncoder(); sim.step(enc, n); device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    return performance.now() - t0;
  };
  await time(4);
  // Difference of two batch sizes, which removes the fixed delay a browser
  // adds before it reports the work as done.
  const slope = async () => { const a = await time(6); const b = await time(22); return (b - a) / 16; };
  const ms = Math.max(0.05, Math.min(await slope(), await slope()));
  stepMs = ms;
  quality = ms < 0.45 ? 'high' : ms < 1.1 ? 'medium' : 'low';
  lite = ms > 4.5;
  sim = makeSim(quality, lite);
} else {
  if (lite) quality = 'low';
  sim = makeSim(quality, lite);
}
const renderer = new Renderer(device, format, sim, RENDER_PRESETS[quality]);
const [LX, LY, LZ] = sim.size;

const camera = new OrbitCamera();
camera.target = [LX / 2, 0.2, LZ / 2];
camera.yaw = 0.5; camera.pitch = 0.42; camera.dist = 1.75;
const lamp = { pos: [LX * 0.62, 1.05, LZ * 0.35], intensity: 2.4 };

let scale = Number(query.get('scale')) || 1;
const state = { grab: null, target: [0, 0, 0], time: 0, acc: 0, exposure: 0.42 };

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
function frame(dt) {
  resize();
  const encoder = device.createCommandEncoder();
  state.acc = Math.min(state.acc + dt, 3.01 * sim.opts.dt);
  const steps = Math.floor(state.acc / sim.opts.dt + 1e-6);
  if (steps > 0) { sim.step(encoder, steps); state.acc -= steps * sim.opts.dt; state.time += steps * sim.opts.dt; }
  const view = viewFor(canvas.width / canvas.height);
  renderer.draw(encoder, view, lamp, context.getCurrentTexture().createView(), canvas.width, canvas.height, state.time, state.exposure);
  device.queue.submit([encoder.finish()]);
  sim.readBodies();
}

const app = { device, sim, renderer, camera, lamp, state, frame, viewFor, quality, lite, stepMs, setScale: (s) => { scale = s; } };
window.app = app;

if (!query.has('manual')) {
  let last = performance.now(), ema = 16.7, shown = 0, ceiling = 1, ceilingUntil = 0, lastProbe = 0, frames = 0;
  const fixedScale = query.has('scale');
  const loop = (now) => {
    const ms = now - last; last = now;
    ema += (Math.min(ms, 100) - ema) * 0.08;
    frame(Math.min(ms, 50) / 1000);
    // Resolution follows the frame time. A scale that dropped frames is not
    // tried again for 20 seconds.
    // The first frames include pipeline compilation.
    if (++frames < 90) ema = 16.7;
    else if (!fixedScale) {
      if (ema > 19.5 && scale > 0.35) { ceiling = scale * 0.9; ceilingUntil = now + 20000; scale = Math.max(0.35, scale * 0.9); ema = 16.7; lastProbe = now; }
      else if (ema < 17.6 && now - lastProbe > 2500 && scale < 1) {
        const cap = now < ceilingUntil ? ceiling : 1;
        scale = Math.min(cap, scale * 1.06); lastProbe = now;
      }
    }
    if (now - shown > 400) {
      shown = now;
      const g = sim.grid;
      hud.textContent = `${(1000 / ema).toFixed(0)} fps   ${g.nx}×${g.ny}×${g.nz} cells${lite ? ' (lite)' : ''}   ${Math.round(scale * 100)}% resolution\ndrag the ball or the lamp, drag elsewhere to orbit`;
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}
