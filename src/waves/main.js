import { WaveSim, BODY_FLOATS } from './sim.js';
import { Renderer } from './render.js';
import { OrbitCamera, v3 } from './camera.js';

const params = new URLSearchParams(location.search);
const canvas = document.getElementById('c');
const hud = document.getElementById('hud');

function fail(text) {
  const m = document.getElementById('msg');
  m.style.display = 'flex';
  m.textContent = text;
}

const QUALITY = {
  low:    { nx: 512,  nz: 256, causticRes: [384, 192],  causticGrid: [256, 128], waterGrid: [128, 64],  slices: 3, raySteps: 6,  maxPixels: 0.9e6 },
  medium: { nx: 1024, nz: 512, causticRes: [768, 384],  causticGrid: [512, 256], waterGrid: [256, 128], slices: 4, raySteps: 10, maxPixels: 2.1e6 },
  high:   { nx: 1024, nz: 512, causticRes: [1024, 512], causticGrid: [768, 384], waterGrid: [384, 192], slices: 6, raySteps: 16, maxPixels: 4.0e6 },
};

async function start() {
  if (!navigator.gpu) return fail('This page needs WebGPU. Use a current Chrome, Edge or Safari.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return fail('No WebGPU adapter is available on this device.');
  const device = await adapter.requestDevice();
  device.addEventListener('uncapturederror', (e) => console.error('GPU error:', e.error.message));
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  const mobile = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent);
  const qName = params.get('q') || (mobile ? 'low' : 'medium');
  const q = QUALITY[qName] || QUALITY.medium;

  const sim = new WaveSim(device, { nx: q.nx, nz: q.nz, nBodies: 1 });
  const renderer = new Renderer(device, context, format, sim, q);
  const errs = await renderer.compileErrors();
  if (errs.length) console.error(errs.join('\n'));

  const camera = new OrbitCamera();
  const scene = {
    lightPos: [3.3, 1.7, 0.8],
    lightDir: v3.norm([-0.35, -0.85, 0.3]),
    lightRadius: 0.05,
    lightColor: [1150, 1000, 800],
    sunMode: false,
    absorb: [0.34, 0.0565, 0.0092],   // pure water at 650, 550, 450 nm (Pope and Fry 1997), 1/m
    scatter: 0.035,
    skyZenith: [0.25, 0.50, 1.45],
    skyHorizon: [4.2, 2.2, 1.5],
    dispersion: 1,
    exposure: 0.05,
    causticGain: 1,
  };

  const ball = { radius: 0.17, density: 450 };
  function resetBall(pos = [1.5, 0.75, 1.2]) {
    sim.setBody(0, { pos, radius: ball.radius, density: ball.density });
    const vol = (4 / 3) * Math.PI * ball.radius ** 3;
    const mRef = ball.density * vol + 0.5 * 1000 * vol;
    const w = 11;
    sim.setControl(0, { kSpring: mRef * w * w, cSpring: 2 * mRef * w * 0.9, maxForce: mRef * 70, grab: 0 });
  }
  resetBall();

  // ---- sizing ---------------------------------------------------------------
  let scale = 1;
  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const fit = Math.min(1, Math.sqrt(q.maxPixels / (w * h)));
    renderer.resize(w * fit * scale, h * fit * scale);
  }

  function clampCamera() {
    camera.pitch = Math.min(Math.max(camera.pitch, -1.2), 1.5);
    camera.dist = Math.min(Math.max(camera.dist, 0.6), 14);
    for (let i = 0; i < 40; i++) {
      const v = camera.view(1);
      const p = v.camPos;
      const inside = p[0] > 0.06 && p[0] < sim.lx - 0.06 && p[2] > 0.06 && p[2] < sim.lz - 0.06;
      if (inside ? p[1] > -sim.depth + 0.06 : p[1] > sim.rim + 0.06) break;
      camera.pitch += 0.02;
    }
  }

  // ---- input ----------------------------------------------------------------
  const pointers = new Map();
  let drag = null;   // { kind: 'ball' | 'light' | 'orbit', ... }
  let view = camera.view(1);

  const ndc = (e) => {
    const r = canvas.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2];
  };
  const hitSphere = (ray, c, R) => {
    const oc = v3.sub(ray.origin, c);
    const b = v3.dot(oc, ray.dir);
    const h = b * b - (v3.dot(oc, oc) - R * R);
    return h < 0 ? -1 : -b - Math.sqrt(h);
  };
  const hitPlane = (ray, point, normal) => {
    const dn = v3.dot(ray.dir, normal);
    if (Math.abs(dn) < 1e-4) return null;
    const t = v3.dot(v3.sub(point, ray.origin), normal) / dn;
    return t > 0 ? v3.add(ray.origin, v3.scale(ray.dir, t)) : null;
  };
  const bodyPos = (i) => Array.from(sim.bodies.subarray(i * BODY_FLOATS, i * BODY_FLOATS + 3));

  function pointerDown(e) {
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size > 1) { if (drag?.kind === 'ball') sim.setControl(0, { grab: 0 }); drag = { kind: 'orbit' }; return; }
    const ray = camera.ray(view, ...ndc(e));
    const tBall = hitSphere(ray, bodyPos(0), ball.radius * 1.15);
    const tLight = scene.sunMode ? -1 : hitSphere(ray, scene.lightPos, scene.lightRadius * 3.5);
    if (e.button === 0 && tLight > 0 && (tBall < 0 || tLight < tBall)) {
      const n = view.fwd;
      const p = hitPlane(ray, scene.lightPos, n);
      drag = { kind: 'light', normal: n, offset: v3.sub(scene.lightPos, p) };
    } else if (e.button === 0 && tBall > 0) {
      const c = bodyPos(0);
      const p = hitPlane(ray, c, [0, 1, 0]) || c;
      drag = { kind: 'ball', y: c[1], offset: v3.sub(c, p), target: c.slice(), lift: false };
      sim.setControl(0, { target: c, grab: 1 });
    } else {
      drag = { kind: 'orbit' };
    }
  }

  function pointerMove(e) {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const dx = e.clientX - prev.x, dy = e.clientY - prev.y;
    if (pointers.size === 2) {
      // Two fingers: pinch to zoom, drag to orbit.
      const other = [...pointers.entries()].find(([id]) => id !== e.pointerId)[1];
      const d0 = Math.hypot(prev.x - other.x, prev.y - other.y), d1 = Math.hypot(e.clientX - other.x, e.clientY - other.y);
      if (d0 > 1) camera.dist *= d0 / d1;
      camera.yaw -= dx * 0.0025; camera.pitch += dy * 0.0025;
      clampCamera();
    } else if (drag?.kind === 'orbit') {
      camera.yaw -= dx * 0.005; camera.pitch += dy * 0.005;
      clampCamera();
    } else if (drag?.kind === 'light') {
      const ray = camera.ray(view, ...ndc(e));
      const p = hitPlane(ray, v3.sub(scene.lightPos, drag.offset), drag.normal);
      if (p) {
        const t = v3.add(p, drag.offset);
        scene.lightPos = [Math.min(Math.max(t[0], -3), sim.lx + 3), Math.min(Math.max(t[1], 0.3), 5), Math.min(Math.max(t[2], -3), sim.lz + 3)];
      }
    } else if (drag?.kind === 'ball') {
      const ray = camera.ray(view, ...ndc(e));
      const vertical = e.shiftKey || (e.buttons & 2);
      if (vertical) {
        // Move in the vertical plane that faces the camera.
        const n = v3.norm([view.fwd[0], 0, view.fwd[2]]);
        const p = hitPlane(ray, drag.target, n);
        if (p) { drag.target[1] = Math.min(Math.max(p[1], -sim.depth + ball.radius), 2.5); drag.lift = true; }
      } else {
        const p = hitPlane(ray, [0, drag.target[1], 0], [0, 1, 0]);
        if (p) { drag.target[0] = p[0] + drag.offset[0]; drag.target[2] = p[2] + drag.offset[2]; }
      }
      drag.target[0] = Math.min(Math.max(drag.target[0], ball.radius), sim.lx - ball.radius);
      drag.target[2] = Math.min(Math.max(drag.target[2], ball.radius), sim.lz - ball.radius);
      sim.setControl(0, { target: drag.target, grab: drag.lift ? 2 : 1 });
    }
    prev.x = e.clientX; prev.y = e.clientY;
  }

  function pointerUp(e) {
    pointers.delete(e.pointerId);
    if (drag?.kind === 'ball') sim.setControl(0, { grab: 0 });
    drag = pointers.size ? { kind: 'orbit' } : null;
  }

  canvas.addEventListener('pointerdown', pointerDown);
  canvas.addEventListener('pointermove', pointerMove);
  canvas.addEventListener('pointerup', pointerUp);
  canvas.addEventListener('pointercancel', pointerUp);
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    if (drag?.kind === 'ball') {
      drag.target[1] = Math.min(Math.max(drag.target[1] - e.deltaY * 0.0012, -sim.depth + ball.radius), 2.5);
      drag.lift = true;
      sim.setControl(0, { target: drag.target, grab: 2 });
    } else {
      camera.dist *= Math.exp(e.deltaY * 0.001);
      clampCamera();
    }
  }, { passive: false });

  // ---- frame loop -----------------------------------------------------------
  let last = performance.now(), acc = 0, frameIndex = 0, simTime = 0;
  let fpsT = last, fpsN = 0, fps = 0;

  function frame(dtReal) {
    resize();
    acc += Math.min(dtReal, 0.05);
    let n = Math.floor(acc / sim.dt);
    acc -= n * sim.dt;
    n = Math.min(n, 12);
    simTime += n * sim.dt;
    view = camera.view(renderer.width / renderer.height);
    const enc = device.createCommandEncoder();
    sim.step(enc, n);
    renderer.draw(enc, view, scene, simTime, frameIndex++);
    device.queue.submit([enc.finish()]);
    sim.readBodies();
  }

  function loop(now) {
    const dt = (now - last) / 1000;
    last = now;
    frame(dt);
    fpsN++;
    if (now - fpsT > 500) {
      fps = (fpsN * 1000) / (now - fpsT); fpsT = now; fpsN = 0;
      hud.textContent = `${fps.toFixed(0)} fps   ${renderer.width}x${renderer.height}   waves ${sim.nx}x${sim.nz}`;
    }
    requestAnimationFrame(loop);
  }

  window.app = { sim, renderer, camera, scene, device, frame, resetBall, clampCamera, ball, quality: qName };
  clampCamera();
  if (!params.has('manual')) requestAnimationFrame((t) => { last = t; loop(t); });
}

start().catch((e) => { console.error(e); fail(String(e.message || e)); });
