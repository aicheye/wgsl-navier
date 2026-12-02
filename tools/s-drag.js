// Plunge with the mouse spring: lift, push down, sweep. Side view.
const side = () => { app.camera.pitch = 0.1; app.camera.yaw = 0.25; app.camera.dist = 1.55; app.camera.target = [0.48, 0.22, 0.24]; };
side();
const sim = app.sim;
const go = async (target, frames) => { sim.setControl(0, { target, grab: 1 }); await run(frames); };
await go([0.48, 0.5, 0.24], 40);
let n = 0;
const tag = globalThis.tag || 'd';
for (const f of [6, 3, 3, 3, 3, 4, 6]) { await go([0.48, 0.09, 0.24], f); await snap(`${tag}-${n++}`); }
for (const f of [5, 5, 6]) { await go([0.2, 0.12, 0.24], f); await snap(`${tag}-${n++}`); }
for (const f of [5, 6, 8]) { await go([0.78, 0.2, 0.24], f); await snap(`${tag}-${n++}`); }
