// Default view at rest, then a plunge with the mouse spring: lift, push down,
// sweep. Side view.
const sim = app.sim, [LX, , LZ] = sim.size, cx = LX / 2, cz = LZ / 2;
const tag = globalThis.tag || 'd';
await run(150);
await snap(`${tag}-rest`);
app.camera.pitch = 0.1; app.camera.yaw = 0.25; app.camera.dist = 1.9; app.camera.target = [cx, 0.25, cz];
const go = async (target, frames) => { sim.setControl(0, { target, grab: 1 }); await run(frames); };
await go([cx, 0.52, cz], 40);
let n = 0;
for (const f of [6, 3, 3, 3, 3, 4, 6]) { await go([cx, 0.09, cz], f); await snap(`${tag}-${n++}`); }
for (const f of [5, 5, 6]) { await go([cx - 0.35, 0.12, cz], f); await snap(`${tag}-${n++}`); }
for (const f of [5, 6, 8]) { await go([cx + 0.35, 0.22, cz], f); await snap(`${tag}-${n++}`); }
sim.setControl(0, {});
await run(60);
await snap(`${tag}-after`);
