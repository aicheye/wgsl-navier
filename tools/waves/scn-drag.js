// Drop the ball, then drag it along the pool; snapshots at several moments.
const { sim, camera } = app;
await run(100);
sim.setControl(0, { target: [1.5, 0, 1.2], grab: 1 });
for (let i = 0; i < 150; i++) {
  const t = i / 150;
  sim.setControl(0, { target: [1.5 + 2.0 * t, 0, 1.2 + 0.5 * Math.sin(t * 6.28)], grab: 1 });
  await run(1);
}
sim.setControl(0, { grab: 0 });
await run(20);
