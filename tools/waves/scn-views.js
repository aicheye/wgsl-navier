// Stir the water, then photograph it from several viewpoints.
const { sim, camera } = app;
await run(80);
for (let i = 0; i < 200; i++) {
  const t = i / 200;
  sim.setControl(0, { target: [1.2 + 2.2 * t, 0, 1.2 + 0.6 * Math.sin(t * 9.4)], grab: 1 });
  await run(1);
}
sim.setControl(0, { grab: 0 });
await run(30);
const cam = (o) => { Object.assign(camera, o); app.clampCamera(); };
await snap('v-default');
cam({ yaw: 0.2, pitch: 0.16, dist: 4.2, target: [2.6, 0.0, 1.2] }); await snap('v-low');
cam({ yaw: 1.2, pitch: 1.35, dist: 5.2, target: [2.4, -0.3, 1.2] }); await snap('v-top');
cam({ yaw: 2.5, pitch: 0.4, dist: 2.2, target: [3.2, -0.1, 1.2] }); await snap('v-close');
cam({ yaw: 0.9, pitch: -0.25, dist: 1.6, target: [2.4, -0.45, 1.2] }); await snap('v-under');
