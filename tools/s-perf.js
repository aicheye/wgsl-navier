const d = app.device;
app.sim.setBody(0, { pos: [0.48, 0.42, 0.24], radius: 0.055, density: 900, vel: [0, -2.5, 0] });
await run(30);
const timeIt = async (label, fn, n = 40) => {
  for (let i = 0; i < 3; i++) fn(); await d.queue.onSubmittedWorkDone();
  const t0 = performance.now();
  for (let i = 0; i < n; i++) fn();
  await d.queue.onSubmittedWorkDone();
  console.log(label, ((performance.now() - t0) / n).toFixed(2), 'ms');
};
await timeIt('sim 2 steps + render', () => app.frame(1 / 60));
await timeIt('render only', () => app.frame(0));
app.camera.pitch = 0.08; app.camera.yaw = 0.2;
await timeIt('render only, side view', () => app.frame(0));
app.camera.pitch = 0.75; app.camera.yaw = -0.5; app.camera.dist = 1.0;
await timeIt('render only, close view', () => app.frame(0));
