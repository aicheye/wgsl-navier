const { sim } = app;
const out = [];
await run(100); out.push(['settled', await stats()]);
for (let i = 0; i < 150; i++) {
  const t = i / 150;
  sim.setControl(0, { target: [1.5 + 2.0 * t, 0, 1.2 + 0.5 * Math.sin(t * 6.28)], grab: 1 });
  await run(1);
  if (i % 30 === 29) out.push(['drag' + i, await stats()]);
}
sim.setControl(0, { grab: 0 });
await run(20); out.push(['after', await stats()]);
return out;
