// Still water must stay still.
const { Fluid, device, run, stats, brief, print, flags } = ctx;
const sim = new Fluid(device, { nBodies: 0, cycles: +(flags.CYCLES || 2) });
print('levels', sim.levels.map((L) => [L.nx, L.ny, L.nz].join('x')).join(' '));
print('t=0', brief(await stats(sim)));
for (const n of [1, 7, 52, 180]) { await run(sim, n); print('steps+' + n, brief(await stats(sim))); }
