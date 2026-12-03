// The page through a hard drag: frame rate, resolution, step and drawing
// times before it, at its end and 6 s later. An expression for
//   node tools/firefox.mjs --display=wayland-nv --dpr=2 --width=1440 --height=960 --wait=14000 --eval=tools/p-drag.js
// The ball is moved through the solver's control, as the pointer handlers do.
(async () => {
  const app = window.app, sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const med = (a, q = 0.5) => { const s = [...a].sort((x, y) => x - y); return s.length ? +s[Math.floor(q * (s.length - 1))].toFixed(2) : null; };
  const read = () => {
    const c = app.ctl;
    return { hud: document.getElementById('hud').textContent.split('\n')[0], hidden: document.hidden, m: c.m, stepMs: +app.stepMs.toFixed(2),
      drawFixed: +c.drawFixed.toFixed(2), drawPixels: +c.drawPixels.toFixed(2), work10: med(c.works, 0.1), work50: med(c.works), took50: med(c.tooks), why: c.why.slice(-4).join(' ') };
  };
  const out = { still: read() };
  const [lx, ly, lz] = app.sim.size, t0 = performance.now();
  while (performance.now() - t0 < 8000) {
    const t = (performance.now() - t0) / 1000;
    const target = [lx * (0.5 + 0.38 * Math.sin(5.1 * t)), ly * (0.4 + 0.3 * Math.sin(3.7 * t)), lz * (0.5 + 0.3 * Math.sin(4.3 * t))];
    app.sim.setControl(0, { target, grab: 1 });
    await new Promise((r) => requestAnimationFrame(r));
  }
  out.drag = read();
  app.sim.setControl(0, {});
  await sleep(6000);
  out.after = read();
  return JSON.stringify(out);
})()
