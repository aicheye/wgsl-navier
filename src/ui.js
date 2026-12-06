// The page's controls: a status chip that opens the readings, the choice of
// what is drawn, and the scale of the field shown. The elements are in
// index.html; nothing is shown before the first frame.
import { VIRIDIS, SLICE_STOPS, SLICE_KINDS, SLICE_FLOOR, SLICE_PER_OCTAVE } from './shaders.js';

const $ = (id) => document.getElementById(id);
const css = (c) => `rgb(${c.map((v) => Math.round(255 * Math.min(1, Math.max(0, v)))).join(' ')})`;
const viridis = (t) => [0, 1, 2].map((k) => VIRIDIS.reduceRight((acc, c) => c[k] + t * acc, 0));
const ramp = (f) => `linear-gradient(to right, ${Array.from({ length: 9 }, (_, i) => css(f(i / 8))).join(', ')})`;
const RAMPS = {
  one: ramp(viridis),
  two: `linear-gradient(to right, ${css(SLICE_STOPS.low)}, ${css(SLICE_STOPS.mid)}, ${css(SLICE_STOPS.high)})`,
};
// Three significant digits at most, without trailing zeros.
const num = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1).replace(/\.0$/, '') : String(+v.toPrecision(2)));
// A scale ends at 1, 2 or 5 times a power of ten: the first of those at or
// above v.
const roundUp = (v) => { const e = 10 ** Math.floor(Math.log10(v)); return e * [1, 2, 5, 10].find((m) => m * e >= v * 0.999); };
// The smallest end of a scale, per mode (m/s, Pa, 1/s). A scale that followed
// the values all the way down would draw the solver's residual in still water
// in the colours of a flow.
const LEAST = [0, 0.05, 10, 1];
// The planes a cut can lie in, by the axis it is normal to.
const CUTS = [[2, 'side'], [0, 'end'], [1, 'level']];
// How fast simulated time runs against the clock.
const RATES = [[1, '1×'], [1 / 4, '¼×'], [1 / 16, '1⁄16×']];

export function makeUi(canvas, query) {
  const view = { mode: 0, cut: 0, paused: false, range: 1, rate: 1 };
  const stat = $('stat'), info = $('info'), rows = $('rows'), tip = $('tip'), legend = $('legend'), log = $('log');
  const mode = $('mode'), cut = $('cut'), pause = $('pause'), step = $('step'), rate = $('rate');
  let once = false, last = null, shownRange = 0, shownMode = -1, rateNo = 0, report = '';
  const copy = $('copy');
  // The end of each mode's scale, and what it was measured for.
  const ranges = LEAST.slice(); let measured = null;

  // The scale: what the colours of the mode stand for, in the mode's unit.
  const drawLegend = (sim) => {
    if (view.mode === shownMode && view.range === shownRange) return;
    shownMode = view.mode; shownRange = view.range;
    legend.hidden = view.mode === 0;
    cut.hidden = view.mode === 0;
    if (view.mode === 0) return;
    const bar = (lo, hi, kind, what) => `<span>${lo}</span><i style="background:${RAMPS[kind]}"></i><span>${hi}</span><em>${what}</em>`;
    const u = view.range;
    if (view.mode === 1) legend.innerHTML = bar('0', num(u), 'one', 'm/s');
    else if (view.mode === 2) {
      const k = u >= 1000;
      legend.innerHTML = bar('−' + num(k ? u / 1000 : u), '+' + num(k ? u / 1000 : u), 'two', `${k ? 'kPa' : 'Pa'} above still water`);
    } else if (view.mode === 3) {
      legend.innerHTML = bar('−' + num(u), '+' + num(u), 'two', '1/s, normal to the cut');
    } else {
      legend.innerHTML = [['water', 'water'], ['mixed', 'mixed'], ['air', 'solved air'], ['ball', 'ball']]
        .map(([k, name]) => `<b style="background:${css(SLICE_KINDS[k])}"></b><span>${name}</span>`).join('');
    }
  };

  const setMode = (m) => { view.mode = m; view.range = ranges[m] || 1; mode.value = String(m); if (last) drawLegend(last); };
  const setCut = (c) => { view.cut = c % CUTS.length; cut.textContent = 'cut: ' + CUTS[view.cut][1]; };
  const setRate = (r) => { rateNo = r % RATES.length; view.rate = RATES[rateNo][0]; rate.textContent = RATES[rateNo][1]; rate.setAttribute('aria-pressed', String(rateNo > 0)); };
  const setPaused = (p) => {
    view.paused = p;
    pause.textContent = p ? 'Run' : 'Pause';
    pause.setAttribute('aria-pressed', String(p));
    step.hidden = !p;
  };
  mode.addEventListener('change', () => { setMode(Number(mode.value)); mode.blur(); });
  cut.addEventListener('click', () => setCut(view.cut + 1));
  rate.addEventListener('click', () => setRate(rateNo + 1));
  pause.addEventListener('click', () => setPaused(!view.paused));
  step.addEventListener('click', () => { once = true; });
  stat.addEventListener('click', () => {
    tip.remove();
    info.hidden = !info.hidden;
    stat.setAttribute('aria-expanded', String(!info.hidden));
  });
  // The readings and everything the page noted, as text for a report.
  copy.addEventListener('click', () => {
    const done = (text) => { copy.textContent = text; setTimeout(() => { copy.textContent = 'Copy readings'; }, 2000); };
    (navigator.clipboard ? navigator.clipboard.writeText(report) : Promise.reject()).then(() => done('Copied'), () => done('Could not copy'));
  });
  // The hint goes when the tank is first touched.
  canvas.addEventListener('pointerdown', () => tip.remove(), { once: true });
  addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.target instanceof HTMLSelectElement) return;
    if (e.key >= '1' && e.key <= '5') setMode(Number(e.key) - 1);
    else if (e.key === 'c') setCut(view.cut + 1);
    else if (e.key === 't') setRate(rateNo + 1);
    else if (e.key === ' ') { e.preventDefault(); setPaused(!view.paused); }
    else if (e.key === '.') { if (view.paused) once = true; }
    else if (e.key === 'h') document.body.classList.toggle('bare');
  });
  if (query.get('ui') === '0') document.body.classList.add('bare');
  setCut(0); setPaused(false); setRate(0);

  return {
    view,
    setMode, setCut, setPaused, setRate,
    // True once for each press of Step.
    takeStep() { const t = once; once = false; return t; },
    // Each frame: the scale of the mode shown ends where 98 in 100 of the
    // cut's cells of water lie below (renderer.hist counts them every few
    // frames), rounded up to 1, 2 or 5 times a power of ten so that the
    // numbers of the legend stand still. It goes up at once and comes down
    // when that value has fallen below 0.4 of it.
    frame(sim, renderer) {
      last = sim;
      const h = renderer.hist, m = view.mode;
      if (h && h !== measured && h.mode === m && h.axis === CUTS[view.cut][0]) {
        measured = h;
        const total = h.bins.reduce((a, b) => a + b, 0);
        if (total > 0) {
          let k = 0, sum = h.bins[0];
          while (sum < 0.98 * total) sum += h.bins[++k];
          const v = Math.max(LEAST[m], SLICE_FLOOR[m] * 2 ** ((k + 1) / SLICE_PER_OCTAVE));
          if (v > ranges[m] || v < 0.4 * ranges[m]) ranges[m] = roundUp(v);
        }
      }
      if (m > 0 && m < 4) view.range = ranges[m];
      drawLegend(sim);
    },
    // What the renderer draws over the picture, or null.
    cut(sim) {
      if (view.mode === 0) return null;
      const axis = CUTS[view.cut][0], size = sim.size[axis], dx = sim.grid.dx;
      // Through the ball's centre, in the middle of the cell that holds it.
      const at = sim.nBodies > 0 ? sim.bodies[axis] : size / 2;
      const cell = Math.min(sim.grid[['nx', 'ny', 'nz'][axis]] - 1, Math.max(0, Math.floor(at / dx)));
      return { mode: view.mode, axis, plane: (cell + 0.5) * dx, range: view.range };
    },
    // The chip, and the readings when they are open. r: see main.js.
    show(r) {
      document.body.classList.add('ready');
      const g = r.sim.grid;
      stat.textContent = `${view.paused ? 'paused' : r.fps.toFixed(0) + ' fps'} · ${g.nx}×${g.ny}×${g.nz}`;
      if (info.hidden) return;
      const b = r.sim.bodies, len = (i) => Math.hypot(b[i], b[i + 1], b[i + 2]);
      const fast = r.sim.maxSpeed || 0, dt = r.sim.opts.dt;
      const list = [
        ['display', `${r.hz} Hz${r.every > 1 ? `, a frame every ${r.every} refreshes` : ''}`],
        ['cells', `${(g.nx * g.ny * g.nz).toLocaleString('en-US')} of ${num(g.dx * 1000)} mm`],
        ['picture', `${Math.round(r.scale * 100)}% of the screen's pixels each way`],
        ['step', `${r.stepMs > 0 ? num(r.stepMs) + (r.timed ? ' ms on the GPU' : ' ms, from the frames\' times') : 'not timed yet'}, ${r.steps} a frame`],
        ['time step', `${num(dt * 1000)} ms${r.limited ? ', shorter than the frame allows: time runs slow' : ''}, ${r.sim.dispatched || 1} transport ${r.sim.dispatched > 1 ? 'passes' : 'pass'}`],
        ['fastest face', `${num(fast)} m/s, ${num(fast * dt / g.dx)} cells a step`],
        ['ball', `${num(len(4))} m/s, ${num(len(8))} N from the water`],
        ['time', `${r.time.toFixed(1)} s simulated${view.rate < 1 ? `, at ${RATES[rateNo][1]} of the clock` : ''}`],
        ['GPU', `${r.gpu}, ${r.timed ? 'with' : 'without'} timestamps`],
        ['stalls', r.stalls.length ? `${r.stalls.length} in the last minute, the longest ${(Math.max(...r.stalls.map((v) => v[1])) / 1000).toFixed(1)} s` : 'none in the last minute'],
      ];
      rows.innerHTML = list.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
      // What the page did, newest first, with how long ago.
      const ago = (t) => { const v = (r.now - t) / 1000; return v < 90 ? `${v.toFixed(0)} s` : `${(v / 60).toFixed(0)} min`; };
      log.hidden = r.events.length === 0;
      const lines = r.events.slice().reverse().map(([t, text]) => `${ago(t)} ago: ${text}`);
      log.textContent = lines.slice(0, 8).join('\n');
      report = [...list.map(([k, v]) => `${k}: ${v}`), `page: ${location.search || 'no options'}, open for ${ago(0)}`, navigator.userAgent, ...lines].join('\n');
    },
  };
}
