# wgsl-navier

Interactive two-phase fluid simulation on WebGPU. A glass tank of water, a ball
you can drag through it, and a lamp you can move. Waves, splashes, the air
cavity behind a plunging ball, the rebound jet and the light patterns on the
floor all come from the solver and the ray tracer. Nothing is scripted or
drawn by hand.

## Run

```
npm install      # only needed for the test tools
npm run dev      # serves the folder, open the printed address
```

Needs a browser with WebGPU. Firefox on Linux has it switched off: open
`about:config`, set `dom.webgpu.enabled` to `true` and reload. Drag the ball or
the lamp. Drag anywhere else to
orbit, and scroll or pinch to zoom.

URL options: `?q=low|medium|high|lite` fixes the grid, `?scale=0.5` fixes the
render resolution, `?r=0.05` sets the ball radius in metres.

## How it works

Simulation (`src/fluid.js`), all in compute shaders:

- Incompressible Navier-Stokes for water and air together on a staggered grid,
  with real densities (998 and 1.2 kg/m³) and one pressure field.
- The water volume fraction moves with THINC/SW volume-of-fluid transport in
  flux form with the Weymouth-Yue correction, so volume is conserved and the
  interface stays about one cell wide.
- Velocity moves with second-order semi-Lagrangian transport of momentum.
- Pressure solves `div((1/rho) grad p) = div(u*) / dt` with multigrid. Coarse
  cells carry separate unknowns for air and water, which keeps the convergence
  rate when a bubble exists (0.25 per cycle against 0.96 for plain multigrid
  in the CPU prototype). The coarsest level uses conjugate gradients inside
  one workgroup.
- Air connected to the top of the tank is found by a bit-packed flood fill and
  held at atmospheric pressure. Enclosed air is solved, so a bubble keeps its
  volume.
- The ball is a rigid body. Its faces are cut out of the grid by area
  fraction, the force on it is the integral of the solved pressure, and its
  mass, gravity and the mouse spring do the rest.

Rendering (`src/render.js`, `src/shaders.js`):

- Each camera ray is marched through the volume fraction field and bent by
  Snell's law at every water/air interface it crosses, with Fresnel reflection
  and total internal reflection. The surface, bubbles and cavities are all
  drawn by this one rule. Glass walls refract and reflect the same way.
- Floor light: a grid of rays from the lamp is traced through the same field.
  Each triangle of neighbouring rays is drawn where it lands with brightness
  (aimed area / landed area). Light reflected by the walls is included. The
  ball's shadow is the set of rays the ball stops.
- Water absorbs red light fastest (0.75, 0.14, 0.07 per metre), which is
  stronger than clean water so the tint shows in a 1 m tank.

One numerical correction is applied: the water gets a uniform expansion rate
of at most 1% per second that cancels volume lost to the unfinished pressure
solve during violent motion.

## Measured

On an AMD Radeon 760M integrated GPU, headless Chromium:

| grid | cells | simulation per frame (2 steps of 1/120 s) |
| --- | --- | --- |
| low | 64×40×32 | 5.5 ms |
| medium | 96×56×48 | 12.4 ms |
| high | 128×80×64 | 33 ms |

Rendering takes 0.9 to 2.2 ms at 1080p. The page times one step at start-up and
picks the largest grid that fits. `lite` takes one step of 1/60 s per frame on
the low grid for slower GPUs.

Checks (`npm test`, more in `tools/`):

- Still water stays still: speeds below 2 mm/s, volume constant to 0.001%.
- First sloshing mode: period 1.337 s against 1.3335 s analytic, amplitude
  0.995 of initial after three periods.
- A rising bubble keeps its volume to 0.3% over 0.2 s.
- A floating ball of density 450 kg/m³ settles with pressure force equal to
  its weight.

## Limits

- Features smaller than two cells (3 cm on the low grid) are not drawn, so
  small bubbles and spray are missing on low and appear on high.
- No surface tension and no viscosity model beyond the numerical one.
- The trailing air cavity needs entry speeds above about 3 m/s. Below that the
  water closes around the ball, which matches the potential-flow estimate for
  this depth.
- Not tested on a phone. The low and lite modes are sized for one from
  desktop measurements.
- `src/waves` and `tools/waves` hold an earlier spectral wave solver that the
  page no longer uses.
