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

URL options: `?q=low|medium|high|ultra` fixes the grid, `?cap` ties the loop to
the display's refresh (with `?n=2` steps per refresh), `?free` runs the loop
free of the refresh, `?depth=2` sets how many frames the free loop keeps in
flight, `?scale=0.5` fixes the render resolution, `?r=0.05` sets the ball
radius in metres.

The project's goals and rules are in `CLAUDE.md`.

## How it works

Simulation (`src/fluid.js`), all in compute shaders:

- Incompressible Navier-Stokes for water and air together on a staggered grid,
  with real densities (998 and 1.2 kg/m³) and one pressure field.
- The water volume fraction moves with THINC/SW volume-of-fluid transport in
  flux form with the Weymouth-Yue correction, so volume is conserved and the
  interface stays about one cell wide.
- Velocity moves with second-order semi-Lagrangian transport of momentum.
- Pressure solves `div((1/rho) grad p) = div(u*) / dt` by conjugate gradients.
  The preconditioner is one symmetric multigrid V-cycle on the same matrix:
  red-black Gauss-Seidel, two sweeps down and two up in mirrored order. Coarse
  cells carry separate unknowns for air and water, which keeps the convergence
  rate when a bubble exists. The coarsest level runs conjugate gradients
  inside one workgroup. A step runs two iterations starting from the last
  step's pressure.
- Air connected to the top of the tank is found by a bit-packed flood fill and
  held at atmospheric pressure. Enclosed air is solved, so a bubble keeps its
  volume.
- The ball and the water are one linear system. Newton's law for the ball,
  `M dV = dt F_ext + integral of p over its surface`, is substituted into the
  pressure equation, which removes the ball's velocity as an unknown and
  leaves `S = A + (dx^3 / M) G G^T`: the water's matrix A plus a term of rank
  three, where G holds the closed area of each cell face. S is symmetric and
  positive definite, so the same conjugate gradients solve it, with two small
  sums over the cells near the ball per iteration. The ball's new velocity is
  read from the converged pressure. Buoyancy, added mass, wave damping of a
  bobbing ball and the suction of a cavity are not modelled separately. They
  are this solve.
- The ball's surface is free-slip. A face cut by the ball carries the water's
  own velocity on its open part and the ball's velocity on the closed part;
  the flux through the face is the area-weighted sum, and only that flux
  enters the divergence.
- Memory layout: the solver's vectors are stored by colour (all cells with
  even x + y + z, then the odd ones), so a red-black sweep writes a dense
  half of the array. A two-bit map marks each cell as open air, plain water,
  other, or inside the ball. A plain water cell has six equal coefficients,
  so it loads none.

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

## What is not first principles

Listed so that none of it is hidden. Each item is a number or rule that does
not come from the equations.

- Volume: the water gets a uniform expansion rate of at most 1% per second
  that cancels volume lost to the unfinished pressure solve in violent motion.
- Speed limit: velocities are capped at what the volume transport can follow
  (2.9 cells per sub-step, sub-steps chosen from the fastest velocity).
- The hand is a damped spring to the pointer (500 N/m, 30 N s/m, at most
  120 N and 5 m/s). The ball stops dead at a wall instead of bouncing.
- A cell face less than 5% open counts as closed. Open air is held at
  atmospheric pressure instead of being solved.
- The pressure solve stops after two iterations, so each step leaves a
  residual (about 6% of the starting one in a fast drag).
- Start-up timing runs 250 ms of steps before the ones it times, so that the
  GPU has raised its clock speed. 250 ms is a guess that covers the 75 to
  100 ms measured on a Radeon 760M.
- No surface tension and no viscosity beyond the numerical one.
- Drawing: the surface is the 0.5 level of the volume fraction after a
  3-point smoothing, the brightness of focused light is capped at 24 times
  the unfocused value, and the water absorbs more than clean water does.

## Measured

On an AMD Radeon 760M integrated GPU, headless Chromium. The tank is 1.2 m
long, 0.6 m wide and 0.6 m tall on every grid.

| grid | cells | cell size | one simulation step |
| --- | --- | --- | --- |
| low | 64×32×32 | 1.88 cm | 1.8 ms |
| medium | 96×48×48 | 1.25 cm | 4.1 ms |
| high | 128×64×64 | 0.94 cm | 9.5 ms |
| ultra | 160×80×80 | 0.75 cm | 18.3 ms |

Two commits earlier the same steps took 2.6, 7.0, 17.4 and 31.9 ms. In a fast
drag the residual of the pressure system falls to 0.18, 0.056 and 0.011 of its
start after one, two and three iterations on the medium grid (0.13, 0.064,
0.019 on high), at 1.4 ms and 3.2 ms per iteration.

At start-up the page measures the display's refresh rate, then times one step
on each grid from the smallest up, with GPU timestamp queries where the
browser has them, and keeps the finest grid whose step fits in 55% of a
refresh. This takes 2.8 s in Chromium on this GPU. The loop then runs free:
one step and one drawing, again as soon as the GPU has finished. The step
length is the measured loop time, so simulated time is real time, and the
frame rate shown is real throughput. Drawn at 1280×720 on this GPU that is
the high grid at 77 fps, the medium grid at 172 fps and the low grid at
381 fps. The display shows the newest frame at each refresh, so extra loops
shorten the time step and the input delay but are not extra pictures.

Firefox reports finished GPU work on a 100 ms timer, so there the loop is
paced by the display's frames instead. Firefox 161 in a visible 2880×1750
window on a 120 Hz compositor without a screen: the medium grid at 120 fps,
drawn at 59% to 100% of full resolution over five runs.

Checks (`npm test`, more in `tools/`):

- Still water stays still: speeds below 0.04 mm/s, volume constant to
  0.0002%.
- First sloshing mode: period 1.4487 s against 1.4448 s analytic, amplitude
  1.004 of initial after six periods. With a step of 1/60 s: 1.4485 s and
  0.989.
- Added mass of a submerged sphere, from Newton's law: the ball is pushed
  with a known force in still water without gravity, and its acceleration
  gives the mass that moves with it. With the solve converged: 1.009, 0.994
  and 1.002 times the potential-flow value (2/3) pi rho R^3 on the low,
  medium and high grids. With the two iterations the page runs: 1.016, 1.019
  and 1.027. No added-mass constant exists in the code.
- A ball dropped onto the water: the heights of its first three bobs agree
  to 3 mm between steps of 1/120 s and 1/60 s and between the low and medium
  grids. The bobbing loses most of its height in three cycles by making
  waves, and afterwards the ball rides the waves that the tank reflects back.
- A ball dragged by the hand spring follows the same path to 6 mm on four
  combinations of grid and time step after 3 s. With a step of 1/60 s on the
  medium grid the water volume is 0.16% low at that point.

## Limits

- Features smaller than two cells (3.8 cm on the low grid) are not drawn, so
  small bubbles and spray are missing on low and appear on high.
- Waves in the tank last a long time, because nothing but the numerical
  scheme damps them.
- A sphere of exactly the water's density drifts upward at 0.13 m/s² on the
  low grid (0.03 on high): the sphere's volume on the grid differs from the
  exact one by 2%.
- Firefox was tested on a compositor without a screen, not on a physical
  display. A page opened in a background tab waits until it is shown.
- A grid whose step time is within about 1% of the budget is chosen on some
  loads and not on others (the high grid on this GPU at 60 Hz).
- `src/waves` and `tools/waves` hold an earlier spectral wave solver that the
  page no longer uses.
