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
the display's refresh (with `?n=2` steps per refresh), `?scale=0.5` fixes the render
resolution, `?r=0.05` sets the ball radius in metres.

The project's goals and rules are in `CLAUDE.md`.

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
- The ball and the water are one linear system. The pressure equation carries
  the ball's unknown velocity on the closed part of every cell face, and the
  ball obeys Newton's law with the integral of that same pressure. Because the
  system is linear in the change of ball velocity dV, the multigrid solves four
  right-hand sides at once in vec4 arithmetic: the pressure p0 for an
  unchanged ball velocity, and the responses q_x, q_y, q_z to a unit change
  along each axis. Then `(M + Ma) dV = dt F_ext + force(p0)` with
  `Ma = surface integral of q`, a 3×3 added-mass matrix that the solve
  returns for the ball's current position, and `p = p0 - dV . q`. Buoyancy,
  added mass, wave damping of a bobbing ball and the suction of a cavity are
  not modelled separately. They are this solve.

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
- No surface tension and no viscosity beyond the numerical one.
- Drawing: the surface is the 0.5 level of the volume fraction after a
  3-point smoothing, the brightness of focused light is capped at 24 times
  the unfocused value, and the water absorbs more than clean water does.

## Measured

On an AMD Radeon 760M integrated GPU, headless Chromium. The tank is 1.2 m
long, 0.6 m wide and 0.6 m tall on every grid.

| grid | cells | cell size | one simulation step |
| --- | --- | --- | --- |
| low | 64×32×32 | 1.88 cm | 2.6 ms |
| medium | 96×48×48 | 1.25 cm | 6.9 ms |
| high | 128×64×64 | 0.94 cm | 17.4 ms |
| ultra | 160×80×80 | 0.75 cm | 31.9 ms |

At start-up the page measures the display's refresh rate and the time of one
step, and picks the finest grid whose step fits in 55% of a refresh. The loop
then runs free: one step and one drawing, again as soon as the GPU has
finished. The step length is the measured loop time, so simulated time is real
time, and the frame rate shown is real throughput. On this GPU that is the
medium grid at 100 fps and the low grid at 209 fps, drawn at 1280×720. The
display shows the newest frame at each refresh, so extra loops shorten the
time step and the input delay but are not extra pictures.

Checks (`npm test`, more in `tools/`):

- Still water stays still: speeds below 0.2 mm/s, volume constant to 0.0003%.
- First sloshing mode: period 1.449 s against 1.4448 s analytic, amplitude
  1.002 of initial after six periods. With a step of 1/60 s: 1.4505 s and
  0.981.
- Added mass of a submerged sphere, read from the coupled solve: 0.998, 1.003
  and 1.001 times the potential-flow value (2/3) pi rho R^3 on the low, medium
  and high grids. No added-mass constant exists in the code.
- A ball dropped onto the water: the heights of its successive bobs agree to
  2 mm between steps of 1/120 s and 1/60 s and between the low and medium
  grids. The bobbing loses most of its height in three cycles by making
  waves, and afterwards the ball rides the waves that the tank reflects back.
  Steps of random length between 0.5 and 1.7 times 1/120 s give the same
  heights to 1 mm.
- A ball dragged at 2 m/s follows the same path to 5 mm on four combinations
  of grid and time step after 1.5 s.

## Limits

- Features smaller than two cells (3.8 cm on the low grid) are not drawn, so
  small bubbles and spray are missing on low and appear on high.
- Waves in the tank last a long time, because nothing but the numerical
  scheme damps them.
- A sphere of exactly the water's density drifts upward at 0.13 m/s² on the
  low grid (0.03 on high): the sphere's volume on the grid differs from the
  exact one by 2%.
- Start-up measurement in Firefox was not tested in a visible window.
- `src/waves` and `tools/waves` hold an earlier spectral wave solver that the
  page no longer uses.
