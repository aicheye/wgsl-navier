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

URL options: `?q=low|medium|high|ultra` fixes the grid, `?hz=120` the refresh
rate, `?scale=0.5` the render resolution and `?n=2` the steps per frame.
`?free` runs the loop free of the display, `?depth=2` sets how many frames
that loop keeps in flight, `?fresh` ignores the grid kept from the last visit,
`?notime` switches GPU timestamps off, `?r=0.05` sets the ball radius in
metres.

The project's goals and rules are in `CLAUDE.md`.

## How it works

Simulation (`src/fluid.js`), all in compute shaders:

- Incompressible Navier-Stokes for water and air together on a staggered grid,
  with real densities (998 and 1.2 kg/m³) and one pressure field.
- The water volume fraction moves with THINC/SW volume-of-fluid transport in
  flux form with the Weymouth-Yue correction, so volume is conserved and the
  interface stays about one cell wide. One pass follows the water over 2.9
  cells. The pass that moves the ball counts the sub-steps this step needs
  from the fastest velocity the last projection left, on the GPU, so calm
  water takes one sub-step and a splash takes as many as it needs.
- Velocity moves along the flow as momentum over density, both interpolated
  at the point the fluid came from. One such look-up smooths the field: a
  wave 16 cells long lost 4.5% of its height every half period. The error is
  measured by carrying the result back along the same flow and comparing it
  with the field it started from; half of the difference is added back
  (MacCormack; Selle et al. 2008), with the same density-weighted
  interpolation both ways. The corrected value is kept within the eight
  values the first look-up was interpolated from. The same wave now loses
  0.3% per half period.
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
  so it loads none. The coarse levels have the same map: a coarse cell made
  only of plain cells has one unknown and the coefficient 2^level / rhoW.
  The transport leaves rounding errors of 1e-7 in the volume fraction of full
  cells, so a face counts as full of water from 1 - 1e-4 on. Velocity is
  stored as one array per component, so a transport pass along x reads 4
  bytes of velocity per cell instead of 16. The corrected velocity is
  computed inside the pass that builds the pressure system, its only reader,
  and is never stored on its own.
- Momentum and density go to the velocity transport through 16-bit float
  textures, which the GPU can interpolate. Both are rounded to the nearest
  16-bit value in the shader, and the momentum is made from the rounded
  density.
- The resolution changes while the water moves. A second grid of another
  cell size takes over the running state in three compute passes. Volume
  fraction: the exact overlap of every new cell with the old cells, with the
  water inside an old cell placed by the same tanh profile the transport
  uses, so volume is conserved and the interface stays sharp. Velocity:
  momentum over density, interpolated at the new faces as the velocity
  transport interpolates it. Pressure: trilinear, as the first guess of the
  next solve, which also removes the divergence the interpolation left.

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

- Volume: violent motion loses about 1.5e-4 of the water per step, half
  where the transport clips the volume fraction to [0, 1] and half through
  the divergence the two pressure iterations leave. The water is counted
  every step (in two integers, to 1e-10 of the total) and what is missing is
  returned in the next step as a uniform expansion rate of the water. The
  return is exact in total and not local: water lost at a splash comes back
  spread over the whole body. The earlier rule (a rate proportional to the
  loss, at most 1% per second) left the water 0.65% low after a 6 s drag;
  this one leaves it 0.003% low.
- Speed limit: velocities are capped at what the volume transport can follow
  with six sub-steps (17.4 cells per step). The page dispatches the sub-steps
  from a velocity reading one or two frames old, doubled, and for a hand
  speed of 5 m/s while the ball is held; the solver uses as many of them as
  the step needs.
- The corrected velocity transport is limited to the range of the values
  around the point the fluid came from. Where the limit acts, the transport
  is first order as before.
- The hand is a damped spring to the pointer (500 N/m, 30 N s/m, at most
  120 N and 5 m/s). The ball stops dead at a wall instead of bouncing.
- A cell face less than 5% open counts as closed. Open air is held at
  atmospheric pressure instead of being solved.
- The pressure solve stops after two iterations, so each step leaves a
  residual (about 6% of the starting one in a fast drag).
- A change of grid interpolates velocity, which does not conserve momentum
  exactly (the velocity transport has the same property).
- A face whose water fraction is within 1e-4 of 1 gets the density of water,
  an error of at most 0.01% there. 1e-4 is also where the transport stops
  looking for an interface in a cell.
- The velocity transport reads momentum and density with 11 significant
  bits (16-bit floats), rounded to nearest: a relative error of up to 2.4e-4
  per step without a preferred sign.
- The page's rules use numbers that are not physics: it starts on
  128×64×64, a frame's steps may take 80% of the frame, 45 frames a second
  is the least it accepts before it takes a smaller grid, a grid is judged
  after 5 s, and a larger grid is taken when its predicted step fits in 55%
  of a refresh. The rules are in `src/main.js`.
- No surface tension and no viscosity beyond the numerical one.
- Drawing: the surface is the 0.5 level of the volume fraction after a
  3-point smoothing, the brightness of focused light is capped at 24 times
  the unfocused value, and the water absorbs more than clean water does.

## Measured

On an AMD Radeon 760M integrated GPU, headless Chromium. The tank is 1.2 m
long, 0.6 m wide and 0.6 m tall on every grid.

| grid | cells | cell size | one simulation step |
| --- | --- | --- | --- |
| low | 64×32×32 | 1.88 cm | 1.9 ms |
| medium | 96×48×48 | 1.25 cm | 4.4 ms |
| high | 128×64×64 | 0.94 cm | 9.5 ms |
| ultra | 160×80×80 | 0.75 cm | 17.2 ms |

Those are steps of 1/120 s in still water, where every water cell is plain.
The commit before this one reached them only in still water: once the water
moved, rounding in the volume fraction left no cell plain, and a step on the
high grid took 9.7 to 9.9 ms while the ball was dragged. It now takes 7.8 to
9.2 ms in the same drag (`tools/f-motion.js`). The time rises during a long
violent drag, because the water fills with cells that hold some air: after
20 s of it one water cell in five is still plain (`tools/f-kinds.js`). In a
fast drag the residual of the pressure system falls to 0.15, 0.064 and 0.018
of its start after one, two and three iterations on the high grid.

Tried and measured without gain (`tools/f-guess.js`, `tools/f-conv.js`): one
iteration instead of two from a better first guess (the last two pressures
extrapolated, or the combination of the last two or three that is closest to
the solution in the energy norm) leaves 2 to 18 times the residual that two
iterations leave. Trilinear instead of constant interpolation between the
multigrid levels leaves the residual per iteration unchanged.

The page measures nothing before its first frame. It starts on the grid it
ran at the last visit, 128×64×64 on a first visit: 0.26 s after navigation in
Chromium and 0.25 to 0.30 s in Firefox on this GPU. It reads the GPU time of
its own steps and drawing from timestamp queries while it runs. The loop is
paced by the display and draws a frame every m-th refresh, where m is the
smallest number for which the steps fit in 80% of the frame.

- Chromium, 60 Hz, 1280×720: 128×64×64 at 60 frames a second and full
  resolution. A step of 1/60 s takes 8.4 to 8.7 ms, the drawing 1.8 ms.
- Chromium with `?free` (loop not paced by the display): 112 to 116 loops a
  second on 128×64×64, a step 6.5 ms. The commit before reached 75.
- Firefox 161 in a visible 2880×1750 window on a 120 Hz compositor without a
  screen: 128×64×64 at 57 to 60 frames a second (m = 2) and 90% resolution.
  A step takes 8.4 to 10.8 ms, the drawing 4.2 to 4.7 ms at full resolution.
  The commit before ended on 64×32×32 there.

The grid changes only if the device cannot hold 45 frames a second on it at
the lowest drawing resolution, or if the next grid's predicted step fits in
55% of a refresh. The new grid is built beside the running one with its
pipelines compiled one at a time, and takes over the moving water. A change
made by hand between the high grid and the medium or low one (`tools/switch.mjs`,
Chromium, 60 Hz) costs no missed refresh: the longest frame stays 17 ms.

The refresh rate is read from the frames the browser offers while the
pipelines compile, before anything is drawn, and moved to a standard rate
within 4%. Firefox read 120 Hz in three of three runs. Later readings can
only raise it.

This GPU runs a step 1.5 times slower for the first 2.2 to 2.9 s of load:
its memory clock stays at 1600 MHz and then rises to 2800 MHz.

Checks (`npm test`, more in `tools/`):

- Still water stays still: speeds below 0.04 mm/s, volume constant to
  0.0007%.
- First sloshing mode: period 1.4487 s against 1.4448 s analytic. The wave
  loses 2.0% of its amplitude in three periods (2.3% with a step of 1/60 s,
  2.4% on the medium grid). Earlier versions of this file reported 0.4% gain
  instead. That number was two rounding errors cancelling: this GPU rounds
  towards zero when it stores into a 16-bit float texture, which shrank the
  momentum by 2.4e-4 per step on average and the density of water (998
  stored as 997.5) by 5e-4, and velocity is their ratio. Both are now
  rounded to nearest in the shader.
- Added mass of a submerged sphere, from Newton's law: the ball is pushed
  with a known force in still water without gravity, and its acceleration
  gives the mass that moves with it. With the solve converged: 1.009, 0.994
  and 1.002 times the potential-flow value (2/3) pi rho R^3 on the low,
  medium and high grids. With the two iterations the page runs: 1.017, 1.020
  and 1.027. No added-mass constant exists in the code.
- A ball dropped onto the water: the heights of its first three bobs agree
  to 3 mm between steps of 1/120 s and 1/60 s and between the low and medium
  grids. The bobbing loses most of its height in three cycles by making
  waves, and afterwards the ball rides the waves that the tank reflects back.
- A ball dragged by the hand spring follows the same path to 6 mm on four
  combinations of grid and time step after 3 s. With a step of 1/60 s on the
  medium grid the water volume is 0.16% low at that point.
- Changing the grid (`tools/f-adopt.js`): the water volume is the same to
  seven digits before and after a change (259.2013 l), and grows by 0.005%
  over six changes and the 720 steps between them. Still water carried
  through six changes gains speeds of at most 0.6 mm/s per change. A
  sloshing wave carried low, medium, high, medium, low keeps periods of
  1.442 to 1.452 s (1.4485 s without changes). A dragged ball carried
  through six changes ends within 1 mm of where it ends on one grid.

## Limits

- Features smaller than two cells (3.8 cm on the low grid) are not drawn, so
  small bubbles and spray are missing on low and appear on high.
- Waves in the tank last a long time, because nothing but the numerical
  scheme damps them.
- A sphere of exactly the water's density drifts upward at 0.13 m/s² on the
  low grid (0.03 on high): the sphere's volume on the grid differs from the
  exact one by 2%.
- 128×64×64 at more than 100 frames a second is reached only in Chromium's
  free loop at 1280×720 on this GPU. Paced by a 120 Hz display it would need
  a step and a drawing in 8.3 ms together; the step alone takes 6.5 to 9 ms.
- Firefox was tested on a compositor without a screen, not on a physical
  display. A page opened in a background tab starts when it is shown.
- Without GPU timestamps the display-paced loop cannot time its steps. It
  then only lowers the frame rate (m) or the grid when refreshes are missed.
  This path was tested only with `?notime` in Chromium.
- The phone was not tested on this version.
- `src/waves` and `tools/waves` hold an earlier spectral wave solver that the
  page no longer uses.
