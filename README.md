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

The orbit turns at the rate at which the fastest point of the tank in view
moves across the screen as fast as the pointer, taken when the drag starts.
At the starting view that is 2.4 mrad per pixel on a 1500 by 900 window and
7.5 on an upright phone (390 by 760): a quarter turn for a drag of 0.43 and
0.53 of the width. The page had 6 mrad per pixel on every screen, at which
the near corner of the tank moved 2.8 times as fast as the pointer on a
window 1000 pixels tall. three.js and model-viewer turn 2π per height of the
view (7.0 mrad per pixel at 900 pixels) and Babylon.js 1 mrad per pixel.

URL options: `?q=low|medium|high|ultra` fixes the grid, `?hz=120` the refresh
rate, `?scale=0.5` the render resolution and `?n=2` the steps per frame.
`?free` runs the loop free of the display, `?depth=2` sets how many frames
that loop keeps in flight, `?fresh` ignores the grid kept from the last visit,
`?notime` switches GPU timestamps off, `?r=0.05` sets the ball radius in
metres. `?tank=0.9` sets the length of the tank in metres (0.6 to 1.2), keeping its
proportions and the grid, so the cells shrink with it: 0.70 cm on 128×64×64
at 0.9 m against 0.94 cm at 1.2 m.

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
  (MacCormack; Selle et al. 2008). The corrected value is kept within the
  eight values the first look-up was interpolated from. Two rules apply at
  a jump in density, where a difference between two look-ups is not an
  error of interpolation. The difference is measured twice, with the back
  look-up weighted by mass and unweighted, and the smaller of the two is
  used (none when they differ in sign): weighted by mass, a face of the
  lighter fluid gets the heavier fluid's velocity back however short the
  path, and unweighted, a face of the heavier fluid gets the lighter
  fluid's velocity mixed in. And the correction counts as momentum of the
  mass it was measured on, so a face keeps the share of it that belongs to
  mass still there after the transport. The same wave now loses 2.7% per
  half period (1.1% without the two rules; see the dam break below for
  what they remove).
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
- The open part of a face is the exact area of the face's square outside the
  circle in which the sphere meets the face's plane. The fluid volume of a
  cut cell follows from its six face areas by the divergence theorem. Both
  are computed once a step for a box of cells around the ball and kept in a
  3D texture that every pass reads, so the two cells that share a face use
  one number for it.
- The volume fraction is the water's share of the fluid in a cell, not of
  the cell. Near the ball the transport moves water with the fluid's part of
  each face flux and divides by the fluid volume the cell has after the
  sub-step, so the ball displaces water by taking volume and no water is
  created or lost at its surface: a ball towed through a tank full of water
  leaves every cell at exactly 1.
- The density of a face is the water inside the face's control volume (the
  two half cells it joins), with the water placed inside each cell by the
  tanh profile the transport uses. A flat surface anywhere in a cell then
  has the hydrostatic pressure of its true height.
- The solve takes the pressure of a cell at its centre and sums it over the
  closed face areas as the force on the ball, but the piece of the hull
  inside a cell is not at the centre. Between the two the pressure changes
  by the density times (gravity minus the fluid's acceleration) times the
  distance. Gravity's part of that is integrated over each piece: by the
  divergence theorem it is g times (the mass of fluid the ball's part of the
  cell displaces, minus the half cell of fluid that each closed face area
  already carries in the solve). The two halves of a cell, below and above
  its centre, have the densities the face densities are made from. Without
  this term the lift on a floating sphere 7.5 cells in radius was off by
  -0.46% to +0.30% depending on where the sphere sat in a cell, and its
  change with height by 12% either way, which made the period of a small
  bob depend on the water level within a cell by -3% to +3%. With it the
  lift on a sphere in still water is within 0.01% at every height
  (computed from the same geometry outside the solver), and a 9 mm drop
  has its fourth turning point at 1.986 to 1.998 periods at four water
  levels (`tools/f-heave.js --H=0.03 --DEPTH=0.9`, `0.906`, `0.91`,
  `0.914`; it was 1.944 to 2.059).
- Memory layout: the solver's vectors are stored by colour (all cells with
  even x + y + z, then the odd ones), so a red-black sweep writes a dense
  half of the array. A two-bit map marks each cell as open air, plain water,
  other, or inside the ball. A plain water cell has six equal coefficients,
  so it loads none. The coarse levels have the same map: a coarse cell made
  only of plain cells has one unknown and the coefficient 2^level / rhoW.
  Their vectors are stored by colour too, with the water values apart from
  the air values, so a plain cell moves 4 bytes per value. Momentum and
  density of a face sit in one texel, so a velocity look-up is one sample
  per component. In a step of two iterations the second V cycle writes into
  the array the search direction used, and no vector is copied.
- After violent motion most water cells hold a trace of air (a fraction of
  1e-5 to 1e-2, left by bubbles smaller than a cell) and are not plain. The
  preconditioner has a second map in which a face whose coefficient is
  within 10% of water's counts as a water face, in its smoother and its
  coarse levels alike, so it is the multigrid cycle of one symmetric matrix
  close to the system's. Conjugate gradients solve the system with the
  coefficients as they are, so this changes how fast the residual falls and
  not what it falls towards.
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
  drawn by this one rule.
- The tank is four panes of 10 mm float glass (index 1.52) on a tiled table.
  Every camera ray and every lamp ray obeys Snell's and Fresnel's laws at each
  face of the glass, with water or air against the inner face as the
  simulation has it. Light that enters a pane beyond the critical angle runs
  along it by total internal reflection, which is what lights the edges.
- Light is absorbed along its path at three wavelengths (611, 549 and 464 nm,
  the display's red, green and blue). Water: 0.265, 0.0554 and 0.0101 per
  metre, from Pope and Fry's 1997 table for pure water. Glass: 10.7, 5.0 and
  4.6 per metre, which gives the green edges.
- The lamp is a sphere of 18 mm radius. Its radiance follows from the same
  intensity that lights the floor, so its image in the water, the glass and
  the ball has the brightness that belongs to it.
- Floor light: lamp rays are traced through the same field from four points
  on the lamp. Each triangle of neighbouring rays is drawn where it lands
  with the energy it carries. Light the walls reflect is folded back into the
  tank, including light reflected by two walls. The ball's shadow is the set
  of rays the ball stops, and its soft edge comes from the lamp's size.
- Light on the ball: the same rays, in a second batch of 128×128 aimed at
  the part of the floor grid whose rays met the ball, so the batch follows
  the ball and the lamp without a search. The rays are drawn on a map of the
  ball (the whole sphere on a disc, equal in area). A triangle of rays gives
  the irradiance across the rays; each texel of the map takes it times the
  cosine to its normal and times what the ball's coat lets in at that angle.
  The ball therefore carries the caustics of the surface above it, the
  water's absorption, the shadow of a splash, and, half out of the water,
  the two kinds of light on its two parts.
- The table beside the tank is lit along the straight line to the lamp. The
  line is followed back through the pane and the tank: it carries what the
  glass lets through if it meets only air, and nothing if it meets water,
  the ball, the rim or an edge of the glass. That gives the shadow of the
  water body around the foot of the tank, the lighter zone seen through the
  glass above the waterline, and the shadow lines of the rim and corners.
- The room is one description (pale walls and ceiling, no visible lights),
  used for what is seen and reflected and, integrated over directions, for
  the ambient light on the table and the ball.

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
- The hand is a damped spring to the pointer with a strength of 120 N and a
  top speed of 5 m/s. Two rules give the rest: the spring reaches the
  hand's strength when the ball is one radius from the pointer (1846 N/m
  for the page's ball), and the damper is critical for the ball's mass
  (65 N s/m), the fastest approach in air that does not pass the pointer.
  The strength, the top speed and "one radius" are chosen. The damper's
  force is part of the solve of ball and water: it belongs to the velocity
  the step ends with, so the ball has the inertia M + dt c there.
  `tools/f-hand.js` (low grid, the pointer reported once per 1/60 s at
  uneven times and rounded to 2 mm) measures how the ball follows:

  | | hand before (500 N/m, 30 N s/m) | now |
  |---|---|---|
  | pointer jumps 0.1 m under water: ball passes it by, is within 10 mm after | 7 mm, 0.18 s | 7 mm, 0.08 s |
  | pointer goes 0.05 m back and forth at 2 Hz (0.63 m/s, 7.9 m/s²): ball's fastest, largest acceleration | 0.57 m/s, 7.7 m/s² | 0.68 m/s, 9.9 m/s² |
  | pointer goes down at 2 m/s into the water: ball's speed when it touches, when it is under | 1.37, 1.37 m/s | 2.21, 1.99 m/s |
  | the same at 4 m/s | 2.50, 1.51 m/s | 3.63, 3.43 m/s |

  A damper on the ball's velocity relative to the pointer's (one commit)
  followed a steady pointer without lag, but the ball ran 20% faster than
  a pointer moving back and forth (0.76 m/s, 12.0 m/s² in the second row).
  The ball stops dead at a wall instead of bouncing.
- Open air is held at atmospheric pressure instead of being solved.
- The transport places the water inside a cell with a tanh profile of
  steepness 2.3 per cell (the usual value for THINC).
- The ball's cut: the piece of the sphere inside a cut cell is given the
  area of the spherical cap with the same vector area when the cell's fluid
  volume is computed. Summed over a sphere of 7.5 cells radius the volumes
  are 1.2e-4 low. A cell with less than 1e-3 of fluid keeps the water
  fraction it had, because there is no fluid volume to divide by.
- The hull force includes gravity's part of the pressure change between a
  cell's centre and the hull, and not the part from the fluid's
  acceleration, which is not known before the solve. It divides the ball's
  volume in a cell between the cell's two halves as a cross-section that is
  quadratic in height would (half each, plus or minus an eighth of the
  difference of the closed areas above and below), and gives each half one
  density. Both are exact for a cell full of water and approximate where
  the water surface crosses a cut cell.
- The velocity transport needs the fluid's velocity inside the ball next to
  its surface. A closed face takes the velocity at its mirror image in the
  surface with the normal part reversed and the tangential part scaled by
  (2R - r) / r, which continues the flow without vorticity at the wall.
  Faces deeper than half the radius take the ball's velocity. This is a
  continuation of the field and not a solution inside the ball.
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
- The preconditioner's 10% is not physics either: it was chosen as the value
  with the most digits of residual per millisecond among 1%, 10%, 30% and
  100%, and it does not enter the solution.
- The page's rules use numbers that are not physics: it starts on
  128×64×64, a frame's steps may take 80% of the frame, the steps and the
  drawing together 90% of it before the drawing resolution drops, the
  resolution moves when the one that fits is 6% or more away, three
  dropped frames in 240 or one uneven frame in ten lower it by a tenth
  for 20 s, 45 frames a second
  is the least it accepts before it takes a smaller grid, a grid is judged
  after 5 s, and a larger grid is taken when its predicted step fits in 55%
  of a refresh. The rules are in `src/main.js`.
- No surface tension and no viscosity beyond the numerical one.
- Drawing follows one ray per pixel. At an interface the reflected ray is
  followed when it carries more than 10% (50% at the tank side of the
  glass); the other branch is added only where it leaves for the room.
- A ray is followed over 8 surface events, 12 glass faces and 32 reflection
  pairs inside a pane (2% of the light is left after those). Past that,
  glass rays are black and tank rays get the mean radiance of the lit floor,
  so pane edges seen end-on are darker than real ones.
- The lamp is four points plus a Gaussian that assumes a flat surface. A
  triangle of lamp rays is taken to land on no less than one texel of the
  floor map (2.3 mm on the high grid), which bounds the brightness of a
  focus. This replaces the earlier cap at 24 times the unfocused value.
- The table beside the tank takes the lamp's light along straight lines
  only, so light that crosses the water and leaves through a pane is
  missing there. With the lamp above the tank and a still surface none
  leaves. Waves send some out, and so does a lamp held beside the tank. The
  lamp's size is a Gaussian there, the waterline's shadow is as soft as the
  volume fraction at the glass, and a splash inside the tank casts a
  hard-edged shadow.
- The ball takes no light from the floor: its underside has the room's
  ambient light only. Ambient light on the tank floor and on the ball is not
  attenuated by the water, and the tank does not shade the room's light on
  the table.
- The four corners of the tank are solid glass. The room, the tiles, the
  ball's paint, the lamp's strength and the exposure are a description of
  the scene. The tone curve is the ACES fit, a display transform. The glass
  absorption values were not checked against their source (Rubin 1985) in
  this work.
- The drawn surface is the 0.5 level of the volume fraction after a filter
  with the weights 1, 6, 1 along each axis, interpolated linearly between
  cell centres. The 6 is a chosen number (`?fc=` sets it). For a flat
  interface with the transport's own profile, computed in closed form: the
  drawn height is off by up to 0.047 cells and the drawn slope by up to 50%
  of the true slope, varying with the position of the interface in its
  cell. With the weights 1, 1, 1 those are 0.001 cells and 2%, because the
  mean over three cells of a step is linear in its position, but a drop
  must then hold 13.5 cells of water to be drawn, against 1.2 to 3 now.
  With no filter they are 0.061 cells and 70%, and a drop of half a cell is
  drawn. In pictures of calm and of splashing water the three differ
  little: the box is smoother and loses the small drops, no filter shows
  more of them and more creases.

## Measured

On an AMD Radeon 760M integrated GPU, headless Chromium. The tank is 1.2 m
long, 0.6 m wide and 0.6 m tall on every grid.

| grid | cells | cell size | one simulation step |
| --- | --- | --- | --- |
| low | 64×32×32 | 1.88 cm | 1.7 ms |
| medium | 96×48×48 | 1.25 cm | 3.0 ms |
| high | 128×64×64 | 0.94 cm | 5.8 ms |
| ultra | 160×80×80 | 0.75 cm | 10.4 ms |

Those are steps of 1/120 s with two transport sub-steps in still water,
where every water cell is plain, in the first seconds of load
(`tools/f-perf.js`). Three rounds of work before they took 1.9, 4.4, 9.5 and
17.2 ms, two rounds before 1.5, 3.0, 6.5 and 12.4 ms, and one round before
1.5, 2.8, 5.5 and 10.1 ms. The last round made the ball's geometry exact
and added the hull force (below), which costs 0.2 to 0.3 ms of these steps.

The last round changed where values are stored and which pass reads them,
and no arithmetic: the volume fraction, velocity and pressure after a
90 frame drag are the same to every printed digit as before it, on all four
grids (`tools/f-sum.js`). With the sub-steps the solver chooses, at 1/60 s
(`tools/f-step.js`, old and new run in turn on the same GPU):

| | 128×64×64 before | after | 160×80×80 before | after |
|---|---|---|---|---|
| still water | 6.0 ms | 5.1 ms | 11.5 ms | 9.6 ms |
| 3 s drag, median step | 8.0 ms | 6.9 ms | 15.4 ms | 13.2 ms |
| 3 s drag, slowest step | 9.0 ms | 7.8 ms | 16.7 ms | 14.0 ms |

What it was (128×64×64, ms per step, `tools/f-prof.js --DRAG=3 --DT=60`):
momentum and density in one texel, first velocity look-up 0.58 to 0.42 and
coefficients with the velocity correction 1.29 to 1.00; the two-iteration
solve without copies, with updates that leave cells outside the system
alone, matvecs and updates 0.90 to 0.64; coarse vectors by colour, one V
cycle 1.04 to 0.93; level 1 built without loading the coefficients of
cells that have no unknown, 0.38 to 0.31; the field pass testing the ball
once per cell, 0.36 to 0.24 per frame. The volume transport is the largest
part that is left: 0.53 per sub-step, two or three of them in a drag at
1/60 s. One sweep instead of two on the coarse levels was measured and not
taken: 35% more residual after two iterations for 8% of an iteration's time
(`tools/f-conv.js --V=2:2,2:2:1:1`). The fastest face is always one that
carries water, so no sub-step is spent on air alone. Leaving out blocks of
cells that hold exactly no water would save little: 22% of the 4×4×4
blocks at rest and 1% after 4 s of drag, when spray has left a trace in
nearly every block of air, and no block is exactly full
(`tools/f-blocks.js`).

A further round, again with every printed digit of `tools/f-sum.js`
unchanged (old and new in turn, ms per step of 1/60 s):

| | 128×64×64 before | after | 160×80×80 before | after |
|---|---|---|---|---|
| still water | 5.4 | 5.2 | 9.8 | 9.5 |
| 3 s drag, median step | 7.1 | 6.6 | 13.5 | 12.8 |
| 3 s drag, slowest step | 8.1 | 7.4 | 14.3 | 13.5 |

The volume transport went from 0.51 to 0.43 ms per sub-step. Its passes
address the cells along the transport direction by index instead of by
clamped coordinates. A cell whose two neighbours along that direction, like
itself, hold water or air alone, with both faces moving under one cell,
takes its two fluxes as the donor's fraction times the Courant number,
which is what the general flux function returns for it after its loops. The
indicator of the first pass is stored as one bit per cell, four cells of a
row to a word that one thread writes, instead of a float per cell. The
prolongation to the fine grid writes the cells of colour 0 only (0.08 to
0.04 ms per cycle): the sweep after it is on colour 1 and overwrites those
cells from their neighbours.

The round after that changed the arithmetic: exact face areas at the ball,
the water fraction as a share of the fluid, the face density of the
control volume and the hull force (see How it works). On 128×64×64 a step
of 1/60 s now takes 5.3 ms in still water, 6.8 ms (median) and 7.6 ms
(slowest) in the 3 s drag, and on 160×80×80 9.7, 12.8 and 13.9 ms
(`tools/f-step.js`). Of that, the table of the ball's cut takes 0.02 ms a
step, the hull force 0.02 ms, and the transport's pass over the box of
cells around the ball 0.09 ms per sub-step (`tools/f-prof.js`).

Over-relaxed red-black sweeps were measured and not taken
(`tools/f-conv.js --VSW=1.15,1.2`, the sweep before the restriction and the
one after the prolongation left plain so that the cycle stays symmetric and
the residual in colour 1 stays zero). With a factor of 1.15 the residual
after two iterations on one system is 0.0046 of its start against 0.0073
after 3 s of drag, and 0.044 against 0.047 after 5 s, where the residual is
largest. The sweep then reads the value it replaces, and the step takes
0.15 ms longer.

A drag fills the water with cells that hold some air: after 4 s of it half
of the water cells are still plain, and after 6 s of rest about one in seven
(`tools/f-kinds.js`). Below 0.25 m the mean air fraction is then 0.4%, most
of it in bubbles the grid resolves, which leave in about 2 s. What stays is
air spread thinner than one part in 100 over half of the cells; it leaves
slowly, because the grid moves it with the water. With the preconditioner's
own map of plain cells that costs little (128×64×64, step of 1/60 s, ms):

| | 2 s of drag | 4 s of drag | at rest 2 to 6 s later |
|---|---|---|---|
| preconditioner uses the exact map | 7.9 | 9.0 | 9.0 to 9.1 |
| preconditioner's own map, within 10% | 6.9 | 7.2 | 6.5 to 6.6 |

Before, one hard drag left the page with a step 45% longer than in clean
water for as long as it ran. On one system taken after 4 s of drag
(`tools/f-conv.js --NEAR=1 --VS=1.1`), the residual after one to four
iterations is 0.20, 0.015, 0.0037, 0.0022 of its start with the exact map
and 0.20, 0.016, 0.0039, 0.0022 with the 10% one, and an iteration takes
2.9 and 2.3 ms. With 1% the residuals equal the exact map's to two digits
at 2.4 ms; with 30% and 100% the second is 0.020 and 0.033. In a fast drag the
residual of the pressure system falls to 0.15, 0.064 and 0.018 of its start
after one, two and three iterations on the high grid (measured before the
corrected velocity transport).

Where the step went on the high grid one round earlier (ms, one pass group
repeated, `tools/f-prof.js`): first velocity look-up 0.53, volume transport
0.47 per sub-step, coefficients with the velocity correction 1.07,
projection 0.43. The correction cost 0.5 ms a step (0.42 now). One velocity
buffer per component took
0.26 ms off each transport sub-step.

Tried and measured without gain (`tools/f-guess.js`, `tools/f-conv.js`): one
iteration instead of two from a better first guess (the last two pressures
extrapolated, or the combination of the last two or three that is closest to
the solution in the energy norm) leaves 2 to 18 times the residual that two
iterations leave. Trilinear instead of constant interpolation between the
multigrid levels leaves the residual per iteration unchanged.

The page measures nothing before its first frame. It starts on the grid it
ran at the last visit, 128×64×64 on a first visit: the solver and renderer
are built 0.25 to 0.29 s after navigation in Chromium on this GPU, and the
first frame is on screen at 0.6 s. In Firefox the GPU has finished the first
frame 0.38 to 0.39 s after navigation (0.51 to 0.53 s before the page
fetched its five modules at once and asked for the GPU adapter while they
load); with the driver's shader cache off, as on a first visit, building
takes 0.35 s instead of 0.11 to 0.19 s. The deployed site adds the
downloads: 57 kB compressed, which were fetched one level of imports after
another (four round trips) and are now fetched together. It reads the GPU time of
its own steps and drawing from timestamp queries while it runs. The loop is
paced by the display and draws a frame every m-th refresh, where m is the
smallest number for which the steps fit in 80% of the frame.

A browser's frame callbacks keep their rhythm when the GPU finishes frames
late, so a frame rate counted from them reads 60 while frames reach the
screen unevenly. The page therefore times every frame on the GPU's clock
(four readings can be in flight) and takes three things from it:

- the time between the ends of consecutive frames. The frame rate shown is
  the one that nine in ten of these gaps keep, counted in whole frames, or
  the mean rate at which the GPU finishes frames if that is lower.
- the GPU's time for one frame, from the start of its steps to the end of
  its drawing. The Radeon 760M lowers its clock when a frame leaves it time
  to spare: in Chromium at 60 Hz the same step takes 7 ms and 13 ms in
  alternate pairs of frames. The time that one frame in ten stays under is
  therefore taken as the time at the full clock.
- the drawing time, split into a part per pixel and a part that does not
  depend on the resolution.

The drawing resolution is the one at which the GPU's time for a frame is
90% of the frame, computed from the time per pixel. It moves there in one
step when that is 6% or more away from the present resolution: down as
soon as it is measured, up at most once in 2.5 s. When the GPU's own time
fits and frames are uneven or dropped all the same (three or more in 240),
the resolution goes down by a tenth and does not pass the failed value for
20 s. Uneven frames alone do not make the page take a smaller grid.

- Chromium, 60 Hz, 1280×720: 128×64×64 at 60 frames a second and full
  resolution. A step of 1/60 s takes 7 ms at the full clock (8.6 to 8.9 ms
  as the median over both clocks), the drawing 2.4 ms (1.8 before the glass
  panes, 2.2 before the tank's shadow on the table). The light on the ball
  adds 0.10 to 0.13 ms to the part that does not depend on the resolution
  (1.27 to 1.34 ms at the full clock) and takes 0.05 ms off the part per
  pixel.
  One pass now writes the field beside its gradient and the range of each
  block of cells, which two passes did with 4 times the loads: the part
  that does not depend on the resolution went from 1.28 to 1.19 ms in still
  water and from 1.53 to 1.41 ms after a drag (headless Chromium, 64×64
  target).
- Chromium with `?free` (loop not paced by the display): 112 loops a second
  on 128×64×64, a step 6.4 ms.
- Firefox 161 in a visible 2880×1750 window on a 120 Hz compositor without a
  screen, a frame every second refresh, 128×64×64, two runs. Still water: a
  step takes 6.7 to 6.9 ms, the drawing 1.2 ms plus 4.0 to 4.2 ms for the
  pixels, the GPU's time for a frame is 11.8 ms, and the page shows 60 at
  100% resolution in one run and at 90% in the other. Over 8 s of hard
  dragging the step takes 8.3 to 8.6 ms, the resolution is 90% and the page
  shows 60 and 58; 6 s later the resolution is 90% and 100%. Before this
  change the page stayed at 100% in that drag, 6% of its frames were
  finished after the next one was sent, and it showed 56 to 57. In the drag
  the frames wait for one another: a frame is finished 15 and 25 ms (median)
  after it was sent, against 13 ms in still water.
- With a second copy of the page drawing on the same GPU, in one run: the
  page read the display as 85 to 90 Hz, drew a frame every refresh, and
  went to 37% resolution on 128×64×64.

Drawing time at 2880×1750 on 128×64×64 just after a ball has plunged, with
the GPU kept busy (`node tools/shot.mjs tools/s-perf.js --q=high --w=2880
--h=1750`, ms per frame without a step):

| view | before | after |
|---|---|---|
| the page's first view | 5.6 | 4.3 |
| from the side | 5.2 | 4.2 |
| close, the tank filling the screen | 9.4 | 7.3 |

Two changes, and the picture differs by less than one of 255 levels on
average (five at most, in a handful of pixels, from the rounding of the
16-bit image that is no longer in between):

- A frame drawn at the screen's resolution is written to the screen by the
  pass that traces it, with the tone curve and the display's encoding in
  that pass. The 16-bit image and the pass that copied it to the screen
  cost 0.6 ms at this size; they remain for frames drawn at a lower
  resolution.
- A ray crosses a block of 16×16×16 cells that holds no interface in one
  step. Counted per pixel in the first view, a ray took 6.8 steps across
  empty blocks of 4×4×4 and 1.0 samples of the field; in the close view 23
  and 5.9. The range of the larger block is stored in the texel of each of
  its 64 small blocks, so the march still makes one look-up per step.

Measured and not taken: remembering the block a sample is in, to skip the
look-up of its range for the next sample in the same block, made the frame
0.3 ms slower. Before the larger blocks, 0.9 ms of the frame was the lamp's
light on the table, 0.4 ms of it the march that looks for water between a
point of the table and the lamp. After both changes 1.2 ms of the frame
does not depend on the number of pixels (from the same run at 1440×875:
1.9, 2.4 and 2.7 ms).

The map of the light on the floor is drawn from the light rays' landing
points as triangles, and a triangle that lies across a wall is drawn again
in each mirror image it reaches. All 259 000 triangles were drawn three
times for that, two of the copies discarded in the vertex shader for nearly
all of them. A compute pass now lists the triangles that need a copy, and
an indirect draw takes the list: the part of a frame that does not depend
on the number of pixels went from 1.14 to 0.99 ms (`s-perf.js` at 320×200),
with the picture unchanged to one level of 255.

Firefox 161 again after these changes, same window and compositor
(`tools/p-drag.js`, one run): in still water a step takes 5.7 ms, the
drawing 1.0 ms plus 2.8 ms for the pixels, and the GPU's time for a frame
is 9.3 ms (11.8 before). Through 8 s of hard dragging the page stays at
100% resolution and shows 60; the step takes 7.6 ms, the GPU's time for a
frame is 11.8 to 12.7 ms, and a frame is finished 14 ms (median) after it
was sent, against 15 and 25 ms at 90% resolution before.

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

- Still water stays still: speeds below 0.04 mm/s, volume constant to seven
  digits.
- Sloshing (`tools/f-slosh.js`): the first mode has a period of 1.446 s
  against 1.4448 s analytic (1.445 on the medium grid, 1.4444 to 1.4448 on
  the high one), and its six peaks over three periods are 0.997, 0.994,
  0.991, 0.989, 0.988 and 0.986 times the starting amplitude (0.998 to
  0.993 on the high grid). With
  the mean of the two cells' fractions as the face density they were
  1.448 s and 1.009 to 1.007, and with the single look-up they fell to
  0.980. The eighth mode on the low grid (a wave 16 cells long, 0.2 cells
  high) has the peaks 0.963, 0.929, 0.907, 0.887, 0.856 and 0.846 over six
  half periods, and a period of 0.448 s against 0.438 s analytic. Before
  the correction of the velocity transport was limited at jumps in density
  the peaks were 0.982 to 0.933.
- Added mass of a submerged sphere, from Newton's law (`tools/f-added.js`):
  the ball is pushed with a known force in still water without gravity, and
  its acceleration gives the mass that moves with it. With the solve
  converged: 0.996, 0.992 and 1.000 times the potential-flow value
  (2/3) pi rho R^3 on the low, medium and high grids. With the two
  iterations the page runs: 1.010, 0.998 and 1.005. No added-mass constant
  exists in the code.
- Added mass of a floating sphere (`tools/f-added-float.js`): a
  half-submerged sphere pushed down from rest without gravity has half the
  displaced mass as added mass, (1/3) pi rho R^3, because the potential is
  zero on the flat surface. Measured: 0.992, 0.997, 1.005 and 0.997 times
  that at 7.5 cells radius for four water levels within a cell, and 1.0001
  at 11.25 cells.
- A sphere towed at constant speed through water without a surface
  (`tools/f-tow.js`) feels no force in potential flow. The drag coefficient
  over the second half of four radii of travel is 0.090 at 7.5 cells radius.
  It was 0.38 at the start of this round, before the exact areas and the
  velocity continued into the ball without vorticity.
- A submerged sphere on a spring (`tools/f-spring.js`) should keep its
  amplitude and have the period that the potential-flow added mass gives.
  Turning points at 0.502, 1.005, 1.502, 2.004, 2.501, 3.004 and 3.500
  periods with 0.986, 0.970, 0.956, 0.942, 0.930, 0.917 and 0.904 of the
  starting amplitude: 3% lost per period. At the start of this round it
  was 15%.
- A floating sphere released at its rest height (`tools/f-heave.js --H=0`,
  7.5 cells radius) stays within 0.02 mm of it at three water levels within
  a cell. With the surface exactly at the cell centres it moves by up to
  0.5 mm.
- A ball dropped onto the water (`tools/f-bob.js`): the heights of its first
  three bobs are 0.428, 0.400 and 0.380 m on the low grid, 0.431, 0.401 and
  0.378 on medium and 0.433, 0.403 and 0.380 on high at a step of 1/120 s
  (5, 3 and 2 mm apart). They depend on the step: the first bob is
  0.422 m at 1/60 s, 0.428 at 1/120 and 0.440 at 1/240 (low
  grid), so the entry loses less energy with a
  smaller step and has not converged in the step. The bobbing loses most of
  its height in three cycles by making waves, and afterwards the ball rides
  the waves that the tank reflects back.
- Light on a ball under still water (`tools/f-balllight.js`), lamp straight
  above: the ball's map against the closed form for a flat surface (the
  light of the cone of rays up to an angle, over the cap of the ball it
  falls on, with Fresnel's law at the surface and at the coat and the
  water's absorption). At 0° to 60° from the top the map is within 0.3%,
  at 70° 0.9% low, at 80° 1.0% high.
- A ball dragged by the hand spring (`tools/f-drag.js`) is at the same place
  to 1 mm after 5 s on the low and medium grids at 1/120 s, and on the low,
  medium and high grids at 1/60 s. The two time steps differ by 6 mm there.
  The water volume stays within 0.005% of its start during the drag.
- Changing the grid (`tools/f-adopt.js`): the water volume is the same to
  seven digits before and after a change, and is 259.2000 to 259.2001 l over
  six changes and the 720 steps between them. Still water carried
  through six changes gains speeds of at most 0.6 mm/s per change. A
  sloshing wave carried low, medium, high, medium, low keeps periods of
  1.444 to 1.446 s (1.446 to 1.447 s without changes). A dragged ball carried
  through six changes ends within 1 mm of where it ends on one grid.

## A public benchmark: heave decay of a floating sphere

Kramer et al., "Highly accurate experimental heave decay tests with a
floating sphere: a public benchmark dataset for model validation of
fluid-structure interaction", Energies 14 (2021) 269
(https://www.mdpi.com/1996-1073/14/2/269, dataset at
https://www.mdpi.com/1996-1073/14/2/269/s1). A sphere of 300 mm and
7.056 kg, half submerged at rest in water 0.9 m deep, is released from
rest 30, 90 and 150 mm above its rest position (0.1, 0.3 and 0.5
diameters). The dataset holds the measured heave with its 95% confidence
band (0.3% of the drop height) and the results of eleven numerical models
from six institutions: five linear potential-flow models (LPF0 to LPF4),
one fully nonlinear potential-flow model (FNPF1) and five RANS models
(RANS1 to RANS4 in 3D on a quarter of the basin with 6 to 12 million
cells, RANS5 in 2D with rotational symmetry).

The run (`tools/f-heave.js --H=0.5 --NX=640 --NY=64 --NZ=416 --LX=13
--DT=240 --T=6.2`): the whole basin, 13.00 m by 8.45 m (8.44 m in the
paper) with walls that reflect, in 17.0 million cells of 20.3 mm. The
sphere is 7.4 cells in radius. Steps of 1/240 s with the two solver
iterations the page runs. One decay of 6.2 s takes 248 to 253 s on the
Radeon 760M integrated GPU of a laptop, with the ball read back after
every step.

The measure is the same for every model (`tools/heave-score.mjs`, which
reads the unpacked dataset): the deviation from the mean measured heave at
every sample of the experiment with 0 < t/Te0 < 8 (Te0 = 0.76 s), as RMS
and largest value in percent of the drop height. The paper defines no such
measure; it reports deviations at troughs and crests. Efforts are those of
the paper's Table A1, in core-hours for one decay.

| model | 0.1 D rms / max | 0.3 D rms / max | 0.5 D rms / max | effort for one decay |
|---|---|---|---|---|
| RANS4, STAR-CCM+, 3D | 1.13 / 2.60 | 0.83 / 1.79 | 0.84 / 1.79 | 1000 to 2600 core-hours |
| RANS5, OpenFOAM, 2D | 1.23 / 3.39 | 1.14 / 3.35 | 1.07 / 3.39 | 0.5 to 2.5 core-hours |
| RANS1, OpenFOAM, 3D | 1.22 / 3.01 | 1.52 / 3.68 | 1.41 / 3.29 | 3000 to 6500 core-hours |
| RANS2, OpenFOAM, 3D | 1.60 / 3.68 | 1.21 / 2.81 | 1.39 / 3.56 | 1000 to 4200 core-hours |
| RANS3, OpenFOAM, 3D | not run | not run | 1.48 / 2.77 | 1800 core-hours |
| **this solver, 3D, steps of 1/480 s** | **2.09 / 5.00** | **1.98 / 4.27** | **1.46 / 3.18** | **0.13 hours of one integrated GPU** |
| **this solver, 3D, steps of 1/240 s** | **2.18 / 4.87** | **2.01 / 4.33** | **1.71 / 3.91** | **0.07 hours of one integrated GPU** |
| FNPF1, panel method | 1.53 / 3.47 | 3.83 / 10.97 | 2.66 / 5.39 | 6 core-hours |
| LPF2, the best linear model | 1.66 / 3.78 | 1.18 / 4.39 | 4.52 / 14.01 | seconds |
| LPF3 | 1.95 / 4.60 | 3.09 / 10.03 | 4.69 / 15.58 | seconds |
| LPF4 | 1.96 / 4.63 | 4.25 / 10.74 | 8.43 / 24.02 | seconds |
| LPF1 | 2.15 / 5.14 | 5.19 / 13.83 | 12.55 / 35.68 | seconds |
| LPF0 | 3.54 / 11.43 | 6.23 / 19.56 | 13.40 / 39.35 | seconds |

What this shows and what it does not:

- By effort, this is the cheapest model in the record that solves the flow
  in three dimensions, by a factor of more than 10 000: 250 s on one
  integrated GPU against 1000 to 6500 core-hours. An hour of a GPU and a
  core-hour are not the same unit, and the paper does not give the
  wall-clock times of the published runs.
- On the largest drop no model in the record is both closer to the
  experiment and cheaper, if an hour of this GPU counts as one core-hour.
  The models that are closer are RANS models, at 0.5 core-hours and more.
  The ones that are cheaper are the linear models, at 4.5% and more. FNPF1
  is neither.
- By accuracy it is not the best. On the largest drop with steps of 1/480 s
  it is inside the range of the 3D RANS models (1.46 against 0.84 to 1.48),
  and the same with 1/960 s (1.48, in 937 s). On the two smaller drops it
  is outside that range at both steps, 1.2 to 2.4 times their RMS deviation,
  and LPF2 is closer to the experiment in seconds.
- Only the models in the paper's dataset were compared. A search for later
  results on this benchmark with their computing time found none, and it
  was not exhaustive.

Where the deviation comes from. The period of the computed motion is
shorter than the measured one: on the smallest drop the turning points are
at 0.508, 1.007, 1.509, 2.000, 2.497 and 2.991 Te0 against 0.510, 1.016,
1.522, 2.019, 2.521 and 3.023 measured. It is not the resolution: in a
tank of 5.12 m the same drop has its first seven turning points within
0.005 Te0 of each other on 20 mm and 13.3 mm cells, with steps of 1/240
and 1/480 s, and with two and eight solver iterations. The two models in
the record without viscosity have the same times to 0.3% (LPF4: 0.510,
1.011, 1.510, 2.005, 2.501, 2.996; FNPF1: 0.509, 1.010, 1.510, 2.003,
2.504, 2.999), and every published model is shorter than the experiment.
The RANS models, which have viscosity, are 0.3 to 0.6% longer than this
solver after three periods. The experiment also loses more amplitude: from
the second to the fourth turning point it keeps 0.529 of it and this
solver 0.547. This solver has no viscosity. By the Stokes solution for an
oscillating sphere, the laminar boundary layer at this frequency (0.5 mm
thick) lengthens the period by about 0.25% and adds about 3% to the
damping. That estimate was not tested here, and a layer of 0.5 mm cannot
be resolved on cells of 20 mm.

The largest drop depends on the time step, the two smaller ones hardly
(2.18 and 2.09, 2.01 and 1.98). Its RMS deviation is 1.71 at 1/240 s, 1.46
at 1/480 s and 1.48 at 1/960 s, and its first four peaks are -0.838,
+0.659, -0.492, +0.377 at 1/240 s, -0.850, +0.675, -0.511, +0.392 at
1/480 s and -0.855, +0.685, -0.518, +0.399 at 1/960 s, against -0.858,
+0.670, -0.489, +0.369 measured. The sphere starts with its lowest point at
the water surface, and its entry into the water loses less energy with a
smaller step, as in the bob check above. The first trough approaches the
measured one. The later peaks rise above the measured ones, so the
computed motion is damped less than the real one, and the deviation does
not fall further.

The sphere should move only vertically. It drifts sideways by less than
1 mm in the first 3 s on the two smaller drops (2.4 mm on the largest) and
by up to 12 mm after 6.2 s on the smallest.

## The standard benchmark: a dam break

The heave decay above is a record of eleven models with their computing
effort, but it is used mostly for wave energy converters (OpenAlex lists
34 works that cite it). The case most free-surface codes are checked on is the dam break: a
column of water at rest behind a gate collapses on a dry floor. Three
versions with public data, by how widely they are used:

- SPHERIC Test 2 (Kleefsman et al. 2005, the MARIN tank with a box on the
  floor; https://www.spheric-sph.org/tests/test-02). It is also the timing
  case of GPU particle codes, and one paper tabulates error and run time
  together (Amaro Jr et al. 2023, arXiv 2306.01959, Tables 1 and 2, 1.6
  million particles: pressure impulse at three sensors within 5.6 to 10.7%
  of the measured one in 2 days 14 hours on a 20-core Xeon, or within 7.5
  to 55% in 4 hours on a Tesla K40m).
  The solver runs it with a fixed box in the place of the ball
  (`tools/f-spheric2.js`); the result is below and does not yet support a
  comparison.
- Lobovský et al. 2014 (J. Fluids Struct. 48, 407; arXiv 1308.0115; data
  at https://canal.etsin.upm.es/papers/lobovskyetaljfs2014/). A tank of
  1610 x 600 x 150 mm, water 300 mm deep behind a gate 600 mm from the end
  wall, 100 repeats. It fits this solver without change.
- Martin and Moyce 1952 (Phil. Trans. R. Soc. A 244, 312): position of the
  front of a column twice as tall as it is long, read from the paper's
  Figure 3 in PySPH's `db_exp_data.py`.

`tools/f-dambreak.js` runs the collapse, `tools/lobovsky-score.mjs` and
`tools/dambreak-score.mjs` score it. The page and these runs use the same
solver with no option between them.

**Open air.** Open air is held at atmospheric pressure and is not in the
pressure solve, so its faces need a velocity from somewhere: it is what
water has when it arrives there, and what carries it there. A face in open
air takes the velocity of the fluid of the pressure system around it,
followed back along that field for one step. The fluid around it is read
from a table built once a step: momentum and density of the solved faces
per block of 2, 4, 8 and 16 cells, the four sizes summed, so that a look-up
is the mean velocity of the mass within about 16 cells and one texture
sample. The rule it replaces (the mean of the six neighbouring faces) moved
the water's velocity one cell into the air per step, so water that crossed
more than a cell in a step entered faces that held none of it: a collapsing
column lost 38% of its energy at 1.16 cells per step.

A cell of open air belongs to the air when the air in it outweighs the
water (a fraction below rhoA / (rhoA + rhoW) = 0.12%), and to the pressure
system otherwise. This replaces a threshold of 2% that was a chosen number.
At the commit that introduced it (3f7b3f5, before the change of the
velocity transport described below) the checks of this section did not
move between 0.12%, 0.5% and 2% (film
energy 1.15, 1.14, 1.12; Martin and Moyce energy at 1/1920 s 1.00, 1.02,
1.02; first bob 0.428 to 0.431 m). At 0.01% the film test gains 1.9 to 4.2
times its energy, and at 10% the sloshing period on the high grid is
1.4436 s.

**Films and sheets thinner than a cell, and the energy the transport made.**
With the open-air rule alone a column 4 cells long and 2 tall (320×64×16,
1/1920 s) had 2.4 times its starting energy as kinetic energy after 0.3 s,
where it can have at most 1. The last commit held that to 1.15 by making
the transport's profile inside a cell less steep where less than a whole
interface was present. That scaling is gone: it treated a symptom, and it
kept water that had been broken up from gathering again (in a dam break
on 128×40×40 at 1/240 s, 75% of the water was in cells between 2% and 98%
full at 6 s and 3 600 cells of open air were left at p = 0, against 33%
and 150 000 without it).

The cause is in the velocity transport. Its correction is half the
difference between a face's velocity and what two look-ups, there and
back, return for it. The look-ups are weighted by mass. For a face of air
or mist next to water the first look-up, from the air's side, returns the
face's own velocity, and the back look-up, which lands a fraction of a
cell into the water, returns the water's velocity however short the path.
The difference is then the difference between the two fluids, not an
error, and half of it was added every step: `u - u_water` grew by a
factor of 1.5 per step up to the limit of the neighbouring values. More
steps a second add it more often. On 128×40×40 at 1/960 s a layer of mist
one cell thick (0.2 to 1.4% water) above the falling surface of the
reservoir ran at 31 m/s after 1 s, the water took that energy through the
pressure, and the kinetic energy of the water was 4.2 times the potential
energy it started with at 4 s. It had grown the same way at every earlier
commit tried (1.7 at 4 s at 50e84c0).

Two rules, both in the correction, replace the scaling (the list under
"How it works" states them): the smaller of the mass-weighted and the
unweighted estimate, and the correction as momentum of the mass that
stays at the face. With them:

- The film test has 1.10 times its starting energy at 0.25 s (kinetic
  0.95, potential 0.15) and 1.08 with a column 4 cells tall. With the
  scaling kept as well it has 0.90 and 0.95. The 8 to 10% over 1 is not
  explained.
- The same dam break at 1/960 s has the kinetic energy of the 1/240 s run
  for 2.5 s: 0.36, 0.45, 0.38, 0.25 and 0.19 of the starting potential
  energy at 0.5 s intervals, against 0.36, 0.43, 0.36, 0.21 and 0.17. Air
  stays below 13 m/s.
- The mean pressure on the floor less the weight of the water over it is
  -4, -16 and +3 Pa at 1/240, 1/960 and 1/1920 s between 0.5 and 2.5 s,
  and -0.1 Pa at 1/240 s between 3 and 6 s (+47 Pa at the last commit).
  At the last commit the excess between 3 and 6 s was +1271 Pa at 1/960 s
  and +5199 at 1/1920, with no cell of open air left at p = 0.

**What still grows.** At 1/960 s the kinetic energy rises again after
2.8 s (0.45 at 3 s, 0.69 at 3.5 s, 1.5 at 4.5 s), and the floor pressure
between 3 and 6 s is 87 Pa under the weight at 1/960 s and 113 Pa under at
1/1920. By then 80% of the kinetic energy is on faces between 50% and 99%
water, bubbly water near the floor. Over 300 steps from 2.7 s the transport
adds 1.53 times the kinetic energy at the start of that window on those
faces, the pressure step takes 0.16 and gravity adds 0.09. The volume
fraction and the velocity are moved by two different operators, so the
energy of their product is not kept where the density varies from cell to
cell, and at small steps the scheme's own loss (which falls with the
step) no longer covers the gain of about 0.3% a step. At 1/240 s it does:
the kinetic energy falls to 0.06 by 4 s. The consistent form carries
momentum with the same fluxes as the volume fraction (Rudman 1998). It is
not built.

The earlier fix stays: the fraction continues linearly across a tank wall
in the transport and in the face densities, where it used to repeat the
wall cell (14.7 times the starting energy in the film test of that time).

A ball bobbing at 1/60 s on 128×64×64 (`tools/f-jets.js`, four starts 0.3
to 1.1 mm apart, 5 s each): the fastest water is 0.7 to 3.8 m/s in the
first 0.7 s, at most 1.6 m/s after that, and 0.10 to 0.45 m/s most of the
time. With the steepness scaled (the last commit) it was 0.8 to 1.9 m/s
in the first 0.7 s, and before that 3.1 to 6.6 m/s.

The Lobovský table and the SPHERIC Test 2 table below are from commit
3f7b3f5. They have not been run again since the change of the velocity
transport; the Martin and Moyce table has.

Lobovský, 0 < t sqrt(g/H) < 6. Levels: RMS difference from the mean of the
experiment's two repeats at the four probes, in % of H (the two repeats
differ by 0.9, 0.5 and 2.4 at H2, H3 and H4). Front: RMS difference of its
position. P1: the pressure 3 mm above the floor on the end wall, RMS
difference from the median of 100 repeats, and its peak (median peak
2.66). The experiment's clock starts when the gate starts to move and the
run has no gate. Wall time is for 1.45 s of flow on the Radeon 760M with a
read-back every 0.1 s, measured on battery (there the last commit's step on
128×64×64 takes 7.5 ms, against 5.2 ms on mains); the scores are from runs of the same settings
read back 240 times a second.

| cells | step | levels H1, H2, H3, H4 | all | front | P1 RMS, peak | wall |
|---|---|---|---|---|---|---|
| 160x64x16, 10.1 mm | 1/240 s | 2.0, 2.1, 2.0, 4.6 | 2.9 | 0.16 H | 0.19, 2.3 | 1.5 s |
| | 1/480 s | 2.0, 2.2, 2.8, 3.4 | 2.6 | 0.16 H | 0.19, 2.4 | 3.0 s |
| | 1/960 s | 2.0, 2.5, 2.2, 2.7 | 2.4 | 0.17 H | 0.23, 2.6 | 5.9 s |
| | 1/1920 s | 2.6, 1.5, 3.0, 5.2 | 3.4 | 0.17 H | 0.28, 2.3 | 13.2 s |
| 352x160x32, 4.6 mm | 1/480 s | 1.9, 2.2, 2.5, 4.7 | 3.0 | 0.18 H | 0.22, 2.5 | 14.5 s |
| | 1/960 s | 2.0, 2.8, 2.8, 4.7 | 3.2 | 0.20 H | 0.25, 2.5 | |

- The levels at H1, H2 and H3 are within 1.5 to 3.0% of H at every setting
  (1.9 to 2.1 at the last commit). H4, next to the end wall, is 2.7 to 5.2.
- The front is 0.16 to 0.20 H from the measured one at every setting.
- The pressure peak is 2.3 to 2.6 against 2.66 at all six settings; the
  last commit had 5.1 and 14.0 at two of them. The pressure is inside the
  experiment's 2.5% to 97.5% band 55 to 72% of the time.
- No ranking against other codes follows from the record. The one table
  of computing time for this case (Zhang, Rezavand and Hu 2019,
  arXiv 1905.12302, Table 1: 583 s, 10 408 s and 187 314 s of CPU time on
  a Xeon L5520 for 64 560, 269 472 and 1 290 364 particles, 20, 40 and 80
  across H) has no error numbers, and no paper found tabulates both.

Martin and Moyce: front position Z = z/a at the 25 measured times, as RMS
and mean of (run - measured), and the water's potential plus kinetic
energy at 0.4 s (t sqrt(2g/a) = 7.4, before the front reaches the end
wall) and at 0.5 s over its potential energy at the start. Without
viscosity that sum is 1. The kinetic energy is summed over the faces with
the water in the two half cells next to each, and the potential energy
from the height of the water in each cell. 320×64×16, 20 cells per a.

| step | cells the fastest face crosses per step | energy at 0.4 s, 0.5 s | energy at 0.4 s with the neighbour-mean rule | front RMS, mean |
|---|---|---|---|---|
| 1/240 s | 2.3 | 0.959, 0.945 | | 0.60, +0.52 |
| 1/480 s | 1.16 | 0.979, 0.978 | 0.68 | 0.77, +0.66 |
| 1/960 s | 0.58 | 0.985, 0.989 | 0.85 | 0.73, +0.63 |
| 1/1920 s | 0.29 | 0.992, 0.998 | 0.96 | 0.75, +0.65 |

- The energy is between 0.96 and 0.99 at 0.4 s at every step and rises
  towards 1 as the step falls. It is not above 1 at any step (1.02 to
  1.04 at small steps two commits ago).
- The front is ahead of the measurement by 0.52 to 0.66 a at every setting.
  Computations without viscosity are known to lead this experiment.

**SPHERIC Test 2.** The box takes the place of the ball in the solver
(`box` in the options: a fixed box with its faces along the axes, cut into
the cells by exact areas and volumes). `tools/f-spheric2.js` runs the
case on 128 K × 40 K × 40 K cells and `tools/spheric2-score.mjs` scores
it against the experiment's spreadsheet: RMS difference of the four water
depths, and the pressure impulse (the integral of the pressure over
0 < t < 6 s) at the eight sensors. The experiment's impulses from the
spreadsheet are 13392, 10961 and 9500 Pa s at P1, P2 and P3, which are the
numbers of Amaro Jr et al. 2023, Table 2, so the measure is the same.

| cells | step | impulse P1, P2, P3, difference from the experiment | P4 | P5 to P8 (top of the box) | depth RMS H1 to H4, mm | wall, with a read-back 100 times a second (50 in the first row) |
|---|---|---|---|---|---|---|
| 128x40x40, 25.2 mm | 1/240 s | +5.6%, -1.0%, -15.7% | -55% | -13%, +226%, +61%, +25% | 27, 40, 55, 19 | 12 s |
| 256x80x80, 12.6 mm, 1.64 million | 1/480 s | +11.6%, +9.3%, +0.2% | -16% | -1%, +61%, +18%, +19% | 32, 35, 58, 30 | 150 s |
| 256x80x80 | 1/960 s | +38%, +51%, +45% | +42% | +173%, +113%, +170%, +203% | 55, 38, 78, 23 | 274 s |

- At 1/480 s the impulses at P1, P2 and P3 are within 12% of the
  experiment in 150 s on a laptop GPU on battery. The published particle
  results at 1.6 million particles are 5.6 to 10.7% in 2 days 14 hours on
  20 cores, and 7.5 to 55% in 4 hours on a Tesla K40m.
- **That row is not a result to rank, because the pressure does not
  converge in the step.** At 1/960 s every sensor reads about 1000 Pa more.
  The same shows without the box: the mean pressure on the floor between 3
  and 6 s of this collapse, less the weight of the mean depth above it, is
  0 to +190 Pa at 1/240 s, +180 to +570 at 1/480, +1200 to +1700 at
  1/960 and -1700 to -3500 at 1/1920 (128×40×40, six positions, 30
  samples). The last commit has +190 to +710 Pa at 1/960 s. More pressure
  cycles (2, 4, 8) and switching off the return of lost volume do not
  change it. The cause was energy that the velocity transport made at
  small steps (see "the energy the transport made" above). The first part
  of it is removed and the floor pressure now balances the weight at every
  step for the first 2.5 s; the second part is not, so this table still
  cannot be ranked, and it has not been run again.
- The depths are named as the columns of the experiment's spreadsheet,
  where the water reaches H1 first and H3 last. The figure of the test's
  document numbers the three probes in the tank the other way round; with
  that order the run's first probe would fill 1 s before the measured one.
  The probe behind the box (H3) fills at the measured time (0.012 m mean
  between 0.5 and 1 s in both) and then more slowly than measured (0.13
  against 0.25 m between 1 and 1.5 s).

**Cost.** On 128×64×64 (`tools/f-step.js`, alternating runs, on mains) a
step in still water takes 5.75 ms, against 5.85 ms at the last commit and
5.48 ms at the one before it, and a step in a 3 s drag 7.42 ms (median;
7.4 to 7.9 over five runs), against 8.0 to 8.2 ms and 7.35 ms. The
transport keeps a third texture for the unweighted look-up. The table of
the velocity around open air costs 0.10 ms: its first level is summed
inside the projection pass, where the values are at hand (0.04 ms),
because a pass of its own that read the two full-size textures back took
0.17 ms.

## Limits

- Features smaller than two cells (3.8 cm on the low grid) are not drawn, so
  small bubbles and spray are missing on low and appear on high.
- Waves in the tank last a long time, because nothing but the numerical
  scheme damps them.
- Bubbly water gains energy at small time steps: at 1/960 s the kinetic
  energy of a dam break rises again after 2.8 s, where at 1/240 s it
  falls (see "What still grows" in the dam break section). Volume fraction
  and velocity are moved by two different operators. The pressure impulses
  of SPHERIC Test 2 cannot be ranked until momentum is carried by the
  fluxes of the volume fraction.
- A film thinner than a cell gains 8 to 10% of the column's energy in the
  film test (see the dam break above).
- A wave 16 cells long loses 2.7% of its height per half period.
- The only solids are the tank and one body: the ball, or a fixed box in
  its place.
- A sphere of exactly the water's density sinks at 0.004 m/s² on the low
  grid, 0.002 on medium and 0.001 on high: the sphere's volume as its cut
  cells sum it is 0.06% below the exact one at 3.5 cells radius and 0.01% at
  7 cells. At the last commit before the exact areas and the hull force it
  rose at 0.13 m/s² on low and 0.03 on high.
- A floating sphere of 7 kg feels a force of about 6 mN in the first step
  that does not depend on the force applied to it
  (`tools/f-added-float.js --F=1` against `--F=100`). Its cause was not
  found.
- 128×64×64 at more than 100 frames a second is reached only in Chromium's
  free loop at 1280×720 on this GPU. Paced by a 120 Hz display it would need
  a step and a drawing in 8.3 ms together; the step alone takes 5.3 ms in
  still water and 6.8 ms in a drag.
- Air mixed into the water below the cell size has no velocity of its own.
  Real bubbles of that size rise at about 0.2 m/s and are gone in two
  seconds; here the thin remainder stays for much longer. The cells that
  hold it still cost the fine-grid passes outside the preconditioner their
  coefficient loads: 0.3 to 0.5 ms of a step.
- When a frame reaches the screen is not known to the page. It knows when
  the GPU finished the frame, and it counts frames as even when the gaps
  between those times round to one frame. A browser that holds a frame back
  for another refresh is not seen.
- In a hard drag in Firefox frames queue one deep, which adds about a frame
  (10 to 17 ms) between the hand and the picture. The page does not lower
  the resolution for that.
- Firefox was tested on a compositor without a screen, not on a physical
  display. A page opened in a background tab starts when it is shown.
- Without GPU timestamps the display-paced loop cannot time its steps. It
  then only lowers the frame rate (m) or the grid when refreshes are missed.
  This path was tested only with `?notime` in Chromium.
- The phone was not tested on this version.
- `src/waves` and `tools/waves` hold an earlier spectral wave solver that the
  page no longer uses.
