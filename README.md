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

### Views

The page shows one line, the frame rate and the grid. Pressing it opens the
readings: cells and cell size, GPU time of a step, time step, fastest face,
the ball's speed and the water's force on it, the GPU, stalls, and what the
page last did (changes of grid and resolution with their reasons). The control at the bottom left
picks what is drawn (keys 1 to 5):

- **Photo**: the rendered tank.
- **Speed, Pressure, Vorticity**: one plane of the solver's cells through the
  ball's centre, drawn over the tank, a colour per cell. Speed is the mean of
  a cell's opposite faces. Pressure is the solved pressure less
  ρ g (depth − y), the weight of the water at rest. Vorticity is the
  component normal to the plane, from the differences of the faces.
- **Solver cells**: how the pressure solve treats each cell of the plane:
  water, cells of the system that are mostly water, and the air it solves
  (the band the fast water passes through). Air held at atmospheric pressure
  is not drawn.

`cut` (C) turns the plane between side, end and level. `1×` (T) runs time at
1, 1/4 or 1/16 of the clock by shortening the step, with the same number of
steps per frame. Pause (Space) stops the steps and Step (.) takes one. H or
`?ui=0` hides the controls.

The scale of a view ends where 98 in 100 of the plane's cells of water lie
below, rounded up to 1, 2 or 5 times a power of ten. It is counted on the GPU
every few frames. The scales do not go below 0.05 m/s, 10 Pa and 1 /s, so
that water at rest is drawn without colour.

Checked with `node tools/ui-check.mjs` on 64×32×32, with the ball held in the
air and the water left for 20 s: the pressure view is below 4 Pa in 98 in 100
cells of the plane at steps of 1/120, 1/480 and 1/1920 s, where ρ g depth is
3525 Pa, and simulated time runs at 0.998, 0.2496 and 0.0624 of the clock at
the three rates. The plane adds 0.2 ms of GPU time to the drawing on a
1280 by 720 window and 0.06 ms on 390 by 844 (Radeon 760M, 64×32×32,
`node tools/ui-shots.mjs`). It was not timed on the larger grids.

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
  water takes one sub-step and a splash takes as many as it needs. Away
  from the ball the fraction is not cut at 1. Water that crosses more than
  a cell in a step can arrive in cells the last pressure solve did not
  cover, and a cell can end the step with more water than its volume. The
  next solve asks that cell to expand by the excess, and the transport
  then moves the water out through its faces with the velocity the
  pressure gave them.
- Velocity is carried by the mass that the volume transport moves, in the
  same passes. A component of velocity lives on the faces across its axis,
  and the mass of a face is half the mass of each of the two cells it lies
  between. When a pass moves mass from one cell to the next, the half that
  belonged to a face goes to the same face of the cell it arrives in and
  takes that face's velocity with it. For every face that is
  `M' u' = M u - (momentum out) + (momentum in)` with
  `M' = M - (mass out) + (mass in)`: the masses that weigh the velocity are
  the ones the transport moved, at any ratio of the densities and any time
  step, and the new velocity is a mean of old ones weighted by mass (Rudman
  1998 carries momentum this way on a grid twice as fine; here the faces'
  own control volumes are used). The mass of a cell is carried from pass
  to pass next to the fraction. It cannot be read back from the fraction:
  a pass along one axis is not free of divergence on its own, the
  fraction is corrected for that divergence after every pass, and the
  fluid itself is only back at its volume after the third. A parcel that
  leaves takes its velocity from a line through the face's value with the
  slope of its two neighbours along the pass, limited so the line stays
  between their values (van Leer 1977, the monotonized central limiter). The line runs along the mass of
  the control volume and not along its length, so the parts of any division
  sum to the momentum the control volume holds.
  The transport before this one moved velocity along the flow with a
  look-up at the point the fluid came from, corrected by a second look-up
  back (MacCormack), and volume fraction and velocity were moved by two
  different operators. Where the density changed from cell to cell that
  made kinetic energy at small time steps (the dam break section has the
  numbers before and after).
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
- Open air that fast water can reach is solved. The projection records, for
  each run of 8 cells, how many cells the faces that carry water cross in a
  step. Open air within that many cells, less one, of a cell of the pressure
  system joins the system for the step, so water that crosses several cells
  lands in cells whose faces the solve made free of divergence. Three passes
  over words of 32 cells build that band after the flood fill. Where water
  crosses less than a cell a step the band is empty and the system is the
  one above (see "Open air" under the dam break).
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
- The water that crosses a face near the ball is the water in the volume of
  fluid that crossed, counted in the fluid volumes of the cells upstream. A
  cell whose fluid volume is smaller than what crossed is swept whole and
  gives all its water, the next one gives the rest, and the water is at
  most the volume that crossed. The velocity is carried by the same count,
  in the masses of those cells. (Before, the flux was counted in whole
  cells at the fluid's speed through the open part of the face, limited to
  2.9 cells. A cell with a small fluid volume then gave more water than it
  held, or kept water that the fluid had swept out of it.)
- The density of a face is the mass in the face's control volume (the two
  half cells it joins) over its volume, each half with half of its cell's
  mass: the mean of the two cells' fractions. The projection, gravity and
  the velocity transport weigh a face with this one number. The weight of
  the column above the centre of a cell full of water is then exact
  wherever the surface is in the cells above it. Before, the projection
  placed the water inside each cell by the tanh profile of the transport,
  which the transport cannot carry: with one mass in the projection and
  another in the transport a wave 16 cells long gained 1.4% of its energy
  per period.
- The solve takes the pressure of a cell at its centre and sums it over the
  closed face areas as the force on the ball, but the piece of the hull
  inside a cell is not at the centre. Between the two the pressure changes
  by the density times (gravity minus the fluid's acceleration) times the
  distance. Gravity's part of that is integrated over each piece: by the
  divergence theorem it is g times (the mass of fluid the ball's part of the
  cell displaces, minus the half cell of fluid that each closed face area
  already carries in the solve). The two halves of a cell, below and above
  its centre, both have the cell's density, as in the face densities. Without
  this term the lift on a floating sphere 7.5 cells in radius was off by
  -0.46% to +0.30% depending on where the sphere sat in a cell, and its
  change with height by 12% either way, which made the period of a small
  bob depend on the water level within a cell by -3% to +3%. With it a
  9 mm drop has its fourth turning point at 1.991 to 1.994 periods at four
  water levels (`tools/f-heave.js --H=0.03 --DEPTH=0.9`, `0.906`, `0.91`,
  `0.914`; it was 1.944 to 2.059 without the term).
- Memory layout: the solver's vectors are stored by colour (all cells with
  even x + y + z, then the odd ones), so a red-black sweep writes a dense
  half of the array. A two-bit map marks each cell as open air, plain water,
  other, or inside the ball. A plain water cell has six equal coefficients,
  so it loads none. The coarse levels have the same map: a coarse cell made
  only of plain cells has one unknown and the coefficient 2^level / rhoW.
  Their vectors are stored by colour too, with the water values apart from
  the air values, so a plain cell moves 4 bytes per value. In a step of two
  iterations the second V cycle writes into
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
  cells, so a face counts as full of water from 1 - 1e-4 on. The velocity
  that moves the water is stored as one array per component, so a transport
  pass along x reads 4 bytes of it per cell. The velocity that is carried
  goes through three fields in a sub-step: the projection writes a texture,
  the first pass reads it, the two fields between the passes are buffers
  of 12 bytes a cell, and the last pass writes the texture again for the
  pass that builds the pressure system.
- The table of the fluid's velocity around open air (see the dam break
  section) holds momentum and density in 16-bit float textures, which the
  GPU can interpolate. Both are rounded to the nearest 16-bit value in the
  shader, and the momentum is made from the rounded density.
- The resolution changes while the water moves. A second grid of another
  cell size takes over the running state in three compute passes. Volume
  fraction: the exact overlap of every new cell with the old cells, with the
  water inside an old cell placed by the same tanh profile the transport
  uses, so volume is conserved and the interface stays sharp. Velocity:
  momentum over mass, interpolated at the new faces from the eight old
  faces around each. Pressure: trilinear, as the first guess of the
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

- Volume: the water is counted every step (in two integers, to 1e-10 of
  the total) and what is missing is returned in the next step as a uniform
  expansion rate of the water. The return is exact in total and not local:
  water lost at a splash comes back spread over the whole body. Three
  places lose or add water: the transport sets a fraction below 0 to 0,
  in the cells near the ball it cuts a fraction above 1 to 1, and the two
  pressure iterations leave some divergence. In a 6 s drag on 128×64×64
  at 1/60 s (`tools/f-drag.js`) the count read every 0.5 s is 259.159 to
  259.242 l against 259.200 l at the start, and 259.203 l at the end. The
  earlier rule (a rate proportional to the loss, at most 1% per second)
  left the water 0.65% low after a 6 s drag.
- Near the ball the fraction is still cut at 1. Two causes of what the
  uncut fraction did there were found, and one is removed.
  The first was the flux counted in whole cells (see How it works): a
  ball dropped onto the low grid at 1/120 s left 8 to 16 cells of water
  above their volume in the cells on it, with fractions up to 300 in
  cells with fluid shares of 0.01 to 0.12, and the next solve expanded
  that against the ball.
  Uncut, the ball came back up to 0.393 m on the low grid at 1/120 s,
  0.461 m at 1/240 s and 0.516 m on the high grid at 1/240 s, against
  0.439, 0.439 and 0.457 m with the cut. With the flux counted in the
  cells' fluid volumes, the first bob of the uncut ball is within 1 to
  6 mm of the cut one on the low grid at 1/60, 1/120 and 1/240 s and on
  the medium and high grids at 1/120 s.
  The second cause remains, and shows on the high grid at 1/240 s: the
  splash of the entry leaves water above their volume in the cells on the
  ball (up to 17 cells of it), in cells that the last solve did not
  cover. Expanded in one step, it takes away the water's force on the
  ball: 0.9 N on average over four steps where the cut gives 6.4 N. The
  uncut ball came back up to 0.458 m, or to 0.499 m when the water of a
  flux is limited to the volume that crossed, against 0.465 m with the
  cut either way. The cut removes that water and the volume count returns
  it spread over the tank. Solving the air around the splash does not
  change this: with all open air within 3 cells of the water solved the
  cut ball came back to 0.462 m and the uncut one to 0.469 m, and within
  6 cells to 0.466 and 0.513 m.
- Speed limit: velocities are capped at what the volume transport can follow
  with six sub-steps (17.4 cells per step). The page dispatches the sub-steps
  from a velocity reading one or two frames old, doubled, and for a hand
  speed of 5 m/s while the ball is held; the solver uses as many of them as
  the step needs. A capped face no longer has the velocity the pressure
  solve gave it, and where such faces carry water the water does not stay
  together: in a hand drag that moves the ball at 3 to 4 m/s on 128×64×64
  (`tools/f-long.js --SPEED=2`), 16 000 to 17 000 cells hold a mixture
  (fraction between 0.05 and 0.95) at steps of 1/120 s, where still water
  has 14 000. At 1/50 s the cap is 8.2 m/s, faces sit on it, and up to
  115 000 cells hold a mixture; at 1/30 s (cap 4.9 m/s) 245 000 of the
  524 000, with 17% of the water above the surface, and it does not settle
  after the hand lets go. The page took steps of up to 1/30 s when its
  frames were that slow. It now takes no step longer than
  6 × 2.9 cells / (the speed it dispatches for) or 1/50 s, and simulated
  time runs slower than the clock where a frame is longer than that. With
  that limit the same drag asked for at 1/30 s and at 1/60 s leaves 16 000
  to 17 000 mixed cells, and on 160×80×80 at 1/60 s 26 000 to 27 000 against
  22 000 at rest. The price: at one step per 1/60 s frame that drag takes
  6.9 s of frames for 5.0 s of water on 128×64×64 and 8.3 s on 160×80×80,
  because the fastest face read back during it reaches 30 to 38 m/s for
  single steps and the limit is computed from twice that. At a fixed
  1/120 s the fastest face of the same drag stays below 5 m/s at every
  sample, so the long steps make those faces. Without the cap
  (`--SET={"vmax":1e9}`) the same drag at a fixed 1/30 s has faces of 80
  to 1200 m/s and 244 000 mixed cells, and at a fixed 1/60 s the fastest
  face reaches 1e9 m/s within 3 s: at these steps the cap is what keeps
  the velocities finite. The two iterations of the pressure solve are the
  cause. Without the cap at 1/60 s, 8 iterations (`"cycles":8`) keep the
  drag intact (fastest face 9.5 m/s at most, 16 000 to 24 000 mixed cells)
  and 4 do not (1e6 m/s after 2 s). Two iterations started from zero
  (`--COLD=1`) and not from the last step's pressure do not run away
  (faces of 10 to 6300 m/s) and do not hold still water either (110 000
  mixed cells at the start). So the cap, the limit on the step and the
  slow motion all stand in for a pressure solve that two iterations do
  not converge at these steps.
- The line a parcel's velocity is read from has a limited slope: that of
  the two neighbours, at most twice the smaller of the two one-sided
  differences, and none at an extremum (monotonized central). The limiter
  is a chosen rule. It keeps a parcel's velocity between the neighbours'
  values, so a new velocity is a mean of old ones.
- A pass of the transport along one axis is not free of divergence on its
  own, and the fluid the volume transport's correction puts in or takes out
  is given the velocity of what is there. Two rules cover the cells where
  the count of mass and momentum does not hold. A pass can take more from a
  cell than the cell holds, when its two faces move apart by more than a
  cell: that cell is left out of the face's mean, and a face with no cell
  left keeps its velocity. And the new velocity is kept within the range of
  the values it would be a mean of (the piece that stayed and the parcels
  that came in), which matters near the ball, where the volume a cut cell
  gives to the ball or gets from it is not a flux through a face.
  `tools/f-limit.js` counts both per face component that fluid crossed in a
  pass:

  | case | counted | kept within the range, mean change | a cell left out |
  |---|---|---|---|
  | standing wave, 64×32×32, 1/60 s, 1 s | 33.7 million | 0 | 0 |
  | dam break, 128×40×40, 1/240 s, 2 s | 680 million | 0.049%, 0.04 m/s | 0.009% |
  | Martin and Moyce column, 320×64×16, 1/960 s | 247 million | 0.0006%, 0.00001 m/s | 0 |
  | the same at 1/240 s (up to 2.9 cells a pass) | 102 million | 0.24%, 0.002 m/s | 0.018% |
  | dropped ball, 128×64×64, 1/60 s, away from the ball | 467 million | 0.0015%, 0.04 m/s | 0.015% |
  | the same within five cells of the ball | 5.5 million | 0.16%, 0.25 m/s | 2.5% |
  | ball dragged at up to 2.2 m/s, away from the ball | 858 million | 0.0013%, 0.07 m/s | 0.005% |
  | the same within five cells of the ball | 10.2 million | 0.26%, 0.29 m/s | 3.1% |

  Where either acts the result is bounded and not derived. The counts are
  per pass, and these runs take the sub-steps their speed asks for, as the
  page does. A flux carries at most a full cell's fraction out of a cell
  that holds more than its volume, and the rest stays for the next solve
  to expand.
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
- Open air is held at atmospheric pressure instead of being solved, except
  within reach of water that crosses more than a cell a step. With the air
  within 3 cells of the water solved everywhere, or all of it, the air above
  still water moves at 0.03 to 0.07 m/s after 8 s and the water at 1 to
  2 mm/s (7e-6 m/s with the air held).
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
  difference of the closed areas above and below), and gives the cell one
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
  exactly.
- A face whose water fraction is within 1e-4 of 1 gets the density of water,
  an error of at most 0.01% there. 1e-4 is also where the transport stops
  looking for an interface in a cell.
- The table of the velocity around open air holds momentum and density
  with 11 significant bits (16-bit floats), rounded to nearest: a relative
  error of up to 2.4e-4 in the velocity a face of open air is given,
  without a preferred sign. The carried velocity itself is 32-bit
  throughout.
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
| low | 64×32×32 | 1.88 cm | 2.1 ms |
| medium | 96×48×48 | 1.25 cm | 4.1 ms |
| high | 128×64×64 | 0.94 cm | 8.1 ms |
| ultra | 160×80×80 | 0.75 cm | 15.0 ms |

Those are steps of 1/120 s with two transport sub-steps in still water,
where every water cell is plain, in the first seconds of load
(`tools/f-perf.js`). Before the velocity was carried by the fluxes of the
volume fraction (see the dam break section) they took 1.7, 3.0, 5.8 and
10.4 ms: a transport sub-step on 128×64×64 now takes 2.67 ms where the
volume transport alone took 0.43 ms and the velocity look-up that it
replaces about 0.4 ms a step. (The table was measured before the fluxes
near the ball were counted in the cells' fluid volumes, which adds
0.05 ms to a sub-step on 128×64×64.) The paragraphs below describe the rounds
before that change, with the timings of their time. Three rounds of work before they took 1.9, 4.4, 9.5 and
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

Where a step's time goes now (128×64×64, still water, step of 1/120 s,
`tools/f-prof.js --Q=high --DT=120`, one run with the GPU held to 35% of
its time, where its clocks vary): one transport sub-step 1.63 ms (the three
passes 0.52, 0.54 and 0.65, the passes over the cells at the ball 0.33),
flood fill 0.25, coefficients 0.53, coarse operators 0.25, residual 0.22,
two V cycles 1.12, matvecs and updates 0.57, projection 0.46, the field for
the drawing 0.28 per frame. A sub-step the step does not use costs 0.09 ms.
The flood fill read 0.46 to 0.54 ms in three later runs of that group alone,
so numbers of this size are known to a factor of two under that limit.
Measured and not taken: the cell kinds written with one plain store in
place of two atomic operations per cell left the coefficient pass at 0.50
and 0.54 ms against 0.54 and 0.55 ms (`--ONLY=coef`, two runs each).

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

### Devices without GPU timestamps

Without timestamp queries the display-paced loop had no step time. It ran
two steps a frame at 60 Hz however long they took, lowered the resolution by
a tenth a second until it was at its lowest, and only then left the grid,
and it did not keep the grid it ended on for the next visit: each visit
began again on 128×64×64.

The loop now times its steps there too. The browser reports when the work
of a frame is done; the GPU had that frame from the time it was sent, or
from the end of the frame before it if that is later. The loop draws 8
frames with the fewest steps a frame may have and 8 with one more, and the
step time is the difference between the two in that time (the median of
each stretch without its first three frames). The drawing and the delay of
the report are in both and leave the difference. The result is at most the
loop's own time per step in either stretch. Three readings are taken after
a change of grid and every 10 s, and at once when the loop is behind the
display. (An iPhone reported an Apple GPU with timestamps, so this path is
not the one it takes.) With the step time the rules of the timed loop apply: the number
of steps per frame, the frame rate, leaving a grid at once when a step
takes 1.5 times the longest frame allowed, and the grid kept for the next
visit. Where the steps alone take 80% of the frame, the resolution goes to
its lowest at once. Before the first reading a loop that is behind takes
the fewest steps.

`node tools/phone.mjs`, on 64×32×32 in headless Chromium at 60 Hz:

- The step time read this way is 3.3 ms where the timestamps give 3.0 ms.
- With every step run 20 times and no timestamps, the page takes one step
  a frame from the start, reads a step of 22 to 23 ms within 6 s, and is at
  35% resolution at 8.4 s, showing 30 to 44 frames a second. (It was on its
  smallest grid, so the change of grid itself was not part of this run.)
- A browser can take the GPU device away. The page then starts again when
  it is next visible. Reported lost three times within a minute, it started
  again twice and then showed a message.

On the imitated slow device above, which draws about 30 frames a second,
the page now takes steps of 1/50 s where it took 1/30 s.

Two rules of the timed loop changed after that phone ran 160×80×80 and
stalled in every drag. The time the loop has been below the lowest frame
rate at the lowest resolution is counted less the time it has not, where it
was set back to zero whenever the loop caught up: a device that is too slow
in each drag and fast enough between drags now leaves the grid after 2 s of
such time. And the display-paced loop takes a larger grid when the slowest
step of the last 5 s would fit there, where it used the median of the last
five, which is the step of still water unless a drag is going on. Neither
was run on the phone.

The readings panel lists the GPU, whether it has timestamps, the stalls of
the last minute (frames that came 0.25 s or more after the one before) and
the last eight things the page did: changes of grid with the measured
reason, the time a grid took to build with its slowest shader, changes of
resolution and of the frame rate, and stalls. A stall is listed with what
the page waited for: the GPU to finish the frame before, or the browser to
ask for a frame. Time the page spent off the screen is listed as that and
is not a stall; before, coming back from another app counted as one.
"Copy readings" puts the readings, the browser's name and the last 30 of
those lines on the clipboard.

### One frame in flight, one command buffer a frame

That phone still stopped for seconds after the changes above, at a step of
5.1 ms on the GPU. Its readings showed stalls of 3.4 s and 11.5 s, which
may include time off the screen. The cause on the phone is not established.
WebKit bug 311598 reports that Safari on iOS stops for seconds ("the wait
on the queue gets stuck, repeatedly timing out") with as few as two command
buffers in flight, and its developers recommend one command buffer at a
time. The page sent two a frame (the frame, and the reading of the ball and
of the fastest face) and sent a frame at every refresh whether or not the
GPU had finished the one before. Now:

- A frame is one command buffer: the reading's two copies are in the
  frame's encoder.
- The display-paced loop sends a frame when the display asks for one and
  the GPU has finished the last (`onSubmittedWorkDone`). A frame sent
  behind an unfinished one is shown no sooner, and it adds its length to
  the delay between the hand and the picture.
- A grid built beside the running one compiles one shader, waits for a
  frame to be drawn, and compiles the next.

In headless Chromium on the low grid (`tools/phone.mjs`,
`tools/switch.mjs low low`): 60 frames a second with and without
timestamps, as before; on the imitated slow device 23 to 35 frames a second
(28 to 41 before); the 73 shaders of a second grid take 1.4 s with no frame
longer than 17 ms (0.2 s before, with Chromium's cache holding the same
shaders). None of this was run in Safari.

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

- Still water stays still: 0.11 mm/s after the first step and below
  0.007 mm/s after that, volume constant to seven digits.
- Sloshing (`tools/f-slosh.js`): the first mode has periods of 1.4446 to
  1.4452 s against 1.4448 s analytic on the low grid (1.4455 to 1.4458 on
  medium, 1.4448 to 1.4452 on high), and its six peaks over three periods
  are 0.999 to 1.000 times the starting amplitude (0.997 to 0.999 on
  medium, 0.998 to 0.999 on high). With the transport before this one they
  fell from 0.997 to 0.986. The eighth mode on the low grid (a wave 16
  cells long, 0.5 cells high) has the peaks 0.987, 0.974, 0.985, 0.966,
  0.964, 0.964, 0.957, 0.947, 0.953, 0.942 and 0.935 over eleven half
  periods (0.963 to 0.846 over six before) and a period of 0.4513 to
  0.4525 s against 0.4383 s analytic, 3% long (2.2% before, with the water
  placed inside a cell for the face density). On the high grid, 32 cells
  to the wave, the period is 0.4442 s and the peaks stay between 0.986 and
  1.007. The wave's energy on the low grid (`tools/f-wave-energy.js`,
  potential energy from the column depths plus the water's kinetic energy,
  averaged over each period, over the starting potential energy) is 1.04,
  1.03, 1.00, 0.98, 0.97, 0.96, 0.94, 0.91, 0.90, 0.89, 0.88 and 0.85
  over twelve periods.
- Added mass of a submerged sphere, from Newton's law (`tools/f-added.js`):
  the ball is pushed with a known force in still water without gravity, and
  its acceleration gives the mass that moves with it. With the solve
  converged: 0.996, 0.992 and 1.000 times the potential-flow value
  (2/3) pi rho R^3 on the low, medium and high grids. With the two
  iterations the page runs: 1.008, 0.997 and 1.004. No added-mass constant
  exists in the code.
- Added mass of a floating sphere (`tools/f-added-float.js`): a
  half-submerged sphere pushed down from rest without gravity has half the
  displaced mass as added mass, (1/3) pi rho R^3, because the potential is
  zero on the flat surface. Measured: 0.992, 0.996, 1.005 and 0.997 times
  that at 7.5 cells radius for four water levels within a cell, and
  1.0001, 1.0033, 1.0000 and 0.9986 at 11.25 cells.
- A sphere towed at constant speed through water without a surface
  (`tools/f-tow.js`) feels no force in potential flow. The drag coefficient
  over the second half of four radii of travel is 0.016 at 7.5 cells radius.
  It was 0.025 with the fluxes near the ball counted in whole cells, 0.090
  with the transport before this one, and 0.38 before the exact areas and
  the velocity continued into the ball without vorticity.
- A submerged sphere on a spring (`tools/f-spring.js`) should keep its
  amplitude and have the period that the potential-flow added mass gives.
  Turning points at 0.502, 1.005, 1.502, 2.004, 2.501, 3.004 and 3.500
  periods with 0.998, 0.995, 0.993, 0.990, 0.989, 0.987 and 0.986 of the
  starting amplitude: 0.4% lost per period. It was 0.6% with the fluxes
  near the ball counted in whole cells, 3% with the transport before this
  one and 15% before the exact areas.
- A floating sphere released at its rest height (`tools/f-heave.js --H=0`,
  7.5 cells radius) stays within 0.002, 0.03 and 0.08 mm of it at three
  water levels within a cell, the last with the surface exactly at the
  cell centres.
- A ball dropped onto the water (`tools/f-bob.js`): the heights of its first
  three bobs are 0.443, 0.415 and 0.393 m on the low grid, 0.449, 0.426 and
  0.406 on medium and 0.452, 0.425 and 0.405 on high at a step of 1/120 s
  (9, 10 and 12 mm apart, the two finer grids 3, 1 and 1 mm). On the low
  grid the first bob is 0.429 m at 1/60 s, 0.443 at 1/120 and 0.445 at
  1/240. On the high grid it is 0.452 m at 1/120 s and 0.465 at 1/240, so
  the entry has not converged in the step there. Without the band of
  solved air the bobs at 1/120 s are 0.449, 0.426 and 0.407 m on medium
  and 0.455, 0.429 and 0.409 m on high, and the low grid's are the same. The bobbing loses most of
  its height in three cycles
  by making waves, and afterwards the ball rides the waves that the tank
  reflects back.
- Light on a ball under still water (`tools/f-balllight.js`), lamp straight
  above: the ball's map against the closed form for a flat surface (the
  light of the cone of rays up to an angle, over the cap of the ball it
  falls on, with Fresnel's law at the surface and at the coat and the
  water's absorption). At 0° to 60° from the top the map is within 0.3%,
  at 70° 0.9% low, at 80° 1.0% high.
- A ball dragged by the hand spring (`tools/f-drag.js`) is at the same place
  to 1 mm after 5 s on the low and medium grids at 1/120 s, and on the low,
  medium and high grids at 1/60 s. The two time steps differ by 5 mm there.
  The water volume stays within 0.016% of its start during the drag
  (0.005% with the transport before this one).
- Changing the grid (`tools/f-adopt.js`): the water volume is the same to
  seven digits before and after a change, and is 259.2000 to 259.2001 l over
  six changes and the 720 steps between them. Still water carried
  through six changes has speeds of at most 0.8 mm/s in the 120 steps
  after a change. A sloshing wave carried low, medium, high, medium, low
  has periods of 1.4471 and 1.4464 s (1.4446 to 1.4458 s on one grid, 1.4448 s
  analytic). A dragged ball carried through six changes ends within 1 mm
  of where it ends on the low, medium or high grid alone.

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

The numbers of this section are from commit 3f7b3f5, before the velocity
was carried by the fluxes of the volume fraction. They were not run again
with this version: the dataset was not at hand to score a new run.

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
  (`tools/f-spheric2.js`); the result is below.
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

The table gives those faces the water's velocity, and nothing makes them
free of divergence. Water that crosses more than a cell in a step lands in
cells the solve did not cover, and such a cell can end with more water
than its volume: up to 54 cell volumes in 123 cells in the column of
Martin and Moyce below at 1/240 s. The solve therefore covers the open air that water passes through
before the next solve. The projection records, for each run of 8 cells
along x, r = ceil(cells the fastest face with water on either side crosses
in a step) - 1; the one cell is the cell next to the system, which the
solved faces already feed. A cell of open air joins the system when a cell
of the system lies within R cells of it along every axis, where R is the
largest r recorded within 2 r + 1 cells (the water has moved up to r + 1
cells since r was read). R is taken at the cell that joins and not at the
water that moves, which keeps the three passes separable; it is never
smaller than the r of water that can reach the cell. Where no face crosses
more than a cell a step, r is 0 and the system is unchanged: still water,
the standing wave and the dropped ball on the low grid give the same
digits as before.

In that column at 1/240 s (`tools/f-over.js`, read every 0.05 s) the water above
a cell's volume is at most 1.3 cell volumes in 32 cells, at 0.2 s while one
pass crosses 2.9 cells, and at most 0.16 after that; without the band it is
4.5 at 0.2 s and 54 at 0.45 s. The energy at 0.4 and 0.5 s is 0.985 and
0.980 against 0.973 and 0.950, and the front's RMS distance from the
measured one 0.58 against 0.92 (table below). At 1/960 s, where the
fastest face crosses 1.1 cells at most, the energies are the same to three
digits. Faces of the band with less than a quarter of a cell of water move
at up to 3.3 m/s where the water moves at 2.3 m/s (at 0.35 s), so the
fastest face crosses 4.8 cells a step where it crossed 4.1.

Three forms were measured before this one:

- The band around the whole system, R cells wide for the fastest face of
  the tank: energy 0.986 and 0.984. In a drag on 128×64×64 a V cycle took
  1.30 ms against 0.92 ms and a step 9.7 ms against 8.2 to 8.7 ms
  (`tools/f-prof.js --Q=high --DRAG=1`, three runs each), because the
  smoother's cells with air and water in them cost more than plain water.
  With R per run of 8 cells the V cycle takes 0.92 to 0.94 ms and the step
  8.8 to 8.9 ms, and the band adds 6000 to 10 300 cells of air to the
  system of 524 288 cells at three moments of a drag (`tools/f-band.js`
  with `--DRAG=0.4`, `1.6` and `2.4`, the fastest face at 2.5 to 3.2 cells
  a step).
- R read by a pass of its own over the velocity and the fraction: 3.1 ms a
  step. The projection has both in hand, and the band's three passes take
  0.03 to 0.06 ms.
- r = ceil(cells crossed), one cell more, wherever the tank has a face
  that crosses more than a cell: energy 0.986 and 0.985, no water above a
  cell's volume at 0.4 s. As a rule for every step it would put a layer of
  solved air on all water that moves at all, and solved air above still
  water does not stay still (see "What is not first principles").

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

**The energy the earlier transport made.** Until this version the velocity
was moved by a look-up at the point the fluid came from, corrected by a
second look-up back, both weighted by mass. For a face of air or mist next
to water the back look-up returned the water's velocity however short the
path, and half of the difference between the two fluids was added every
step. On 128×40×40 at 1/960 s the kinetic energy of the water was 4.2
times the potential energy it started with at 4 s. Two rules in the
correction held that for 2.5 s and not after: the kinetic energy rose
again from 2.8 s (0.45 at 3 s, 0.69 at 3.5 s, 1.5 at 4.5 s), and the mean
pressure on the floor between 3 and 6 s was 87 Pa under the weight of the
water at 1/960 s and 113 Pa under at 1/1920. Volume fraction and velocity
were moved by two different operators, so the energy of their product was
not kept where the density varies from cell to cell.

Velocity is now carried by the fluxes of the volume fraction (see How it
works). The same collapse, a column of 1.228 × 0.55 m in a tank 3.22 m
long on 128×40×40 (`tools/f-dambreak.js --ENERGY=1`, `tools/f-floor.js`):

| step | kinetic energy over the starting potential energy, every 0.5 s | floor pressure less the weight, 0.5 to 2.5 s | 3 to 6 s |
|---|---|---|---|
| 1/240 s | 0.36, 0.44, 0.38, 0.21, 0.18, 0.12, 0.06, 0.05, 0.06, 0.04, 0.02, 0.02 | +4 Pa | -4 Pa |
| 1/960 s | 0.36, 0.45, 0.40, 0.22, 0.21, 0.13, 0.07, 0.06, 0.06, 0.03, 0.02, 0.02 | -8 Pa | -4 Pa |
| 1/1920 s | 0.36, 0.45, 0.40, 0.22, 0.22, 0.13, 0.07, 0.06, 0.06 (to 4.5 s) | +23 Pa | 0 Pa |

The weight is 2054 Pa. The kinetic energy falls the same way at the three
steps. The floor carries the weight to 0.2% between 3 and 6 s. Between
0.5 and 2.5 s, where one sample differs from the weight by 200 Pa (RMS),
the mean is within 1.1% of it.

**Films thinner than a cell gain energy.** A column 4 cells long and 2
tall (320×64×16, 1/1920 s) spreads into a film thinner than a cell. Its
potential plus kinetic energy, which cannot pass 1, is 1.63 at 0.25 s and
1.77 at 0.3 s, and 1.24 and 1.30 with a column 4 cells tall. The transport
before this one had 1.10 and 1.08 at 0.25 s. `tools/f-budget.js` runs the
step in its two parts and reads the energy between them: over the 0.3 s
the potential energy falls by 0.89 of its start, gravity and the pressure
add 1.96 of kinetic energy, and the transport takes 0.31. The earlier
transport lost enough in a film to hide most of this.

The cause is the mass of a face. A face has half the water of each of its
two cells. For a film of thickness f cells on the floor, the face above
the film cell then has f/2 of a cell of water, though the water lies below
it: gravity works on that mass while the film thins and no water crosses
the face. Between two film cells the pressure acts on the whole face where
the film covers a share f of it. Both give the film 1/(2f) times the
acceleration of shallow water, which is right for a film half a cell thick
and too much for a thinner one. The consistent form takes the mass of each
face's control volume, and what crosses its faces, from the water's
position inside the cells; Rudman 1998 does that with a volume fraction on
a grid twice as fine. It is not built. (Placing the water inside the cell
in the projection alone, as the version before did, puts one mass in the
projection and another in the transport: a wave 16 cells long then gains
1.4% of its energy per period.)

**Energy of a fast collapse, and the three causes that were removed.** The
Martin and Moyce column below at 1/240 s crosses up to 2.9 cells in a
pass and 4.8 cells in a step by 0.4 s. `tools/f-budget.js` runs the step
in its two parts and reads the energy between them. With the transport
as it was first written the column had lost 13.5% of its energy by 0.4 s
(11.9% with one pass in a step: 0.111 of the starting energy in the
transport, 0.099 of that in the steps whose passes ran z, y, x). Three
causes were found and removed:

- The mass of a cell between the passes. The second and third pass
  divided the momentum that arrived by a mass taken from the fraction.
  The fraction after a pass is corrected for that pass's divergence, so
  it is not the mass the pass moved, and the change of velocity of the
  pass along x was applied 1 / (1 - dt du/dx) times too strongly when x
  ran last. The mass is now carried from pass to pass (see How it works).
  Loss by 0.4 s: 5.2%.
- Water above a cell's volume. With two sub-steps in a step the front
  enters cells the last solve did not cover. The velocity continued into
  them has divergence, cells ended with a fraction above 1, and the cut at
  1 removed that water with its momentum; the volume rule returned it
  spread over the tank. The fraction is no longer cut away from the ball,
  and the next solve expands the cell. Loss by 0.4 s: 3.0%, or 2.7% when
  the kinetic energy counts the water above a cell's volume, as the table
  below does.
- Cells the solve did not cover. The next solve expanded the water above
  a cell's volume, but the water had already crossed faces that no solve
  had made free of divergence. The solve now covers the open air that the
  water passes through (see "Open air" above). Loss by 0.4 s: 1.5%.

What remains at 1/240 s is 0.006 of the starting energy taken by the
transport, half of it between 0.35 and 0.4 s, and 0.008 in the exchange
between potential and kinetic energy (0.021 and 0.006 before the band).
At 1/480 s and 1/960 s the transport takes 0.001 and the exchange 0.010
and 0.004 (measured before the band; the totals at those steps did not
move). The exchange is first order in time: the water is moved with
the velocity it has at the start of the step and gravity acts after. In
the first 0.06 s, while the column falls, the sum of the two energies is
above 1 by 0.010, 0.005, 0.002 and 0.001 at 1/240, 1/480, 1/960 and
1/1920 s, which halves with the step.

The earlier fix stays: the fraction continues linearly across a tank wall
in the transport and in the face densities, where it used to repeat the
wall cell (14.7 times the starting energy in the film test of that time).

A ball bobbing at 1/60 s on 128×64×64 (`tools/f-jets.js`, four starts 0.3
to 1.1 mm apart, 5 s each, read every 20 steps): the fastest water is 0.5
to 1.0 m/s in the first 0.7 s, at most 1.6 m/s after that (one reading of
one start, at 2.7 s; 0.6 m/s in the other three) and 0.13 to 0.31 m/s
most of the time. With the transport before this one it was 0.7 to 3.8 m/s in the
first 0.7 s and up to 1.6 m/s after.

The Lobovský and SPHERIC Test 2 tables below were run again with the band
of solved air, except the 5.53 million cell row.

Lobovský, 0 < t sqrt(g/H) < 6. Levels: RMS difference from the mean of the
experiment's two repeats at the four probes, in % of H (the two repeats
differ by 0.9, 0.5 and 2.4 at H2, H3 and H4). Front: RMS difference of its
position. P1: the pressure 3 mm above the floor on the end wall, RMS
difference from the median of 100 repeats in units of rho g H, the share
of the time it is inside the experiment's 2.5% to 97.5% band, and its peak
(median peak 2.66). The experiment's clock starts when the gate starts to
move and the run has no gate. Wall time is for 1.45 s of flow on the
Radeon 760M on mains with a read-back 240 times a second, at the commit
before the band of solved air (c47b2f0); the runs of this version were
limited to 35% of the GPU and their wall time says nothing.

| cells | step | levels H1, H2, H3, H4 | all | front | P1 RMS, in the band, peak | wall |
|---|---|---|---|---|---|---|
| 160x64x16, 10.1 mm | 1/240 s | 1.9, 2.0, 1.9, 4.5 | 2.8 | 0.15 H | 0.27, 68%, 3.0 | 14.1 s |
| | 1/480 s | 1.9, 2.1, 2.0, 3.6 | 2.5 | 0.16 H | 0.21, 65%, 2.2 | 8.1 s |
| | 1/960 s | 1.9, 2.1, 2.1, 3.4 | 2.4 | 0.16 H | 0.21, 65%, 2.2 | 11.0 s |
| | 1/1920 s | 1.9, 2.1, 2.1, 3.2 | 2.4 | 0.16 H | 0.22, 65%, 2.2 | 13.3 s |
| 352x160x32, 4.6 mm | 1/480 s | 1.9, 2.0, 2.0, 4.0 | 2.7 | 0.18 H | 0.25, 59%, 2.4 | 41.7 s |
| | 1/960 s | 1.9, 2.0, 2.0, 3.5 | 2.4 | 0.18 H | 0.89, 57%, 13.2 | 50.8 s |

- The levels at H1, H2 and H3 are 1.9 to 2.1% of H at all six settings
  (1.5 to 3.0 with the transport before this one). H4, next to the end
  wall, is 3.2 to 4.5 and falls with the step on both grids.
- The front is 0.15 to 0.18 H from the measured one at every setting.
- The pressure peak is 2.2 to 3.0 against 2.66 at five settings. On the
  fine grid at 1/960 s three of the 349 samples read 7.3, 8.1 and 13.2
  between 1.06 and 1.10 s, when the returning wave closes on the end
  wall, and the RMS is 0.89 (peak 4.8 and RMS 0.32 at the commit before).
  The pressure is inside the experiment's band 57 to 69% of the time.
- No ranking against other codes follows from the record. The one table
  of computing time for this case (Zhang, Rezavand and Hu 2019,
  arXiv 1905.12302, Table 1: 583 s, 10 408 s and 187 314 s of CPU time on
  a Xeon L5520 for 64 560, 269 472 and 1 290 364 particles, 20, 40 and 80
  across H) has no error numbers, and no paper found tabulates both.

Martin and Moyce: front position Z = z/a at the 25 measured times, as RMS
and mean of (run - measured), and the water's potential plus kinetic
energy at 0.4 s (t sqrt(2g/a) = 7.4, before the front reaches the end
wall) and at 0.5 s over its potential energy at the start. Without
viscosity that sum is 1. The kinetic energy is summed over the faces, each
with half the water of its two cells, which is the mass the solver gives a
face (the numbers of earlier versions placed the water against the fuller
neighbour, which differs in the third digit here). The potential energy is
from the height of the water in each cell. 320×64×16, 20 cells per a. The
tools take the sub-steps the fastest face asks for, as the page does: at
1/240 s one pass along each axis in a step until 0.21 s and two after.
The second row forces three (`--OPTS={"autoThinc":false,"thinc":3}`).

| step | passes along each axis in a step | cells the fastest face crosses in a pass, to 0.4 s | energy at 0.4 s, 0.5 s | front RMS, mean |
|---|---|---|---|---|
| 1/240 s | 1, then 2 | 2.9 | 0.985, 0.980 | 0.58, +0.50 |
| 1/240 s | 3 | 1.4 | 0.981, 0.982 | 0.59, +0.52 |
| 1/480 s | 1 | 1.9 | 0.989, 0.982 | 0.74, +0.64 |
| 1/960 s | 1 | 1.0 | 0.995, 0.992 | 0.74, +0.64 |
| 1/1920 s | 1 | 0.45 | 0.999, 0.994 | 0.91, +0.75 |

- The energy at 0.4 s rises towards 1 as the step falls: 1.5%, 1.1%, 0.5%
  and 0.1% are lost. At 1/240 s it was 0.865 before the three causes above
  were removed, 0.959 with the transport before this one and 0.973 before
  the band of solved air (0.950 at 0.5 s, front RMS 0.92). In the first
  0.06 s the sum is above 1 by up to 0.010 at 1/240 s (see above).
- Between 0.4 and 0.5 s the runs lose 0.3 to 0.7 points more, when the
  tongue is one to two cells thick; the run with three passes gains 0.1.
- The front is ahead of the measurement by 0.50 to 0.75 a. Computations
  without viscosity are known to lead this experiment. The RMS does not
  fall with the step: it is smallest at the largest step, whose error
  slows the front, so the 0.58 is not a sign of convergence. The front is
  read from the 0.5 level of the lowest row of cells.

**SPHERIC Test 2.** The box takes the place of the ball in the solver
(`box` in the options: a fixed box with its faces along the axes, cut into
the cells by exact areas and volumes). `tools/f-spheric2.js` runs the
case on 128 K × 40 K × 40 K cells and `tools/spheric2-score.mjs` scores
it against the experiment's spreadsheet: RMS difference of the four water
depths, and the pressure impulse (the integral of the pressure over
0 < t < 6 s) at the eight sensors. The experiment's impulses from the
spreadsheet are 13392, 10961 and 9500 Pa s at P1, P2 and P3, which are the
numbers of Amaro Jr et al. 2023, Table 2, so the measure is the same.

| cells | step | impulse P1, P2, P3, difference from the experiment | P4 | P5 to P8 (top of the box) | depth RMS H1 to H4, mm | wall for 6 s of flow |
|---|---|---|---|---|---|---|
| 128x40x40, 25.2 mm | 1/240 s | +10.2%, +9.3%, -4.9% | -28% | -38%, -1%, -14%, -6% | 24, 32, 56, 19 | 16 s |
| | 1/480 s | +6.2%, +5.5%, -9.4% | -35% | -41%, +3%, -8%, -1% | 20, 28, 53, 14 | 15 s |
| | 1/960 s | +9.8%, +9.0%, -5.7% | -30% | -40%, +3%, -6%, +6% | 23, 27, 53, 17 | 25 s |
| 256x80x80, 12.6 mm, 1.64 million | 1/240 s | +8.7%, +8.4%, -5.2% | -24% | +3%, +7%, 0%, +2% | 17, 30, 41, 16 | 60 s |
| | 1/480 s | +6.1%, +5.3%, -8.3% | -26% | +5%, +13%, +3%, 0% | 19, 28, 44, 21 | 88 s |
| | 1/960 s | +4.2%, +3.1%, -10.7% | -28% | +2%, +17%, +7%, +4% | 22, 27, 51, 18 | 168 s |
| 384x120x120, 8.4 mm, 5.53 million | 1/240 s | +5.2%, +4.6%, -8.2% | -18% | +3%, -2%, -11%, 0% | 22, 27, 33, 17 | 153 s |

The first two grids were run with the band of solved air. Their runs were
limited to 35% of the GPU, so the wall times are those of the commit
before the band (c47b2f0), on the Radeon 760M on mains, with a read-back
of the probes 120 times a second at 1/240 s and 96 times a second
otherwise. Limited alike, the first grid at 1/240 s takes 46.5 s with the
band and 46.4 s without, and at 1/480 s 87.1 s with and 86.9 s without
(one run each). The third grid's row is the run of that commit.

The largest of the three errors at P1, P2 and P3 is 9.4 to 10.2% on the
first grid, 8.3 to 10.7% on the second and 8.2% on the third. At the
commit before the band the first two grids gave +6.4%, +4.7%, -9.3%,
then +5.7%, +4.8%, -9.9% and +9.1%, +8.1%, -6.4%, and +8.7%, +8.0%,
-5.6%, then +5.9%, +4.8%, -8.7% and +4.1%, +3.1%, -10.1%. At 1/960 s a
face would need 24 m/s on the first grid and 12 m/s on the second to
cross a cell in a step, so the band is empty there, and those rows still
moved by up to 0.9 points. A difference below a point between two rows
means nothing. (Two runs of the same code were not compared.) With the
fluxes near the box counted
in whole cells (the version before, see How it works) it gave +7.5%,
+7.7%, -4.9% in 159 s at 1/240 s, +5.9%, +5.8%, -6.9% in 233 s at
1/480 s and +8.9%, +8.9%, -3.7% in 441 s at 1/960 s, and the first two
grids 8.2 to 9.5% and 8.5 to 9.7%.

- With the transport before this one every sensor read about 1000 Pa
  more at 1/960 s than at 1/480 s (+38%, +51% and +45% at P1, P2 and P3),
  because that transport made energy at small steps (see "The energy the
  earlier transport made" above). Now the three steps differ by 4.5, 5.3
  and 5.5 points at P1, P2 and P3 on 1.64 million cells.
- On 1.64 million cells the impulses at P1, P2 and P3 are within 8.7% of
  the experiment at 1/240 s, within 8.3% at 1/480 s and within 10.7% at
  1/960 s. The published particle results at 1.6 million particles (Amaro
  Jr et al. 2023, Table 2, the same three sensors and the same measure)
  are within 10.7% in 2 days 14 hours on a 20-core Xeon, and within 55% in
  4 hours on a Tesla K40m. At 1/240 and 1/480 s the largest of the three
  errors is smaller than the CPU run's, and at 1/960 s it is the same to
  the digit that table gives. At the commit before the band the three
  runs took 60, 88 and 168 s, which is 86 to 240 times faster than the
  published GPU run and 1300 to 3700 times faster than the CPU run, on a
  laptop's integrated GPU; the wall time of this version at full GPU was
  not measured. The hardware is not the same, and only that paper's table
  was compared.
- On 5.53 million cells they are within 8.2% in 153 s at 1/240 s (the
  commit before the band).
- On 0.2 million cells they are within 10.2%.
- These runs take the sub-steps the fastest face asks for, which the
  tools did not do before this version. With one pass in a step, and
  before the carried mass and the uncut fraction, the runs on 1.64 million
  cells took 52, 78 and 139 s and were within 9.9%, 8.8% and 11.5%.
- What is not matched: P4, the highest sensor on the face towards the
  water, is 28 to 35% low on the first grid, 24 to 28% on the second and
  18% on the third. The sensors on top of the box are within 17% on the
  two finer grids and up to 41% off on the first, where the box is
  6.4 cells tall. The depth behind the box (H3) is 33 to 56 mm off (RMS),
  against 14 to 32 mm at the other three probes.
- The depths are named as the columns of the experiment's spreadsheet,
  where the water reaches H1 first and H3 last. The figure of the test's
  document numbers the three probes in the tank the other way round; with
  that order the run's first probe would fill 1 s before the measured one.
- The fixed box was broken from the commit that solved the hand's damper
  with the water until this one: its inertia was not set, the solve
  divided by it, and the water vanished when it reached the box.
  `npm test` has no case with the box.

**Cost.** The new transport is slower than the one it replaces. On
128×64×64 at 1/60 s (`tools/f-step.js`, on mains) a step in still water
takes 6.3 ms against 5.75 ms at the last commit, and a step in a 3 s
drag 9.9 ms (median; 8.3 to 13.6) against 7.42 ms. On 160×80×80 they
take 11.7 and 20.1 ms (slowest 25.8; measured before the fluxes near the
ball were counted in the cells' fluid volumes). Of that, the mass carried
between the passes (8 bytes a cell where the fraction alone took 4) and the
excess the solve expands cost 0.13 ms in still water and 0.6 ms in the
drag (the version without them and this one run in turn: 6.18 and
9.46 ms, 6.31 and 10.1 ms). In the drag
(`tools/f-prof.js --Q=high --DRAG=1`, two sub-steps a step, 9.26 ms a
step): the transport 5.40 ms, the pressure solve 2.72 ms and the
projection 0.59 ms. A sub-step is three passes over all cells, 0.67, 0.67
and 0.80 ms along x, y and z, and the passes for the cells near the ball,
0.16 ms for the volume and 0.25 ms for the velocity, the three axes
together (0.15 and 0.22 ms with the fluxes counted in whole cells). At
1/120 s (`tools/f-step.js --HZ=120`) a step takes 6.3 ms in still water
and 7.3 ms in the drag (6.8 to 9.5), with one sub-step. These times are
from the commit before the band of solved air and were measured at full
GPU. With the GPU limited to 35%, the same profile gives a step of 8.8 to
8.9 ms with the band and 8.2 to 8.7 ms without (two and three runs), and
the band's three passes take 0.03 to 0.06 ms.

A pass over all cells is limited by memory traffic. Plain copies on
128×64×64 run at 55 to 86 GB/s on this GPU, 0.23 ms for 32 bytes a cell,
and 21 loads a cell from the same lines cost 0.03 ms more than one. A
transport pass reads 24 bytes a cell and writes 20 (the velocity along
the pass, fraction and mass, the three carried velocities), which is
0.32 ms. With the velocity copied and not computed a pass takes 0.38 to
0.40 ms, with all its loads 0.41 to 0.49 ms, in still water 0.52 to
0.62 ms and in the drag 0.61 to 0.81 ms.

Measured and not taken:

- Sub-steps dispatched with sizes that the GPU writes
  (`dispatchWorkgroupsIndirect`), so that the page would not have to
  guess the count from an old reading. The sums of `tools/f-sum.js` were
  the same to every digit, and a step took 8.7 ms where it takes 6.3 ms:
  54 indirect dispatches a step cost about 45 µs each in Chromium.
- A thread that takes 8 cells one after the other along the pass and
  computes once what two neighbours share (each slope is otherwise
  computed three times, each flux of momentum twice, and all but one load
  of each line is the neighbour's). Same sums to every digit. Alone, the
  pass along z went from 0.78 to 0.63 ms, the pass along y stayed at
  0.64 ms and the pass along x took 1.38 ms, because the threads of a
  workgroup then each read a different line of memory. A whole step did
  not change: 6.25 ms in still water and 9.95 to 10.05 ms in the drag
  with either.


## Limits

- Features smaller than two cells (3.8 cm on the low grid) are not drawn, so
  small bubbles and spray are missing on low and appear on high.
- Waves in the tank last a long time, because nothing but the numerical
  scheme damps them.
- The step is first order in time. A collapsing column that crosses up
  to 2.9 cells a pass has lost 1.5% of its energy by 0.4 s and 2.0% by
  0.5 s, 1.1% and 1.8% at half the step and 0.5% and 0.8% at a quarter
  (see the dam break above).
- The solve covers the open air that water passes through in a step, and
  not the cell it lands in last, whose other faces take a velocity
  continued from the water. In the collapsing column at 1/240 s up to 1.3
  cell volumes of water are above their cells' volume at one time (54
  without the band). Away from the ball the next solve expands that
  water. Near the ball it is cut and returned spread over the tank.
- The band of solved air is built from the velocity of the step before.
  On the high grid at 1/120 s the dropped ball's first bob is 0.452 m with
  the band and 0.455 m without, and 0.465 m at 1/240 s either way.
- A film thinner than a cell gains energy: 1.63 to 1.77 times the
  column's starting energy in the film test, because a face is given half
  the water of each of its two cells wherever that water lies in them
  (see the dam break above).
- A wave 16 cells long loses 0.6% of its height per half period on the low
  grid, and its period is 3% long (0.4513 s against 0.4383 s).
- In SPHERIC Test 2 the highest sensor on the front of the box reads 18
  to 35% low (less on finer grids) and the depth behind the box is 33 to
  56 mm off.
- On the fine Lobovský grid at 1/960 s the pressure on the end wall has
  three samples of 7 to 13 rho g H where the experiment's median peak is
  2.66.
- A run of 960 steps sent to the GPU as one submission lost the device
  twice (VK_ERROR_DEVICE_LOST on the Radeon 760M); the same steps in
  submissions of 240 complete. `tools/fprobe.mjs` sends at most 240 steps
  at a time. The page sends one frame's steps at a time. The cause was
  not found.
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
- 128×64×64 at more than 100 frames a second is not reached on this GPU
  with the new transport. Paced by a 120 Hz display a frame is one step of
  1/120 s and a drawing in 8.3 ms. The step alone takes 6.3 ms in still
  water and 7.3 ms (median) in a drag, and the drawing took 2.4 ms at
  1280×720 when it was last measured. The passes are limited by memory
  traffic (see Cost above), and the two changes of structure that were
  tried did not shorten a step. The frame rates of the page reported
  under Measured are from before this change.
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
- Without GPU timestamps the display-paced loop times its steps from the
  times at which the browser reports frames as done (see "Devices without
  GPU timestamps"). This path was tested only with `?notime` in headless
  Chromium on a Radeon 760M, on 64×32×32, with a slow device imitated by
  running every step 20 times. It was not run on a phone: which phones have
  timestamps, how promptly their browsers report finished work, and how long
  they take to compile a grid's shaders are not known here. The readings
  panel shows what the page measured and did on the device.
- `src/waves` and `tools/waves` hold an earlier spectral wave solver that the
  page no longer uses.
