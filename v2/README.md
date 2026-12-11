# v2: water as a surface potential on a grid

A lab on the CPU, in two dimensions and in three, for a formulation that
stores no velocity and solves for no pressure. It is not in the page. Waves
and free fall are scored against v1 below. The dam break runs through the
impact on the far wall with either choice of part lengths, and the column
on a wet floor, whose jet lands on its own water, now stays finite. Thin
water (free flight, bodies, landing) is in both labs. It has no ball and no
bubbles.

## The formulation

State: the volume fraction `f` of each cell, and the velocity potential `psi`
on the water surface (Zakharov 1968: the surface potential is the variable
conjugate to the surface height). The potential inside the water is not
state. It is the harmonic function with the value `psi` on the surface, and
the values of the last step are only the solver's first guess.

One part of a step (`lab/links2d.mjs`):

1. **Geometry.** A cell is wet when `f > 1/2`, which is when its centre is
   under its PLIC line. A link between the centres of a wet and a dry cell
   is crossed by the surface at the share `theta` of its length. `psi` is
   stored at these crossings.
2. **Solve.** `Phi` at the wet centres: the five-point Laplacian over the
   wet cells and the dry cells next to them. A dry cell `d` next to the
   water has one value `E_d` of the potential, continued through the
   surface. Along each crossed link from a wet cell `c` to `d` the potential
   is the parabola through the cell behind `c`, `c` and `d`, and `E_d` is
   the value for which these parabolas miss `psi` at their crossings least
   in the sum of squares. With one link that is the face of Shortley and
   Weller (1938). The matrix is not symmetric. A linear potential is
   reproduced exactly, so a uniform flow through the grid is exact whatever
   the shape of the surface.
3. **Half a part.** At a fixed point `Phi` changes at the rate
   `-(|u|^2 / 2 + g y)`. The crossings as they are take half a part of it
   and the solve is repeated on the same wet cells. These are the
   velocities half a part later.
4. **Transport.** `f` moves with them (PLIC, split, Weymouth and Yue 2010).
   The faces of each wet cell sum to zero, which is what the Weymouth and
   Yue correction needs to conserve volume. A face between two dry cells
   takes the velocity at the surface next to it (below).
5. **Surface potential.** The crossings around each grid corner are joined
   to their mean, which makes the surface a polyline with `psi` linear along
   it. Each new crossing `Q` takes the nearest point `P` of the old polyline
   and `psi(Q) = psi(P) - dt (|u|^2 / 2 + g (y_P + y_Q) / 2) + u . (Q - P)`:
   Bernoulli at zero pressure along the path from `P` to `Q`.
6. **Solve** on the new wet cells.

For a wave of small amplitude steps 3 to 5 are kick, drift, kick. The cost
is two solves a part.

**The velocity** that steps 3 to 5 use is one field. The potential of the
solve is continued two cells further into the air, along each axis by the
cubic, parabola or line through the values there are, and the velocity at a
point is the difference of that potential across the faces around it,
linear between them. Against an exact flow its error at the crossings is
0.002, 0.001, 0.000 across the surface and 0.001, 0.001, 0.000 along it on
10, 20 and 40 cells per `a`, in units of the largest velocity times `dx / a`
(`node v2/lab/flux.mjs`). The form before, built from derivatives of `psi`
along the surface, read 0.002, 0.001, 0.001 and 0.008, 0.004, 0.002.

A face between two dry cells is in the air above the water it carries. The
continued potential has every short wave larger there than at the surface,
and with those faces in the transport the film on the floor of the dam
break grew a wave two to three cells long to the depth of the film and the
run was not finite after 0.597 s. Such a face takes the velocity field at
the surface instead: at the means of the crossings around its ends.

**Crossings near one cell centre.** When the surface passes through a cell
centre, crossings on different links lie as close as 0.0002 cells. Measured
in the dry column at 0.063 s: a cell became wet with two crossings 0.0002
and 0.046 cells from its centre whose `psi` differed by 0.666 `dx` m/s,
because the potential rises steeply around the corner where the column's
face meets the floor film. With the Shortley and Weller face on every link
that difference was divided by the distance: 14 to 27 m/s in a flow of
2 m/s. In the least squares above a crossing at the share `theta` of its
link has the weight `theta^2` at most, so a dry cell reached by a second
link takes its value from the crossing that is near it. One case is left: a
wet cell that sticks out alone, whose dry neighbours have no other link
(3D landing below).

Normals are ELVIRA (Pilliod and Puckett 2004) in 2D, which is exact for a
straight surface, and Youngs' in 3D.

Three more rules, for water that meets or leaves the solved cells:

- **Free water.** A wet cell is solved when it is in a block of two by two
  wet centres, or next to such a cell. Narrower water has no values of
  `Phi` but those on its own links, and the pressure across it is of the
  order of its width. It moves in free flight: each cell of it holds its own
  velocity, its momentum moves with the water through the faces, and gravity
  acts as half a part before and after the transport. A cell with no solve
  has no pressure to keep water out, so water that would fill it past 1
  stays in the cell it was leaving.
- **Bodies.** The solved cells joined through faces are a body, and `psi`
  of a body is free by a constant. Each body has its own values in the dry
  cells around it: with one value a cell, two bodies of the dam break
  3 cells apart mixed potentials that differ by a constant nothing has set,
  and a face read 76 m/s at 0.685 s. When the surface first runs from one
  body to another, the constant between them is the difference of `psi`
  where they meet, and the smaller body is shifted by it.
- **New bodies.** A body none of whose crossings has a surface to come from
  was free water: velocities by cell, which need not be the gradient of
  anything. Its potential is the one whose differences between its cells
  miss those velocities least in the sum of squares, and `psi` at a crossing
  is that potential taken from the cell to the crossing with the cell's
  velocity. The rule before took `psi` from crossing to crossing with each
  cell's velocity, which depends on the path when the velocities differ. A
  ball 3 cells across, whose crossings lie 0.01 to 0.03 cells from the cell
  centres, reached 18 m/s on a face with it and 8.2 cells off its parabola.
  The path dependence itself was not observed; the fault went with the
  change.
- **New crossings.** A crossing at a solved cell all of whose water was free
  before the part has no surface it moved from, even when another body's
  surface is within reach. Without this a disc 1.2 cells in radius that
  became a body 1.2 cells above a pool took the pool's `psi` and kept 0.011
  of its horizontal momentum before it touched the water. It keeps 0.970.
- **Landing.** Free water that comes to a cell of the surface joins it at
  the velocity `u` of the flow there. The momentum of a potential flow is
  the integral of `psi n` over its surface, so a change of `psi` on a piece
  of surface gives momentum along the normal `n` only. The part of the
  impulse `m (u_free - u)` along `n` passes to `psi` there. The part along
  the surface has no potential flow to go to and is lost: it is the vortex
  sheet a potential cannot hold.

Numbers that are free: the grid, the solver tolerance (1e-12), the share of
a cell the fastest face that carries water may move in a part (0.4). One
numerical floor: `theta >= 1e-4`. One rounding margin: a cell's water
counts as all free when the free share is within 1e-9 of it. The weight
`(n . a)^2` of the last version, which was not derived, is gone with the
velocity it belonged to.

## Scores

All runs are in this folder. v1 numbers are from `tools/f-slosh.js --Q=low`
(3D, 64 x 32 x 32, two pressure iterations, 1/120 s) and from the main
README. The comparison is not like for like: the lab is 2D with a converged
solve.

Standing wave, steepness 0.1, 6.2 periods, 1/120 s (`node v2/lab/wave.mjs`).
The period is compared with the third-order period of a standing wave of
that amplitude (Tadjbakhsh and Keller 1960), which is 0.11% to 0.125% longer
than the linear one here. v1 was measured against the linear period, so its
row is its measured error less that shift, not a new run.

| cells per wavelength | 64 | 32 | 16 | 8 | 4 |
|---|---|---|---|---|---|
| period error, v2 | -0.01% | 0.00% | +0.15% | +0.89% | +3.99% |
| period error, v2 with the Shortley and Weller face on every link | -0.01% | 0.00% | +0.20% | +1.18% | +5.18% |
| period error, v2 with the ghost fluid link | +0.04% | +0.16% | +0.73% | +2.7% | +8.0% |
| period error, v1 | +0.22% | +0.57% | +1.9% | +7.3% | +22.4% |
| amplitude kept, v2 | 0.995 | 0.993 | 0.985 | 0.954 | 0.813 |
| amplitude kept, v1 | 1.002 | 0.991 | 0.996 | 0.889 | 0.514 |

Volume changes by at most 1.9e-9.

Steepness 0.3 over 12 periods
(`node v2/lab/wave.mjs --MODES=2,4 --AK=0.3 --PERIODS=12.2`): the period is
1.03% and 1.10% longer than the linear one and within +0.01% and -0.04% of
the third-order one, at 64 and 32 cells per wavelength. The peaks do not
grow: the highest is 0.997 early and 0.997 late at 64 cells, 0.991 and 0.979
at 32. Volume changes by 1.3e-8 and 3.6e-9.

Where the period error of the form before came from, from the discrete
system solved for one Fourier mode under a flat surface (scripts not in the
repository; not done again for the least squares value):

- With the plain link `(psi - Phi) / theta` the mean error over the height
  of the surface in its cell is 0.47% at 16 and 1.8% at 8 cells per
  wavelength. With the Shortley and Weller face it is -0.04% and 0.24%.
- With the water flux near the surface integrated exactly the error is
  1.3% at 8 cells per wavelength for every height. That is the five-point
  Laplacian.
- A compact nine-point Laplacian with the same surface links was not
  better in that model (0.6% at 8 cells per wavelength). It is sixth order
  for a harmonic function in the interior, so the limit is then in the
  links and in the height the surface is given, not in the interior. Not
  built.

Rippled slab in free fall, 20 cells (`node v2/lab/fall.mjs`): the ripple
keeps its amplitude to three decimals at 4 and 16 cells per wavelength.
Volume changes by at most 1.5e-11 and the energy reads 1.00000.

Water at rest in a box at an angle (`node v2/lab/tilt.mjs`), 64 x 64 cells,
0.5 s. It has to stay at rest. With the surface along the grid it does, to
5e-12 cells. At slopes 0.25, 0.5 and 1 the sawtooth on the surface stays
under 4.6e-4, 1.1e-3 and 9.7e-5 cells and the fastest face under 1.3e-3,
5.3e-3 and 2.7e-3 of `sqrt(g dx)`.

Energy of water released from rest, as a share of the energy that is free
to move, 160 x 64 cells (`node v2/lab/energy.mjs`). The kinetic energy is
each face's velocity squared times the water around the face:

| case | 0.06 s | 0.12 s | 0.18 s | 0.24 s | 0.30 s |
|---|---|---|---|---|---|
| smooth hump on a layer | 0.9995 | 0.9979 | 0.9936 | 0.9885 | 0.9877 |
| column on a dry floor | 1.0003 | 1.0007 | 1.0049 | 1.0050 | 0.9988 |
| column on a dry floor, form before | 1.0003 | 1.0002 | 1.0005 | 1.0013 | |
| column on a wet floor | 0.9992 | 1.0010 | 1.0123 | 1.0191 | 0.9923 |

The dry column reads 0.5% high at 0.18 and 0.24 s, more than the form
before, and that is not traced. The last version of this file also printed
the kinetic energy in the form of the solve; that form belonged to the
Shortley and Weller face and is gone.

**The wet-floor column now stays finite**, where every form before stopped
by 0.24 s. At 0.2057 s the jet from the foot of the column lands on its own
layer and closes a cavity. The form before then had `psi` differ by
0.052 m^2/s between two surface points 0.9 cells apart, 20 m/s. What the
circulation around the cavity does in the run now was not traced. The
volume changes by -1.7e-4 by 0.30 s and 446 crossings are new, and the
energy reads 1.9% high at 0.24 s.

Disc of water thrown at (1, 1.5) m/s, 0.25 s, 96 x 64 cells
(`node v2/lab/drop.mjs --R=0.4,0.8,1.2,1.5,2,3,6`). The centre of mass
follows a parabola. Before the free water rule a disc with no wet centre
stopped in the air.

| radius, cells | 0.4 | 0.8 | 1.2 | 1.5 | 2 | 3 | 6 |
|---|---|---|---|---|---|---|---|
| centre off the parabola, cells, in 26 to 31 cells of flight | 5.2 | 0.65 | 0.32 | 0.20 | 0.11 | 0.05 | 0.01 |
| energy / first | 1.043 | 1.002 | 1.004 | 1.002 | 1.001 | 1.000 | 1.000 |
| volume change | 2e-16 | 2e-16 | 6e-13 | -1e-10 | -6e-11 | -2e-10 | -2e-10 |
| moves as | free | free | free and solved in turn | solved | solved | solved | solved |

The 0.4 cell disc is held in 4 cells, none of them half full, and PLIC
places water that thin wrongly: its centre is 5.2 cells off after 31.

Disc thrown at (1, -1) m/s into a pool 12 cells deep, 128 x 40 cells
(`node v2/lab/land.mjs --R=0.8,1.2,3,6`). The side walls are 52 cells away,
so the horizontal momentum of all the water has to stay that of the disc.
The disc touches the pool at about 0.03 s.

| radius, cells | 0.8 | 1.2 | 3 | 6 |
|---|---|---|---|---|
| horizontal momentum / first, 0.02 s | 0.92 | 0.97 | 0.995 | 0.998 |
| horizontal momentum / first, 0.04 s | 0.15 | 0.11 | 0.79 | 0.96 |
| horizontal momentum / first, 0.10 s | 0.13 | 0.06 | 0.64 | 0.91 |
| energy / first at 0.12 s | 0.997 | 0.994 | 0.975 | 0.956 |
| volume change | -4e-12 | -4e-5 | -4e-6 | -4e-12 |

**Horizontal momentum is not conserved on landing.** Free water loses the
part along the surface by the landing rule. For a solved disc the loss was
not traced. What the model drops there is the difference of `psi` between
the two surfaces along the contact, which is the same vortex sheet. The
0.8 cell disc reads 0.92 at 0.02 s, before it touches: its lowest water is
then within a cell of the pool's surface and moves with the faces there.

The same 8 mm disc dropped at 1 m/s on three grids
(`node v2/lab/land.mjs --R=0.8 --U=0 --PER=1,2,4`), kinetic energy of all
the water over that of the disc at the start:

| disc radius, cells | 0.8 (free) | 1.6 | 3.2 |
|---|---|---|---|
| 0.04 s | 0.90 | 0.98 | 1.09 |
| 0.06 s | 0.42 | 0.60 | 0.76 |
| 0.10 s | 0.16 | 0.13 | 0.17 |

The three grids agree at 0.10 s and not at 0.06 s, so the landing of free
water is not shown to converge to the landing of resolved water. A finer
grid was not run.

Dam break of Martin and Moyce, 320 x 64 cells, 20 per `a`
(`node v2/lab/dam.mjs --T=0.6`):

| | v2 | v2, form before | v1 (main README) |
|---|---|---|---|
| energy / initial at 0.1 to 0.5 s | 1.001, 1.004, 1.004, 1.003, 1.001 | 1.006, 1.017, 1.017, 1.018, 0.999 | 0.985 to 0.999 at 0.4 s |
| front against the experiment, rms | 0.77 `a` ahead | 0.82 `a` ahead | 0.58 to 0.91 `a` ahead |
| volume change to 0.6 s | -2.4e-9 | -2.9e-9 | |

v2 is in v1's range on the front and closer to 1 on the energy. The impact
on the far wall is at 0.52 s.

**The run no longer depends on the lengths of the parts.** With parts that
end at fixed times and with parts set by the fastest face alone it runs
through the impact: the energy reads 0.993 and 0.998 at 0.6 s. The form
before was not finite after 0.567 s with the second choice. That choice was
taken on to 0.7 s: energy 0.993 at 0.65 s and 0.982 at 0.7 s, and no face
over 8 m/s in any of its 1154 parts. The fastest faces are 4.8 m/s at the
foot of the far wall at 0.517 s, where the front turns up the wall, and
4.8 m/s at the tip of the jet on the wall at 0.619 s, in a flow whose front
runs at 2.2 m/s. From 0.65 s the water climbing the wall breaks into bodies
and free water, 178 crossings are new, and the volume change grows from
-2.0e-9 at 0.6 s to -7.3e-5 at 0.7 s.

The sawtooth on the water behind the front (rms of the fourth difference of
the column heights, over 16) is 0.002 to 0.021 cells to 0.5 s. On the film
between the front and the wall after the impact it is 0.01 to 0.11 cells on
a depth of 1.3 to 1.7 cells, which is not small.

Published numbers for context, not run here and on different cases:
interFoam needs about 380 cells per wavelength and still has the crest
velocity 17% high after 5 periods at Courant 0.15 (Larsen, Fuhrman and
Roenby 2019, arXiv 1804.01158); a free-surface lattice Boltzmann solver
needs 100 to 800 cells per wavelength for 2 to 5 usable periods
(Schwarzmeier et al., arXiv 2206.11637).

## Three dimensions

`lab/links3d.mjs` is the same scheme on a grid of cubes: the seven-point
Laplacian with one value a dry cell and body, PLIC planes, three transport
sweeps, the same velocity field, and the same rules for free water, bodies,
new bodies, new crossings and landing (a cell is solved when it is in a
block of two by two by two wet centres or next to such a cell). One thing
is new.

- **The surface.** The links are the edges of the cubes whose corners are
  cell centres. The crossings on the edges of a cube are joined to their
  mean, those on each of its square faces to their mean, and the surface is
  the triangles (crossing, face mean, cube mean) with `psi` linear on each.
  A new crossing takes the nearest point of these triangles. For a flow that
  does not change along `z` they are the 2D polyline drawn out along `z`.

Against an exact flow (`node v2/lab/flux3d.mjs --PER=5,10`) the error of the
velocity at the crossings is 0.012, 0.004 across the surface and 0.007,
0.004 along it at 5 and 10 cells per `a`. The velocity built on the surface
(form 8) read 0.011, 0.005 and 0.023, 0.011. 20 cells per `a` was not run.

Scores, all on the CPU:

Standing wave along `x`, as in the 2D table, on 64 x 32 x 4 cells
(`node v2/lab/wave3d.mjs --MODES=8,16,32`; 64 and 32 cells per wavelength
were not run again):

| cells per wavelength | 16 | 8 | 4 |
|---|---|---|---|
| period error, 3D | +0.15% | +0.89% | +3.99% |
| period error, 2D | +0.15% | +0.89% | +3.99% |
| amplitude kept, 3D | 0.985 | 0.953 | 0.808 |
| energy kept, 3D | 0.978 | 0.902 | 0.630 |

The columns of one `x` differ along `z` by at most 9e-10 cells at the end.

The grid of v1's low setting, 64 x 32 x 32 cells
(`node v2/lab/wave3d.mjs --NZ=32 --MODES=8` and
`--NZ=32 --AK=0.03 --MODES=4:2,8:4,16:8`). The last three vary along `x` and
`z` with crests on the diagonal, at steepness 0.03 so that the linear period
is the reference:

| wave | cells per wavelength | period error | form before | amplitude kept | energy kept |
|---|---|---|---|---|---|
| along x, steepness 0.1 | 16 | +0.15% against third order | +0.20% | 0.985 | 0.978 |
| diagonal | 22.6 | +0.02% | +0.03% | 0.999 | 0.995 |
| diagonal | 11.3 | +0.31% | +0.33% | 0.997 | 0.997 |
| diagonal | 5.7 | +2.35% | +2.20% | 0.984 | 0.941 |

v1 on this grid, the wave along `x` at 16 cells per wavelength: +1.9% and
amplitude 0.996 (2D table above). v1 was not run on the diagonal waves. The
shortest diagonal wave is 0.15% worse than with the form before; the others
are better. The solves take 67 iterations a part on this grid.

Rippled slab in free fall, ripple along `x` and `z`, 16 x 64 x 16 cells
(`node v2/lab/fall3d.mjs`): amplitude 1.000 at 4, 8 and 16 cells per
wavelength, energy 1.00000, volume to 1e-11.

Water released in the corner of a box, so that it spreads along `x` and `z`
at once (`node v2/lab/energy3d.mjs --PER=10`), 10 cells per `a`,
40 x 32 x 40 cells. Energy as a share of the energy free to move, and the
sawtooth on the column heights along `x`:

| case | 0.06 s | 0.12 s | 0.15 s | sawtooth, cells | volume |
|---|---|---|---|---|---|
| round hump on a layer | 1.0002 | 0.9955 | 0.9953 | at most 0.016 | -3.8e-11 |
| round hump, form before | 1.0001 | 0.9948 | 0.9942 | at most 0.006 | -4.5e-11 |
| square column, dry floor | 1.0009 | 1.0027 | 1.0071 | | -4.9e-11 |
| square column, form before | 1.0013 | 1.0040 | 1.0032 | | -1.8e-11 |

The hump's sawtooth is larger than with the form before (0.016 against
0.006 cells), and the column reads 0.7% high at 0.15 s against 0.3%. Not
traced.

**The column no longer depends on the solver tolerance.** With the solver
stopped at 1e-9 in place of 1e-12 the energies are the same to four
decimals and the volume changes by -7.6e-8 (29 iterations a part in place
of 39). The form before was not finite after 0.1246 s there. The fastest
face in the column at the ends of its 36 steps is 2.63 m/s.

**20 cells per `a` was not run.** One run of both cases did not finish in
25 minutes of one core at low priority with the form before.

Ball of water thrown at (1, 1.5, 0.5) m/s for 0.2 s, 56 x 44 x 36 cells
(`node v2/lab/drop3d.mjs`):

| radius, cells | 0.8 | 1.5 | 3 | 5 |
|---|---|---|---|---|
| centre off the parabola, cells, in 25 to 27 cells of flight | 2.20 | 0.56 | 0.13 | 0.05 |
| mean velocity off free flight, of the launch speed | 8e-16 | 2e-3 | 4e-5 | 1e-5 |
| volume change | -3e-11 | -6e-12 | -2e-10 | -2e-10 |
| moves as | free | free and solved in turn | solved | solved |

The ball 1.5 cells in radius has a block of two by two by two wet centres
only when its centre is near a grid corner, so it changes between free and
solved during the flight. With `psi` of each new body taken from
crossing to crossing its centre was 8.2 cells off and a face reached
18 m/s. The momentum is right in every row. The centre is not: it ends
2% and 8% of the flight off in the two small balls (Youngs' normals, see
Not there yet).

Ball thrown at (1, -1, 0) m/s into a pool 10 cells deep, 56 x 28 x 40 cells
(`node v2/lab/land3d.mjs`). The side walls are 22 cells away:

| radius, cells | 0.8 | 1.5 | 3 |
|---|---|---|---|
| horizontal momentum / first, 0.02 s | 0.98 | 0.995 | 0.999 |
| horizontal momentum / first, 0.04 s | 0.11 | 0.21 | 0.76 |
| horizontal momentum / first, 0.08 s | 0.08 | 0.08 | 0.60 |
| energy / first at 0.1 s | 1.000 | 0.998 | 0.995 |
| fastest face, m/s | 1.9 | 4.1 | 22.7 |
| volume change | -8e-11 | -8e-13 | -1e-9 |
| lands as | free | free and solved in turn | solved |

The same loss of horizontal momentum as in 2D. In the 3 cell row the two
bodies are matched once and a face reads 22.7 m/s at 0.0436 s, at a wet
cell that sticks out alone at the rim of the contact (see Not there yet).

Where the time goes was measured before this version (two solves 77% of a
part, normals 9%, the surface with the nearest-point search 2%, on
64 x 32 x 32 cells) and not again. The times are JavaScript on one core and
say nothing about a GPU.

Iterations of the two solves a part (BiCGStab with one symmetric
Gauss-Seidel sweep, to 1e-12, starting from the last two solves carried on
in time): 43 for the hump and 39 for the column at 10 cells per `a`, 59, 57
and 46 for the waves on 64 x 32 x 4 cells, 67 on 64 x 32 x 32. A multigrid preconditioner is not built, and it is what a GPU
version needs. The tolerance trades iterations for volume, because the
transport needs faces that sum to zero: 1e-12 is kept.

## Prior art

A literature search in this session found no solver that combines a grid
Laplace solve, a volume fraction and a Bernoulli-updated surface potential
and runs through splashing. That is the result of one search, not a proof.
The closest work: Garzon, Adalsteinsson, Gray and Sethian 2005 and Garzon,
Gray and Sethian 2009 (level set with a boundary integral, potential
extended in a band, through pinch-off); Hanssen et al. 2018 and Robaux and
Benoit 2021 (harmonic polynomial cells with an immersed surface, single
valued, stop at breaking, filter every step); Da et al. 2016 (surface only,
avoid the potential).

## Forms that were replaced, and why

1. Potential at wet cell centres and in ghost cells, pressure solve
   (`lab/luke2d.mjs`, `--SCHEME=luke`, kept as the base class for PLIC, the
   transport and the solver). Period error 0.40% at 16 cells per wavelength.
   The dam break is not finite after 0.096 s: a ghost value is amplified by
   `(1 - theta) / theta`.
2. `psi` at the feet of the cut cells, full cells as the unknowns, links by a
   least squares fit. Best periods of all forms (0.28% at 16 cells per
   wavelength), dam break not finite between 0.11 and 0.28 s in every
   variant. Cause, found later in form 4: two surface points 0.04 cells
   apart held independent potentials, and their difference over that
   distance was 8 m/s.
3. The second-order face velocity of Shortley and Weller with the second
   derivative taken from the solve before, to keep the matrix symmetric.
   Unstable: waves grow 1.4% to 14% in 5.5 periods and the free fall is not
   finite. Solved in the matrix it is stable, and it is the current form.
4. `psi` at polyline vertices on the grid corners. First form to pass the dam
   break, once the velocity and the new values were made continuous
   functions of position. Period error 3.3% at 16 cells per wavelength,
   because a corner value is the mean of two columns.

5. The symmetric ghost fluid link and a first-order step in time (gravity
   as a leapfrog, the kinetic term explicit). Period errors 3 to 16 times
   larger (table above), and an energy excess that was half time stepping.

6. The velocity of the solve's faces interpolated to the surface. First
   order (see The velocity at the surface), and the cause of the sawtooth.
7. Derivatives along the surface from crossings on parallel links only,
   which are always a whole cell apart, in place of the next crossing along
   the surface. Tried for the failure with three crossings near one cell
   centre. Second order against the exact flow (0.009, 0.003, 0.001 across
   and 0.019, 0.011, 0.005 along in 2D) and the hump's sawtooth fell to
   0.0044 and 0.0028 cells at 10 and 20 cells per `a`. But the 3D column was
   not finite by 0.06 s, with an air pocket at its foot at 0.059 s, and the
   2D dam break by 0.53 s. Not traced, and taken out.

8. The velocity built on the surface: at each crossing the derivative of
   `psi` along the surface, from the parabola through the crossing and the
   next one on each side, and the derivative of the solve's parabola along
   the link, joined with the weight `(n . a)^2`. Second order against the
   exact flow and the fix for the sawtooth of form 6. But each crossing had
   its own velocity from differences of `psi` over the distance to the next
   crossing, and that weight was not derived. Replaced by the one velocity
   field of the continued potential.
9. The Shortley and Weller face on every crossed link, each link on its
   own. Crossings near one cell centre then divide their difference of `psi`
   by their distance (measured above: 14 to 27 m/s). It ended the dam break
   at 0.567 s with parts set by the fastest face, and the 3D column at
   0.1246 s with the solver stopped at 1e-9. Replaced by one value a dry
   cell, by least squares over its links.
10. The continued potential's own differences on the faces between dry
    cells. The dam break was not finite after 0.597 s (see The velocity).
11. `psi` of a body made from free water taken from crossing to crossing.
    It depends on the path when the cells' velocities differ (18 m/s in a
    ball 3 cells across). Replaced by the least squares potential of the
    cells' velocities.

What the current form keeps from these: exactness for a linear potential
(without it a ripple on a falling slab grows 11 times in 20 cells), values
and velocities that are continuous in position, and the surface's own
velocity on the faces of the surface cells (copying it from one row deeper
tripled the period error).

## Not there yet

- **A wet cell that sticks out alone.** Its dry neighbours have one link
  each, so each takes the Shortley and Weller value, and crossings 0.005 to
  0.07 cells from its centre again divide differences of `psi` by that
  distance. Measured where a ball 3 cells in radius meets a pool in 3D: a
  face reads 22.7 m/s at 0.0436 s in a flow of 1.4 m/s, for five parts,
  until that water leaves as free water. The run stays finite. With only
  the cells of the blocks solved (a scratch copy, not in the repository) the
  fastest face there is 4.6 m/s and the run takes 67 parts in place of 137,
  but the volume changes by -1.9e-4 in place of -1.2e-9, because a wet cell
  with no solve next to a solved one is clipped when it is full. Not
  adopted, and not solved.
- **A body of water that meets itself.** A jet that lands on its own water
  closes a loop, and the circulation around the loop is a jump of `psi`
  that a single-valued `Phi` cannot hold. The wet-floor column now runs
  through this (table above), but what the scheme does with the jump was
  not traced, and the volume changes by -1.7e-4 there. It needs a jump of
  `Phi` carried on a cut through the water, or vorticity as state. Not
  built.
- **Momentum along the surface is lost when water meets water** (landing
  tables above), for the same reason: no vortex sheet.
- **Small drops drift off their path.** The momentum of free water is exact
  (to 8e-16 in 3D), but the centre of a ball 0.8 cells in radius is 2.2
  cells off its parabola after 27 cells, and one 1.5 cells in radius 0.56
  cells off: PLIC with Youngs' normals moves water that thin at the wrong
  rate. In 2D with ELVIRA the same radii are 0.65 and 0.20 cells off.
- Volume changes by up to 7e-5 when bodies break up and merge (dam break
  after 0.65 s, landing of the 1.2 cell disc): a solved cell that pushes
  water into a full cell with no solve is clipped.
- A potential holds no vorticity. `tools/f-detail.js` measures that v1's
  interior is not irrotational in a fast drag (circulation 25 to 40 mm/s rms
  against 66 to 96 mm/s speed); whether that is physical is not known.
- A closed cavity is treated as a vacuum and collapses; it needs one
  unknown constant, which is one more row of the solve.
- No solid and no GPU version, so no speed is measured. A part has two
  solves over the wet cells with a matrix that is not symmetric (BiCGStab
  with one Gauss-Seidel sweep in the lab: 91 to 94 iterations a part to
  1e-12 for the 2D waves, 39 to 59 in 3D) and transports one scalar; v1
  transports four. No multigrid.
- The resampling of `psi` along the surface is linear. The amplitude lost
  at 8 and 4 cells per wavelength (0.954, 0.813) did not change with the
  surface link, the time stepping or the solve.
- The landing of free water is not shown to converge to the landing of
  resolved water (grid table above).

## References

Zakharov 1968, J. Appl. Mech. Tech. Phys. 9. Gibou, Fedkiw, Cheng, Kang
2002, J. Comput. Phys. 176. Weymouth and Yue 2010, J. Comput. Phys. 229.
Martin and Moyce 1952, Phil. Trans. R. Soc. A 244. Shortley and Weller
1938, J. Appl. Phys. 9.
