# v2: water as a surface potential on a grid

A two-dimensional lab, on the CPU, for a formulation that stores no velocity
and solves for no pressure. It is not in the page. Waves and free fall are
scored against v1 below; the dam break fails at the far wall. It has no
ball, no bubbles and no third dimension yet.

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
2. **Solve.** `Phi` at the wet centres: the five-point Laplacian, written
   as the four face velocities of each wet cell summing to zero. A face
   between two wet cells has the difference of their `Phi`. A face on a
   crossed link has the derivative, at the face, of the parabola through
   the cell on the other side, the centre and the crossing (Shortley and
   Weller 1938). The matrix is not symmetric. Every face velocity is exact
   for a linear potential, so a uniform flow through the grid is exact
   whatever the shape of the surface.
3. **Half a part.** At a fixed point `Phi` changes at the rate
   `-(|u|^2 / 2 + g y)`. The crossings as they are take half a part of it
   and the solve is repeated on the same wet cells. These are the
   velocities half a part later.
4. **Transport.** `f` moves with them (PLIC, split, Weymouth and Yue 2010).
   The faces of each wet cell sum to zero, which is what the Weymouth and
   Yue correction needs to conserve volume. A face between two dry cells at
   the surface takes the surface's velocity: along the surface the
   derivative of `psi`, across it the face velocities around.
5. **Surface potential.** The crossings around each grid corner are joined
   to their mean, which makes the surface a polyline with `psi` linear along
   it. Each new crossing `Q` takes the nearest point `P` of the old polyline
   and `psi(Q) = psi(P) - dt (|u|^2 / 2 + g (y_P + y_Q) / 2) + u . (Q - P)`:
   Bernoulli at zero pressure along the path from `P` to `Q`.
6. **Solve** on the new wet cells.

For a wave of small amplitude steps 3 to 5 are kick, drift, kick. The cost
is two solves a part.

Numbers that are free: the grid, the solver tolerance (1e-12), the share of
a cell the fastest face may move in a part (0.4). One numerical floor:
`theta >= 1e-4`.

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
| period error, v2 | -0.01% | +0.01% | +0.21% | +1.17% | +5.2% |
| period error, v2 with the ghost fluid link | +0.04% | +0.16% | +0.73% | +2.7% | +8.0% |
| period error, v1 | +0.22% | +0.57% | +1.9% | +7.3% | +22.4% |
| amplitude kept, v2 | 0.996 | 0.992 | 0.987 | 0.954 | 0.812 |
| amplitude kept, v1 | 1.002 | 0.991 | 0.996 | 0.889 | 0.514 |

Volume changes by at most 1.8e-9.

Steepness 0.3 over 12 periods
(`node v2/lab/wave.mjs --MODES=2,4 --AK=0.3 --PERIODS=12.2`): the period is
1.05% and 1.07% longer than the linear one and within +0.03% and -0.07% of
the third-order one, at 64 and 32 cells per wavelength. The peaks do not
grow: the highest is 0.993 early and 0.983 late at 64 cells, 0.988 and 0.954
at 32.

Where the remaining period error comes from, from the discrete system
solved for one Fourier mode under a flat surface
(scripts not in the repository):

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
keeps its amplitude to three decimals at 4, 8 and 16 cells per wavelength.
Volume changes by at most 1.5e-11 and the energy reads 1.00000.

Energy of water released from rest, as a share of the energy that is free
to move, 160 x 64 cells (`node v2/lab/energy.mjs`):

| case | 0.06 s | 0.12 s | 0.15 s | 0.24 s |
|---|---|---|---|---|
| smooth hump on a layer | 0.9996 | 0.9992 | 0.9981 | 0.9876 |
| column on a dry floor | 1.0024 | 1.0089 | 1.0100 | |
| column on a wet floor | 1.0032 | 1.0217 | 1.0354 | |

Before the half part (step 3) the wet-floor case read 1.074 at 0.15 s and
1.037 with parts a quarter as long, so about half of its excess was the
time stepping. Before the Shortley and Weller face the hump read 0.9928 at
0.15 s. What remains in the two columns does not shrink with the part
length. The wet-floor run was not finite at 0.24 s before these changes,
after the jet from the foot of the column closes a cavity, and has not been
rerun past 0.15 s.

Dam break of Martin and Moyce, 320 x 64 cells, 20 per `a`
(`node v2/lab/dam.mjs --T=0.5`):

| | v2 | v1 (main README) |
|---|---|---|
| energy / initial at 0.1 to 0.5 s | 1.006, 1.012, 1.030, 1.004, 1.019 | 0.985 to 0.999 at 0.4 s |
| front against the experiment, rms | 0.82 `a` ahead | 0.58 to 0.91 `a` ahead |
| volume change | -1.7e-9 | |

v2 is not better than v1 here, and **it does not get through the impact on
the far wall**. At 0.537 s the water climbing the wall is one cell wide and
broken by gaps under a cell, the links there read 4 to 7 m/s, and at 0.546 s
a drop with one wet cell moves at 43 m/s. The first version of this file
said the run goes through the impact. That was true of the first-order time
stepping only, and it fails the same way with either surface link now.

Published numbers for context, not run here and on different cases:
interFoam needs about 380 cells per wavelength and still has the crest
velocity 17% high after 5 periods at Courant 0.15 (Larsen, Fuhrman and
Roenby 2019, arXiv 1804.01158); a free-surface lattice Boltzmann solver
needs 100 to 800 cells per wavelength for 2 to 5 usable periods
(Schwarzmeier et al., arXiv 2206.11637).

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

What the current form keeps from these: exactness for a linear potential
(without it a ripple on a falling slab grows 11 times in 20 cells), values
and velocities that are continuous in position, and the surface's own
velocity on the faces of the surface cells (copying it from one row deeper
tripled the period error).

## Not there yet

- **Water the grid cannot resolve as a potential.** A sheet or a jet one
  cell wide, a neck or a gap under a cell, a drop of one wet cell: the
  crossings on its two sides hold values that are not tied to each other,
  and the dam break fails there (above). A drop with no wet centre has no
  surface point at all and loses its velocity. Pressure across water this
  thin is of the order of its thickness, so the consistent model for it is
  free flight with its own momentum, and its momentum has to pass to the
  surface potential where it lands. Not built.
- Energy rises 1% to 3.5% in the two column collapses (above). The cause of
  the part that is not time stepping is not isolated.
- A potential holds no vorticity. `tools/f-detail.js` measures that v1's
  interior is not irrotational in a fast drag (circulation 25 to 40 mm/s rms
  against 66 to 96 mm/s speed); whether that is physical is not known.
- Two bodies of water that meet are not brought to one gauge. A closed
  cavity is treated as a vacuum and collapses; it needs one unknown
  constant, which is one more row of the solve.
- No solid, no third dimension, no GPU version, so no speed is measured. A
  part has two solves over the wet cells with a matrix that is not
  symmetric (BiCGStab in the lab, 54 to 92 iterations a part to 1e-12) and
  transports one scalar; v1 transports four.
- The resampling of `psi` along the polyline is linear. The amplitude lost
  at 8 and 4 cells per wavelength (0.954, 0.812) did not change with the
  surface link or the time stepping.

## References

Zakharov 1968, J. Appl. Mech. Tech. Phys. 9. Gibou, Fedkiw, Cheng, Kang
2002, J. Comput. Phys. 176. Weymouth and Yue 2010, J. Comput. Phys. 229.
Martin and Moyce 1952, Phil. Trans. R. Soc. A 244. Shortley and Weller
1938, J. Appl. Phys. 9.
