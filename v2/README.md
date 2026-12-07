# v2: water as a surface potential on a grid

A two-dimensional lab, on the CPU, for a formulation that stores no velocity
and solves for no pressure. It is not in the page. It passes three tests in
two dimensions and is scored against v1 below. It has no ball, no bubbles and
no third dimension yet.

## The formulation

State: the volume fraction `f` of each cell, and the velocity potential `psi`
on the water surface (Zakharov 1968: the surface potential is the variable
conjugate to the surface height). The potential inside the water is not
state. It is the harmonic function with the value `psi` on the surface, and
the values of the last step are only the solver's first guess.

One step (`lab/links2d.mjs`):

1. **Geometry.** A cell is wet when `f > 1/2`, which is when its centre is
   under its PLIC line. A link between the centres of a wet and a dry cell
   is crossed by the surface at the share `theta` of its length. `psi` is
   stored at these crossings.
2. **Solve.** `Phi` at the wet centres: the five-point Laplacian, and
   `(psi - Phi) / theta` on a crossed link (the ghost fluid method of Gibou,
   Fedkiw, Cheng and Kang 2002). The matrix is symmetric and positive
   definite. Every link difference is exact for a linear potential, so a
   uniform flow through the grid is exact whatever the shape of the surface.
3. **Transport.** The cell faces are the links, so the four faces of a wet
   cell sum to zero: they are its row of the solve. `f` moves with them
   (PLIC, split, Weymouth and Yue 2010). A face between two dry cells at the
   surface takes the surface's velocity: along the surface the derivative of
   `psi`, across it the link velocities.
4. **Surface potential.** The crossings around each grid corner are joined
   to their mean, which makes the surface a polyline with `psi` linear along
   it. Each new crossing `Q` takes the nearest point `P` of the old polyline
   and `psi(Q) = psi(P) - dt (|u|^2 / 2 + g y_Q) + u . (Q - P)`: Bernoulli at
   zero pressure along the path from `P` to `Q`.

Numbers that are free: the grid, the solver tolerance (1e-12), the share of
a cell the fastest face may move in a part (0.4). One numerical floor:
`theta >= 1e-4`.

## Scores

All runs are in this folder. v1 numbers are from `tools/f-slosh.js --Q=low`
(3D, 64 x 32 x 32, two pressure iterations, 1/120 s) and from the main
README. The comparison is not like for like: the lab is 2D with a converged
solve.

Standing wave, steepness 0.1, 6.2 periods, 1/120 s (`node v2/lab/wave.mjs`):

| cells per wavelength | 64 | 32 | 16 | 8 | 4 |
|---|---|---|---|---|---|
| period error, v2 | +0.15% | +0.29% | +0.86% | +2.8% | +8.1% |
| period error, v1 | +0.33% | +0.70% | +2.05% | +7.4% | +22.5% |
| amplitude kept, v2 | 0.997 | 0.993 | 0.988 | 0.955 | 0.810 |
| amplitude kept, v1 | 1.002 | 0.991 | 0.996 | 0.889 | 0.514 |

Volume changes by at most 5.7e-8. The 2.8% at 8 cells per wavelength is
reproduced by solving the discrete system by hand for one Fourier mode, so
it is the five-point Laplacian and the first-order surface flux of the ghost
fluid method, not the time stepping.

Rippled slab in free fall, 20 cells (`node v2/lab/fall.mjs`): the ripple
keeps its amplitude to three decimals at 4, 8 and 16 cells per wavelength.
Volume changes by at most 5.7e-11. The energy diagnostic reads 1.0059; the
kinetic energy it uses is one part ahead of the potential energy, and this
has not been separated from other causes.

Dam break of Martin and Moyce, 320 x 64 cells, 20 per `a`, to 0.6 s
(`node v2/lab/dam.mjs`):

| | v2 | v1 (main README) |
|---|---|---|
| energy / initial at 0.1 to 0.5 s | 1.015, 1.019, 1.021, 1.034, 1.019 | 0.985 to 0.999 at 0.4 s |
| front against the experiment, rms | 0.91 `a` ahead | 0.58 to 0.91 `a` ahead |
| volume change | -4.1e-9 | |

The run goes through the impact on the far wall. v2 is not better than v1
here. The energy is above 1, which is wrong. Halving the part length twice
gives 1.015, 1.012, 1.010 at 0.1 s, so about 1% does not come from the time
step. The cause is not isolated. In a closed test the excess does not show
as clear growth: standing waves of steepness 0.3 over 12 periods
(`node v2/lab/wave.mjs --MODES=2,4 --AK=0.3 --PERIODS=12.2`) have peak
maxima of 1.001 rising to 1.008 at 64 cells per wavelength and peaks falling
to 0.95 to 0.97 at 32. Their period is 1.15% long, of which the
finite-amplitude shift `(a k)^2 / 8` is 1.1%.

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
   finite.
4. `psi` at polyline vertices on the grid corners. First form to pass the dam
   break, once the velocity and the new values were made continuous
   functions of position. Period error 3.3% at 16 cells per wavelength,
   because a corner value is the mean of two columns.

What the current form keeps from these: exactness for a linear potential
(without it a ripple on a falling slab grows 11 times in 20 cells), values
and velocities that are continuous in position, and the surface's own
velocity on the faces of the surface cells (copying it from one row deeper
tripled the period error).

## Not there yet

- Energy rises 1.5% to 3.4% in the dam break (above).
- Water with no wet cell (a film thinner than half a cell, a drop smaller
  than a cell) has no surface point. It moves with the velocity continued
  from wet water within four cells and otherwise does not move.
- A potential cannot hold the velocity across a sheet thinner than about two
  cells, and it holds no vorticity. `tools/f-detail.js` measures that v1's
  interior is not irrotational in a fast drag (circulation 25 to 40 mm/s rms
  against 66 to 96 mm/s speed); whether that is physical is not known.
- Two bodies of water that meet are not brought to one gauge. Closed
  cavities need one free constant each.
- No solid, no third dimension, no GPU version, so no speed is measured. The
  step has one scalar solve over the wet cells and transports one scalar; v1
  transports four.
- The resampling of `psi` along the polyline is linear and smooths in
  proportion to the square of the steepness.

## References

Zakharov 1968, J. Appl. Mech. Tech. Phys. 9. Gibou, Fedkiw, Cheng, Kang
2002, J. Comput. Phys. 176. Weymouth and Yue 2010, J. Comput. Phys. 229.
Martin and Moyce 1952, Phil. Trans. R. Soc. A 244. Shortley and Weller
1938, J. Appl. Phys. 9.
