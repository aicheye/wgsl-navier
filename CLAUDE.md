# wgsl-navier: philosophy and goals

A real-time fluid simulation on WebGPU that should make people ask how it is
possible and how it is running on their phone.

## Goals

- A tank of water with glass sides, a ball with mass that the user picks up
  and moves through the water, and a movable lamp whose light is refracted
  onto the floor.
- Runs really well for anyone, phones included, at the display's own refresh
  rate.
- Realistic enough to be mistaken for footage. Splashes, bubbles, the air
  cavity that trails a plunging ball, ripples and caustics all have to appear
  without being drawn or scripted.

## Philosophy

1. **Everything emerges from the equations.** Nothing is hard-coded: no
   scripted ripples, no painted caustics, no particle effects standing in for
   physics. If an effect is missing, the solver or the resolution is missing
   something, and that is what gets fixed.
2. **No tuning, no patches.** A wrong result is never fixed with a damping
   factor, a threshold, an edge-case branch, or a constant chosen by watching
   the output. Find the mechanism in the discretisation or the coupling and
   replace it with the consistent formulation, even when that is much more
   work. Physical constants (density, gravity) and resolution or iteration
   counts are the only numbers that are free to choose.
3. **No compromise between beauty, accuracy and speed.** The answer to "the
   correct method is too slow" is a better algorithm, not a cheaper
   approximation. Example: the ball and the water are solved as one linear
   system, and the cost was paid back by restructuring the multigrid.
4. **Push past what seems possible.** Do not scope the work down to what a
   browser demo usually is. Assume the ambitious version can be done, attempt
   it, and measure. Report limits as measured facts, not as expectations.
5. **Every claim is checked against something known.** Analytic results
   (sloshing period, added mass of a sphere), conservation, and convergence
   across grid sizes and time steps. A number in the README comes from a run.
6. **Be honest about what is not physical yet.** Any numerical correction
   that remains is listed in the README with the reason it exists.

## Working rules

- Work on the branch `sean/devel`.
- `npm test` runs the solver checks and the ball light check in headless
  Chromium.
- The site is deployed on Vercel as project `wgsl-navier`, at
  navier.seanyang.ca.
- Production deploys from `main`. `sean/devel` reaches `main` by pull
  request, and every push to `sean/devel` gets a preview deployment.
