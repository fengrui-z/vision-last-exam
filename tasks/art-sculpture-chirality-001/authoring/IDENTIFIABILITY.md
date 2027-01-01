# Can the opposite handedness explain the silhouettes?

For each of the eight fixed sculptures, **no** under the camera model and
5 px fit criterion below. This extends the fixed-pose control in README.md.
The test searches both views independently. A change in the relative
determinant would require changing the sign of at least one view.

Run `python identify.py` here with NumPy, SciPy, Pillow and a C++17 compiler
named `c++`. It builds exclude.cpp in a temporary directory. A missing PNG,
a failed correct-pose check, any unresolved box or a label mismatch fails
the run. Only the 16 PNGs go into the solver image. The geometry, matrices,
answers and both audits stay outside it.

## What counts as a fit?

Use pixel centers, origin at image center, y up, foreground red > blue.
Allow 5 px (0.65% of width) for discretization, antialiasing and deviations
of the foreground mask near grazing rays. This is an authoring diagnostic.
Grading still requires eight exact labels.

1. Project 5,000 deterministic interior points per shape. Each projection
   must lie within 5 px of some foreground center. The script verifies the
   implicit field is below -0.00299 at every point. Occlusion by another
   branch still gives foreground.
2. In 32 evenly spaced directions, the projected solid must extend to
   within 5 px of the extreme foreground center whose distance to the
   nearest background center is at least 2 px. This rules out fitting a
   small model inside a larger mask. The recorded poses pass even using
   just the 5,000 points to demonstrate coverage. For exclusion we bound
   the **whole** solid, including points between samples.

## Continuous pose and camera search

Let t = tan(vertical FOV / 2), s = distance times t. Search t in
[0.295, 0.457] and s in [2.83649, 3.41601]. This includes FOV 33–49 degrees
and all camera multipliers 0.93–1.12 used with 3.05. Cameras are centered
as in render.py. Lighting is unrestricted because both tests use geometry.
Apply a local x reflection for negative sign, then search the full rotation
vector ball of radius π. This relaxes the generator's pitch and inter-view
rotation restrictions. The search gets no recorded angles or camera settings.

Subdivide boxes until either inequality rules out every pose in a box.
The rotation vector cube has half-width h. The operator norm change of the
rotation from its center is at most r = √3 h, by the integral formula for
the difference of two matrix exponentials with skew-symmetric generators
(the left and right exponential factors are orthogonal).

* For a rotated point (X,Y,Z) at box center, write D = s − tZ,
  q = ‖(X,Y)‖/D, e = r ‖(X,Y,Z)‖, M = Δs + |Z| Δt and T = t + Δt,
  where Δ denotes half-width. Project as 384 (X,Y)/D. Subtracting the two
  perspective quotients and bounding the point change by e gives a
  displacement bound of
  `384 (e sqrt(1 + q² T²) + q M) / (D − M − T e)`
  when the denominator is positive. The square root bounds the operator
  norm of the 2-by-3 numerator map. Distance to foreground is 1-Lipschitz.
  Subtract 0.72 px for rounding to a pixel center before pruning.
* For a unit image direction d, let m be (observed extreme − 5)/384.
  Reaching that extreme requires a solid point with dot product at least
  m s along n = (d_x,d_y,m t). For unit direction u along n in object
  coordinates, set H_i to the larger endpoint value of u·p + radius on
  segment i. Linear interpolation bounds the entire segment. Its distance
  field at x is at least u·x − H_i. The smooth minimum therefore bounds
  the solid's support by `log(sum(exp(8.5 H_i)))/8.5 + 0.031`, allowing
  0.028 for the bump, 0.0016 for hit tolerance and extra numerical slack.
  This is below 3 in every direction since all 15 endpoint pairs have
  ‖p‖ + radius below 2.251. Thus a box can gain at most
  `3 (‖n‖ r + |m| Δt) + |m| Δs` on the required inequality.
  The code compares the exponential sum directly with a safety margin.

## Results

Each row reports A/B separately. The first two numeric columns give upper
bounds in pixels for recorded-pose violations before the 5 px allowance,
rounded up. The last column counts boxes visited for the opposite sign.
All 16 searches exhausted their domains with zero unresolved boxes.

| Pair | Relative sign | Outside (A/B) | Shortfall (A/B) | Boxes (A/B) |
|---|---|---|---|---|
| 1 | − | 2.13 / 1.71 | 0.71 / 0.82 | 18465 / 27215 |
| 2 | + | 1.71 / 1.71 | 0.20 / 0.83 | 44181 / 32147 |
| 3 | + | 1.71 / 1.71 | 0.93 / 0.42 | 36319 / 75935 |
| 4 | + | 4.32 / 1.71 | 1.72 / 0.30 | 28935 / 45075 |
| 5 | − | 1.71 / 1.71 | 0.99 / 0.67 | 125955 / 46327 |
| 6 | − | 1.71 / 1.71 | 0.81 / 0.41 | 111439 / 113363 |
| 7 | − | 3.87 / 1.71 | 0.00 / 0.22 | 41267 / 35761 |
| 8 | + | 1.71 / 1.71 | 0.00 / 0.16 | 28063 / 29223 |

This is a double-precision numerical exclusion check for the actual rigid
shapes. It makes no claim about arbitrary alternative 3D reconstructions,
off-center cameras, or whether a blind solver can recover the shapes.
