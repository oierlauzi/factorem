# Backlog

Work that is understood well enough to describe, and not started.

## Closing the gap in accuracy at many coordinates

### What the gap is

In a benchmark against RECOVAR 1.0.5 (December 2026, through Scipion, on
CryoBench and three EMPIAR sets), factorem was level with RECOVAR at 4
coordinates and behind it at 10 and 20, when RECOVAR had a mask that
suited the particle. Neighbourhood purity, the share of the 100 nearest
neighbours of a particle that are in its true state:

| Set | Coordinates | factorem | RECOVAR, best mask |
|---|---|---|---|
| IgG-1D | 4 | 0.172 | 0.165 |
| IgG-1D | 10 | 0.279 | 0.335 |
| IgG-1D | 20 | 0.261 | 0.368 |
| IgG-RL | 10 | 0.199 | 0.257 |
| IgG-RL | 20 | 0.333 | 0.405 |
| Ribosembly | 10 | 0.935 | 0.975 |
| Ribosembly | 20 | 0.975 | 0.991 |

factorem gains little from 10 to 20 coordinates on IgG-1D, and loses some.

### Where it is thought to come from

None of these is measured yet. They are hypotheses, in the order they are
believed to matter.

1. **The directions do not share a subspace.** Each direction keeps its
   own leading components. A motion along the view axis of a direction is
   invisible from it, so the leading components of two directions span
   different parts of the space of states. The synchronization only finds
   an orthogonal transform between the frames of the directions; it
   cannot bring in what a direction left out. The first few components
   are seen from almost everywhere and agree. The later ones do not.
2. **Weak components are estimated blind.** The probabilistic PCA of a
   direction has the few hundred particles of its cone to find both the
   eigenimages and the coordinates. A component whose variance is near
   that of the noise is found badly or not at all, however many
   directions there are.
3. **Fewer measurements for each unknown.** A reconstruction in 3D ties
   all the directions together through the central slices. A rough count
   of the measurements for each unknown puts that at about a factor of
   four over independent cones at the resolutions used here, so a factor
   of two in the noise of the eigenimages. It is real, and it is unlikely
   to be the whole gap.

### Strategy: a second pass with the coordinates known

After the merge every particle has coordinates in a common frame. With
them, the analysis of a direction is no longer a factor analysis. It is a
regression, and a regression has neither of the first two problems.

1. **Regress the images of each direction on the common coordinates.**
   For the particles of a cone, fit the mean image and one image for each
   common coordinate, by least squares with the CTF and the noise of each
   particle in the model, as the M step of the probabilistic PCA already
   does with its own coordinates. Every direction now describes the same
   coordinates, so there is nothing left to synchronize. A component
   that a direction sees weakly gets a faint image, not a wrong one.
2. **Give each particle its coordinates again**, as the posterior mean
   under the images of all the directions whose cone it is in, taken
   together and not averaged afterwards.
3. **Repeat** while the coordinates change. This is expectation
   maximization on one model for the whole set, started from an answer
   that is already good, so one or two rounds should do. Each round
   costs about as much as the embedding does now.

It keeps what factorem is: no volume, no mask, cones of images.

### If that is not enough: tie the directions through 3D

Should the third cause turn out to matter most, the regression of step 1
can be done once for all the directions: reconstruct one volume for the
mean and one for each coordinate, from all the particles weighted by
their coordinates, and take the images of each direction as their
projections. Step 2 stays as it is. This is what 3D variability analysis
does in each of its iterations, started from factorem's coordinates
instead of from nothing. It gives up "never reconstructs a volume" for
this pass, and a soft sphere of the diameter of the particle would take
the place of the disc that masks the images now.

### Before building either

Find out which cause dominates, with the coordinates of another method
standing in for a perfect first pass. Take the coordinates that RECOVAR
gives the particles of IgG-1D and of IgG-RL, run steps 1 and 2 once with
them, and score the result.

- If it scores as RECOVAR does, the model of the directions is good
  enough and the first pass is what limits factorem: build the second
  pass.
- If it scores as factorem does now, the cones are what limit it: go to
  3D, or accept the gap.

### When it is done

- Purity and explained volume variance at 10 and 20 coordinates on
  IgG-1D, IgG-RL and Ribosembly within 0.02 of RECOVAR with its best
  mask, and no worse than now at 4 and 6.
- No more than twice the run time of today.
- No new option. If the second pass helps everywhere it is always on;
  if it helps only somewhere it is not worth having.

### Tried, and not worth trying again

Each was tested on IgG-1D, IgG-RL and Ribosembly in the same benchmark.
None moved purity or explained variance by more than 0.01 in the right
direction on all three.

- Eigenimages that change with the view inside a cone.
- Weighting the particles by their angular distance to the direction, in
  the cones and in the merge.
- Wider and narrower cones, a higher resolution, more oversampling.
- Rescaling the coordinates by the strength of the signal of each
  direction.
- `--embedding mahalanobis-mds` in place of the probabilistic PCA, and
  `--synchronization burer-monteiro` in place of the common lines. Both
  were less accurate at 10 coordinates (purity on IgG-RL 0.182 and 0.171
  against 0.195; on Ribosembly 0.919 and 0.801 against 0.936), and the
  second took 94 to 136 s to synchronize where the common lines take 5.
  They stay as options.
