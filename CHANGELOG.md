# Changelog

## Unreleased

- `factorem analyze --mask` takes a solvent mask, an MRC volume in the
  frame of the consensus map. The images of each projection direction are
  then analysed within the shadow that the mask casts along it, in place
  of the disc of a sphere around the particle, which stays the default.
- `factorem mask` makes such a mask from the consensus map: the largest
  piece of the map above a share of its maximum at a given resolution, and
  a margin around it.

## 0.1.0

The first release: a rewrite from scratch of what was in this repository,
after a sweep of image metrics, dimensionality reductions and
synchronizations.

- Each projection direction is embedded by probabilistic PCA with the CTF
  in its model, on images that are masked, whitened with the noise of
  their background and freed from the change of the mean with the view.
  It replaces the PCA of Wiener corrected images and the diffusion maps.
- `--embedding mahalanobis-mds` embeds each direction by the
  multidimensional scaling of the Mahalanobis distances between its
  images (Bhamre, Zhao and Singer, 2017) instead.
- Directions are brought to a common frame through the common lines of
  their eigenimages.
- `--synchronization burer-monteiro` relates the directions by the
  particles they share instead, with the relaxation of Burer and Monteiro,
  as before. Each coordinate now counts by the strength of its eigenimage.
- The command line is made of commands, of which `factorem analyze` is
  the first.
- `factorem annotate` shows the embedded particles on a plane, in a
  window, and sorts them into classes with Gaussian mixtures that are
  fitted or placed by hand. It comes from sinovar, and needs the `annotate`
  extra.
- The inputs are the diameter of the particle, the resolution and the
  number of components. The aperture and kernel options are gone.
- Images are read once and resampled for the resolution. Corrupt images
  are reported and left out. STAR files of RELION before 3.1 are read.
- The package is typed and tested, and its stages are public: `Embedder`
  and `Synchronizer` are protocols to implement alternatives with.
- Only JAX, vitrio, NumPy, pandas and starfile are needed.
