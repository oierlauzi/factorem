"""The solvent mask: where in the box the particle may be.

The images of a projection direction are analysed within the shadow that
the mask casts along it, and the noise is measured outside of it. Without
a mask of its own the particle is taken to fill a sphere, whose shadow is
the same disc in every direction.

A mask is kept as the distance of each voxel to it. The distance of a
pixel to the shadow is the smallest one along its line of sight, so one
volume gives the soft-edged shadow of any direction.

A mask can be made from the consensus map: what stands out of the map at
the resolution of the analysis, and a margin around it for the parts that
move, which are faint in a consensus.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import vitrio as vio
from scipy import ndimage

MASK_THRESHOLD = 0.5
"""A voxel belongs to the mask when its value is above this share of the
largest one. A line of sight belongs to the shadow when it crosses any
such voxel."""

MAP_THRESHOLD = 0.2
"""A voxel of a map belongs to the particle when the map, at the
resolution of the mask, is above this share of its maximum there."""

# Geometry is cheap, but GPUs default to reduced-precision float32 products,
# which would misplace pixels by a noticeable fraction.
_matmul = partial(jnp.matmul, precision=jax.lax.Precision.HIGHEST)


@dataclass(frozen=True)
class SolventMask:
    """A region of a cubic box, as the distance of each voxel to it."""

    distance: np.ndarray
    """Distance to the mask [A] from each voxel, zero within it,
    ``(z, y, x)``. The centre of the box is at ``size / 2`` of each axis."""
    pixel_size: float
    """Size of the voxels [A]."""

    def __post_init__(self) -> None:
        shape = self.distance.shape
        if len(shape) != 3 or len(set(shape)) != 1:
            raise ValueError(
                f'The mask has to be a cubic volume, and its shape is {shape}.'
            )
        if not (np.isfinite(self.pixel_size) and self.pixel_size > 0.0):
            raise ValueError('The voxel size of the mask is not known.')

    @classmethod
    def sphere(
        cls, radius: float, box_size: int, pixel_size: float
    ) -> SolventMask:
        """A sphere at the centre of the box.

        Args:
            radius: Radius of the sphere [A].
            box_size: Side of the box [px].
            pixel_size: Size of the voxels [A].
        """
        grid = np.arange(box_size) - box_size / 2
        z, y, x = np.meshgrid(grid, grid, grid, indexing='ij', sparse=True)
        reach = pixel_size * np.sqrt(x * x + y * y + z * z)
        return cls(np.maximum(reach - radius, 0.0), pixel_size)

    @classmethod
    def from_volume(cls, values: np.ndarray, pixel_size: float) -> SolventMask:
        """The voxels of a volume above `MASK_THRESHOLD` of its maximum.

        Args:
            values: The volume, ``(z, y, x)``. Its soft edge, if it has
                one, is replaced by that of the analysis.
            pixel_size: Size of its voxels [A].

        Raises:
            ValueError: If the volume is not cubic or holds no mask.
        """
        values = np.asarray(values)
        if values.ndim != 3 or len(set(values.shape)) != 1:
            raise ValueError(
                'The mask has to be a cubic volume, and its shape is '
                f'{values.shape}.'
            )
        top = float(np.max(values)) if np.isfinite(values).all() else np.nan
        if not top > 0.0:
            raise ValueError(
                'The mask is empty, or holds values that are not numbers.'
            )
        inside = values > MASK_THRESHOLD * top
        distance = ndimage.distance_transform_edt(~inside) * pixel_size
        return cls(distance, pixel_size)

    @classmethod
    def from_map(
        cls,
        values: np.ndarray,
        pixel_size: float,
        resolution: float,
        threshold: float = MAP_THRESHOLD,
        dilation: float | None = None,
    ) -> SolventMask:
        """The particle in a map, and a margin around it.

        The map is low-pass filtered, the largest piece of it above a
        share of its maximum is kept, and every voxel within a margin of
        that piece is added to it.

        Args:
            values: The map, ``(z, y, x)``, with the particle brighter
                than the solvent.
            pixel_size: Size of its voxels [A].
            resolution: Resolution that the map is filtered to [A], by a
                Gaussian that halves the amplitude at it.
            threshold: Share of the maximum of the filtered map above
                which a voxel belongs to the particle.
            dilation: Width of the margin [A]. Defaults to two resolution
                elements, since what moves is faint in a consensus map
                and a tight mask would cut it.

        Raises:
            ValueError: If the map is not cubic, holds no particle, or an
                argument is out of its range.
        """
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 3 or len(set(values.shape)) != 1:
            raise ValueError(
                'The map has to be a cubic volume, and its shape is '
                f'{values.shape}.'
            )
        if not (np.isfinite(pixel_size) and pixel_size > 0.0):
            raise ValueError('The voxel size of the map is not known.')
        if not resolution > 0.0:
            raise ValueError('The resolution of the mask must be positive.')
        if not 0.0 < threshold < 1.0:
            raise ValueError(
                'The threshold of the mask is a share of the maximum of '
                f'the map, between zero and one, and it is {threshold}.'
            )
        if dilation is None:
            dilation = 2.0 * resolution
        if not dilation >= 0.0:
            raise ValueError('The margin of the mask cannot be negative.')
        if not np.isfinite(values).all():
            raise ValueError('The map holds values that are not numbers.')

        frequency = [
            np.fft.fftfreq(values.shape[0], pixel_size),
            np.fft.fftfreq(values.shape[1], pixel_size),
            np.fft.rfftfreq(values.shape[2], pixel_size),
        ]
        z, y, x = np.meshgrid(*frequency, indexing='ij', sparse=True)
        # A Gaussian does not ring, so nothing but the map crosses the
        # threshold.
        gain = np.exp2(-(x * x + y * y + z * z) * resolution**2)
        axes = (0, 1, 2)
        smooth = np.fft.irfftn(
            np.fft.rfftn(values, axes=axes) * gain, s=values.shape, axes=axes
        )
        top = float(smooth.max())
        if not top > 0.0:
            raise ValueError('The map holds nothing brighter than zero.')
        pieces, count = ndimage.label(smooth > threshold * top)
        sizes = np.bincount(pieces.ravel())[1:]
        if count == 0:
            raise ValueError('The map holds nothing above the threshold.')
        largest = pieces == 1 + int(np.argmax(sizes))
        distance = ndimage.distance_transform_edt(~largest) * pixel_size
        return cls(np.maximum(distance - dilation, 0.0), pixel_size)

    @classmethod
    def read(cls, path: str | os.PathLike[str]) -> SolventMask:
        """Read a mask from an MRC file, with the voxel size of its header.

        Raises:
            ValueError: If the file holds no cubic volume, no mask or no
                voxel size.
        """
        return cls.from_volume(*read_map(path))

    def write(self, path: str | os.PathLike[str]) -> None:
        """Write the mask to an MRC file: one within it and zero outside,
        with the voxel size in the header."""
        inside = (self.distance <= 0.0).astype(np.float32)
        vio.write_single(inside, os.fspath(path))
        _set_mrc_pixel_size(path, self.pixel_size)

    def on_grid(self, box_size: int, pixel_size: float) -> np.ndarray:
        """The distance to the mask on another box with the same centre.

        Args:
            box_size: Side of the box [px].
            pixel_size: Size of its voxels [A].

        Returns:
            Distance to the mask [px of that box], ``(z, y, x)``.

        Raises:
            ValueError: If nothing of the mask falls inside of the box.
        """
        own = self.distance.shape[0]
        positions = (np.arange(box_size) - box_size / 2) * pixel_size
        indices = positions / self.pixel_size + own / 2
        # Beyond the box of the mask, the mask is as far as it is from the
        # closest voxel of that box, and as that voxel is.
        inside = np.clip(indices, 0.0, own - 1.0)
        beyond = (indices - inside) * self.pixel_size
        z, y, x = np.meshgrid(
            beyond, beyond, beyond, indexing='ij', sparse=True
        )
        resampled = ndimage.map_coordinates(
            self.distance,
            np.meshgrid(inside, inside, inside, indexing='ij'),
            order=1,
        ) + np.sqrt(x * x + y * y + z * z)
        if not resampled.min() < 0.5 * pixel_size:
            raise ValueError(
                f'The mask, in a box of {own * self.pixel_size:.0f} A, does '
                f'not reach into the box of {box_size * pixel_size:.0f} A of '
                'the particles.'
            )
        on_grid: np.ndarray = (resampled / pixel_size).astype(np.float32)
        return on_grid


def _mrc_pixel_size(path: str | os.PathLike[str]) -> float:
    """Voxel size [A] along x that the header of an MRC file states, or
    NaN if it states none."""
    with open(path, 'rb') as file:
        header = file.read(224)
    if len(header) < 224:
        return float('nan')
    order = '>' if header[212:214] == b'\x11\x11' else '<'
    sampling = int(np.frombuffer(header, order + 'i4', 1, offset=28)[0])
    cell = float(np.frombuffer(header, order + 'f4', 1, offset=40)[0])
    return cell / sampling if sampling > 0 else float('nan')


def _set_mrc_pixel_size(
    path: str | os.PathLike[str], pixel_size: float
) -> None:
    """State the voxel size [A] of an MRC file in its header."""
    with open(path, 'r+b') as file:
        header = file.read(224)
        order = '>' if header[212:214] == b'\x11\x11' else '<'
        grid = np.frombuffer(header, order + 'i4', 3, offset=0)
        file.seek(28)
        file.write(grid.astype(order + 'i4').tobytes())
        file.write((grid * pixel_size).astype(order + 'f4').tobytes())


def read_map(path: str | os.PathLike[str]) -> tuple[np.ndarray, float]:
    """Read a volume and the voxel size [A] of its header from an MRC
    file.

    Raises:
        ValueError: If the header states no voxel size.
    """
    pixel_size = _mrc_pixel_size(path)
    if not (np.isfinite(pixel_size) and pixel_size > 0.0):
        raise ValueError(
            f'The header of {os.fspath(path)} states no voxel size.'
        )
    return np.asarray(vio.read(os.fspath(path))), pixel_size


def depth_grid(box_size: int) -> np.ndarray:
    """Every pixel of an image at every depth, ``(3, depths * pixels)`` as
    (x, y, z) from the centre of the box [px], the depth being the first
    axis to unravel."""
    grid = np.arange(box_size) - box_size / 2
    w, v, u = np.meshgrid(grid, grid, grid, indexing='ij')
    return np.stack((u.ravel(), v.ravel(), w.ravel())).astype(np.float32)


def shadow(
    distance: jax.Array,
    points: jax.Array,
    frame: jax.Array,
    limit: jax.Array,
    edge: jax.Array,
) -> jax.Array:
    """Soft-edged shadow of a mask along a projection direction.

    Args:
        distance: Distance of each voxel to the mask [px], ``(z, y, x)``,
            as `SolventMask.on_grid` gives it.
        points: The pixels at every depth, as `depth_grid` gives them.
        frame: Frame of the direction, ``(3, 3)``.
        limit: Radius [px] that the shadow is cut at, so that every
            in-plane rotation keeps it inside of the image.
        edge: Width of the fall beyond the shadow [px].

    Returns:
        An image in the frame of the direction, ``(y, x)``: one where the
        line of sight crosses the mask, falling to zero along a raised
        cosine of the distance to where it does.
    """
    size = distance.shape[0]
    # The rows of the frame are its axes in the frame of the particle.
    x, y, z = _matmul(frame.T.astype(points.dtype), points) + size / 2
    sampled = jax.scipy.ndimage.map_coordinates(
        distance, [z, y, x], order=1, mode='constant', cval=2.0 * size
    )
    # The distance to a shadow is the smallest one to what casts it.
    reach = jnp.min(sampled.reshape(size, size, size), axis=0)
    u, v = points[:2, : size * size]
    beyond = (jnp.hypot(u, v) - limit).reshape(size, size)
    t = jnp.clip(jnp.maximum(reach, beyond) / jnp.maximum(edge, 1e-6), 0.0, 1.0)
    support: jax.Array = 0.5 * (1.0 + jnp.cos(jnp.pi * t))
    return support
