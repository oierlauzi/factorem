from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
import vitrio as vio

import factorem
from factorem.cli import build_parser, main
from factorem.geometry import euler_to_matrix
from factorem.imaging import soft_disc
from factorem.masking import SolventMask, depth_grid, shadow

_FRAMES = euler_to_matrix(
    np.deg2rad([0.0, 40.0, -110.0, 75.0]),
    np.deg2rad([0.0, 25.0, 90.0, 140.0]),
    np.deg2rad([0.0, 30.0, -60.0, 100.0]),
)


def _shadow(distance, frame, limit, edge):
    size = distance.shape[0]
    return np.asarray(
        shadow(
            jnp.asarray(distance, dtype=jnp.float32),
            jnp.asarray(depth_grid(size)),
            jnp.asarray(frame, dtype=jnp.float32),
            jnp.float32(limit),
            jnp.float32(edge),
        )
    )


def _write_mask(path, values, pixel_size):
    """Write a volume and state the size of its voxels in the header."""
    vio.write_single(values.astype(np.float32), str(path))
    cell = (np.array(values.shape[::-1]) * pixel_size).astype('<f4')
    with open(path, 'r+b') as file:
        file.seek(40)
        file.write(cell.tobytes())


def _centred(size):
    """Open grids of (z, y, x) from the centre of a box."""
    grid = np.arange(size) - size / 2
    return np.meshgrid(grid, grid, grid, indexing='ij', sparse=True)


def _lump(size):
    """A mask with no symmetry: a bar along x and a knob off to one side."""
    values = np.zeros((size, size, size), dtype=np.float32)
    c = size // 2
    values[c - 1 : c + 2, c - 2 : c + 1, c - 7 : c + 8] = 1.0
    values[c + 2 : c + 6, c + 1 : c + 5, c + 3 : c + 7] = 1.0
    return values


def _direct_shadow(values, frame):
    """Distance of each pixel to the projections of the voxels of a mask,
    which the first two rows of the frame take to the image."""
    size = values.shape[0]
    z, y, x = np.nonzero(values > 0.5)
    voxels = np.stack((x, y, z)) - size / 2
    projected = frame[:2] @ voxels
    v, u = np.mgrid[0:size, 0:size] - size / 2
    du = u[..., None] - projected[0]
    dv = v[..., None] - projected[1]
    return np.hypot(du, dv).min(axis=-1)


def _overlap(a, b):
    return (a & b).sum() / (a | b).sum()


def test_shadow_of_the_sphere_is_the_disc():
    size, pixel_size, edge = 48, 4.0, 4.0
    for radius in (13.3, 40.0):  # [px], the second beyond the limit
        mask = SolventMask.sphere(radius * pixel_size, size, pixel_size)
        distance = mask.on_grid(size, pixel_size)
        limit = 0.5 * size - 2 * edge
        disc = soft_disc(size, min(radius, limit), edge)
        for frame in _FRAMES:
            support = _shadow(distance, frame, limit, edge)
            assert np.abs(support - disc).max() < 2e-2
            assert np.abs(support - disc).mean() < 1e-3


def test_shadow_matches_a_direct_projection():
    size, edge = 32, 1.0
    values = _lump(size)
    distance = SolventMask.from_volume(values, 2.0).on_grid(size, 2.0)
    for frame in _FRAMES:
        support = _shadow(distance, frame, 0.5 * size, edge) > 0.5
        direct = _direct_shadow(values, frame) < 0.5 * edge
        assert _overlap(support, direct) > 0.9
        # The shadow tells the direction from its mirror images.
        assert _overlap(support, direct[:, ::-1]) < 0.7
        assert _overlap(support, direct.T) < 0.7


def test_shadow_falls_with_the_distance():
    size, edge = 32, 4.0
    values = _lump(size)
    distance = SolventMask.from_volume(values, 2.0).on_grid(size, 2.0)
    frame = _FRAMES[1]
    support = _shadow(distance, frame, 0.5 * size, edge)
    reach = np.clip(_direct_shadow(values, frame) / edge, 0.0, 1.0)
    expected = 0.5 * (1.0 + np.cos(np.pi * reach))
    assert np.abs(support - expected).max() < 0.25
    assert np.abs(support - expected).mean() < 0.03


def test_mask_is_resampled_to_the_particles():
    # A sphere of 30 A in a box that is larger and finer than the one of
    # the particles.
    own, pixel_size = 80, 1.5
    z, y, x = _centred(own)
    values = (pixel_size * np.sqrt(x * x + y * y + z * z) <= 30.0) * 1.0
    distance = SolventMask.from_volume(values, pixel_size).on_grid(32, 4.0)
    sphere = SolventMask.sphere(30.0, 32, 4.0).on_grid(32, 4.0)
    assert distance.shape == (32, 32, 32)
    assert np.abs(distance - sphere).max() < 0.75
    assert np.abs(distance - sphere).mean() < 0.2


def test_mask_threshold():
    values = np.zeros((16, 16, 16), dtype=np.float32)
    values[6:10, 6:10, 6:10] = 2.0
    values[4:12, 4:12, 4:12] = np.maximum(values[4:12, 4:12, 4:12], 0.9)
    mask = SolventMask.from_volume(values, 1.0)
    # Only what is above half of the maximum is the mask.
    assert (mask.distance == 0.0).sum() == 4**3


def test_mask_that_cannot_be_matched(tmp_path):
    with pytest.raises(ValueError, match='cubic'):
        SolventMask.from_volume(np.ones((8, 8, 6)), 1.0)
    with pytest.raises(ValueError, match='empty'):
        SolventMask.from_volume(np.zeros((8, 8, 8)), 1.0)
    with pytest.raises(ValueError, match='voxel size'):
        SolventMask.from_volume(np.ones((8, 8, 8)), 0.0)

    # A mask in the corner of a box much larger than that of the particles.
    values = np.zeros((64, 64, 64))
    values[:4, :4, :4] = 1.0
    with pytest.raises(ValueError, match='does not reach'):
        SolventMask.from_volume(values, 4.0).on_grid(16, 4.0)

    path = tmp_path / 'mask.mrc'
    _write_mask(path, _lump(16), 0.0)
    with pytest.raises(ValueError, match='voxel size'):
        SolventMask.read(path)


def test_read_mask(tmp_path):
    path = tmp_path / 'mask.mrc'
    _write_mask(path, _lump(16), 2.5)
    mask = SolventMask.read(path)
    assert mask.pixel_size == pytest.approx(2.5)
    assert np.array_equal(mask.distance == 0.0, _lump(16) > 0.5)


def test_mask_argument():
    arguments = build_parser().parse_args(
        ['analyze', 'in.star', 'out.star', '--diameter', '100']
    )
    assert arguments.mask is None
    arguments = build_parser().parse_args(
        ['analyze', 'in.star', 'out.star', '--diameter', '100', '--mask', 'm']
    )
    assert arguments.mask == 'm'


def _explained(coordinates, target):
    design = np.column_stack((coordinates, np.ones(len(coordinates))))
    fit, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ fit
    return 1.0 - residual.var(axis=0) / target.var(axis=0)


@pytest.mark.slow
def test_spherical_mask_is_the_default(simulation, tmp_path, monkeypatch):
    # A sphere that the limit of the box does not cut, so that it is the
    # mask and not the limit that the two analyses share.
    design = factorem.Design(mask_scale=0.85)
    radius = 0.5 * design.mask_scale * simulation.diameter
    dataset = factorem.StarDataset.read(simulation.path, root=simulation.root)
    default = factorem.analyze(
        dataset.particles,
        diameter=simulation.diameter,
        components=4,
        design=design,
    )

    # The same sphere as a volume, with voxels half as large as the pixels
    # of the particles.
    size, pixel_size = 2 * simulation.box_size, 0.5 * simulation.pixel_size
    z, y, x = _centred(size)
    reach = pixel_size * np.sqrt(x * x + y * y + z * z)
    path = tmp_path / 'sphere.mrc'
    _write_mask(path, (reach <= radius) * 1.0, pixel_size)
    masked = factorem.analyze(
        dataset.particles,
        diameter=simulation.diameter,
        components=4,
        mask=SolventMask.read(path),
        design=design,
    )

    assert np.array_equal(masked.group_count, default.group_count)
    # The molecule has two motions: the coordinates beyond them are noise.
    # The sphere of the volume is made of voxels, so the two analyses
    # agree as far as that lets them, and tell the motions equally well.
    same = _explained(masked.coordinates, default.coordinates[:, :2])
    assert np.all(same > 0.9)
    found = _explained(masked.coordinates, simulation.latent)
    expected = _explained(default.coordinates, simulation.latent)
    assert np.allclose(found, expected, atol=0.02)
    assert np.allclose(masked.variances[:2], default.variances[:2], rtol=0.05)

    # The same mask through the command line.
    monkeypatch.chdir(simulation.root)
    output = tmp_path / 'embedded.star'
    status = main(
        [
            'analyze',
            str(simulation.path),
            str(output),
            '--diameter',
            str(simulation.diameter),
            '--components',
            '4',
            '--mask',
            str(path),
        ]
    )
    assert status == 0
    assert output.exists()


@pytest.mark.slow
def test_mask_changes_what_is_analysed(simulation):
    # A mask over one of the two blobs that move leaves the motion of the
    # other one out.
    dataset = factorem.StarDataset.read(simulation.path, root=simulation.root)
    size, pixel_size = simulation.box_size, simulation.pixel_size
    z, y, x = _centred(size)
    centre = np.array((18.0, 0.0, 6.0)) / pixel_size
    reach = np.sqrt(
        np.square(x - centre[0])
        + np.square(y - centre[1])
        + np.square(z - centre[2])
    )
    mask = SolventMask.from_volume(
        (reach * pixel_size <= 14.0) * 1.0, pixel_size
    )
    embedding = factorem.analyze(
        dataset.particles,
        diameter=simulation.diameter,
        components=2,
        mask=mask,
    )
    explained = _explained(embedding.coordinates, simulation.latent)
    assert explained[0] > 0.45
    assert explained[0] > explained[1] + 0.2


def _map(size=48, pixel_size=4.0):
    """A ball at the centre, a fainter and smaller one far from it, and a
    little noise, with the distance of each voxel to the centre [A]."""
    grid = (np.arange(size) - size / 2) * pixel_size
    z, y, x = np.meshgrid(grid, grid, grid, indexing='ij', sparse=True)
    reach = np.sqrt(x * x + y * y + z * z)
    far = np.sqrt((x - 72.0) ** 2 + y * y + z * z)
    values = 1.0 * (reach <= 28.0) + 0.6 * (far <= 10.0)
    noise = np.random.default_rng(0).normal(0.0, 0.05, values.shape)
    return values + noise, reach, far


def test_mask_from_map():
    values, reach, far = _map()
    mask = SolventMask.from_map(values, 4.0, resolution=16.0, dilation=12.0)
    inside = mask.distance == 0.0
    # The ball and its margin, give or take what the filter blurs, and
    # nothing of the piece apart from it.
    assert inside[reach <= 28.0 + 6.0].all()
    assert not inside[reach > 28.0 + 12.0 + 10.0].any()
    assert not inside[far <= 10.0].any()

    # The margin is two resolution elements unless it is stated.
    wide = SolventMask.from_map(values, 4.0, resolution=16.0)
    stated = SolventMask.from_map(values, 4.0, resolution=16.0, dilation=32.0)
    assert np.array_equal(wide.distance, stated.distance)
    assert (wide.distance == 0.0)[inside].all()
    assert (wide.distance == 0.0).sum() > inside.sum()

    tight = SolventMask.from_map(
        values, 4.0, resolution=16.0, threshold=0.8, dilation=0.0
    )
    bare = SolventMask.from_map(values, 4.0, resolution=16.0, dilation=0.0)
    assert (bare.distance == 0.0)[tight.distance == 0.0].all()
    assert (tight.distance == 0.0).sum() < (bare.distance == 0.0).sum()
    assert inside[bare.distance == 0.0].all()


def test_mask_from_map_fails_clearly():
    values, _, _ = _map(16)
    with pytest.raises(ValueError, match='cubic'):
        SolventMask.from_map(values[:8], 4.0, resolution=16.0)
    with pytest.raises(ValueError, match='voxel size'):
        SolventMask.from_map(values, 0.0, resolution=16.0)
    with pytest.raises(ValueError, match='threshold'):
        SolventMask.from_map(values, 4.0, resolution=16.0, threshold=1.5)
    with pytest.raises(ValueError, match='margin'):
        SolventMask.from_map(values, 4.0, resolution=16.0, dilation=-1.0)
    with pytest.raises(ValueError, match='brighter than zero'):
        SolventMask.from_map(-np.abs(values), 4.0, resolution=16.0)


def test_mask_command(tmp_path, capsys):
    values, _, _ = _map()
    source, target = tmp_path / 'map.mrc', tmp_path / 'mask.mrc'
    _write_mask(source, values, 4.0)
    assert main(['mask', str(source), str(target), '--dilation', '12']) == 0
    written = SolventMask.read(target)
    expected = SolventMask.from_map(
        values.astype(np.float32), 4.0, resolution=16.0, dilation=12.0
    )
    assert written.pixel_size == pytest.approx(4.0)
    assert np.array_equal(written.distance == 0.0, expected.distance == 0.0)

    arguments = build_parser().parse_args(['mask', 'map.mrc', 'mask.mrc'])
    assert arguments.resolution == 16.0
    assert arguments.threshold == 0.2
    assert arguments.dilation is None

    # A map whose header does not state the size of its voxels.
    _write_mask(source, values, 0.0)
    assert main(['mask', str(source), str(target)]) == 1
    assert 'voxel size' in capsys.readouterr().err
