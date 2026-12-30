"""Checks on the soft sheets of high cloud: no edges, no seam, and a time that only moves and turns them."""

import numpy as np
import pytest

from geosky.sky import clouds, sheet

SIZE = (6400.0, 4800.0, 600.0)
SPACING = [80.0, 40.0, 20.0]


def made(time=0.0, spacing=SPACING, seed=3, **changes):
    return sheet.sheet_cloud(SIZE, spacing, seed, time=time, **changes)


def test_same_moment_gives_the_same_sheet():
    assert np.array_equal(made(12.5)[0], made(12.5)[0])
    assert not np.array_equal(made(12.5)[0], made(12.5, seed=4)[0])


@pytest.mark.parametrize("time", [0.0, 37.0, 410.0])
def test_nothing_pops(time):
    """A tenth of the time brings about a tenth of the change."""
    now, soon, later = (made(t)[0] for t in (time, time + 0.05, time + 0.5))
    assert 0.0 < np.abs(soon - now).mean() < 0.2 * np.abs(later - now).mean()


def test_the_sheet_goes_with_the_wind():
    """Without shear, bends and renewal the pattern after five minutes is the old one 3 km farther on."""
    still = dict(curl=0.0, shear=0.0, renewal=600.0, drift=10.0)
    size = (30000.0, 3000.0, 600.0)                                             # its middle does not fade
    before, after = (sheet.sheet_cloud(size, [100.0, 50.0, 25.0], 3, time=t, **still)[0] for t in (0.0, 5.0))
    middle, gone = before.shape[0] // 2, 30
    a, b = before[middle - 40:middle + 10, 20:-20], after[middle - 40 + gone:middle + 10 + gone, 20:-20]
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.99
    assert np.corrcoef(a.ravel(), after[middle - 40:middle + 10, 20:-20].ravel())[0, 1] < 0.9


def test_upper_veils_slide_over_the_lower_ones():
    layers = sheet.stack(700.0, 1, 7, 0.3, 0.5, 0.4, 10.0, 8.0)
    assert np.all(np.diff([w.height for w in layers]) > 0) and np.all(np.diff([w.speed for w in layers]) > 0)
    assert sum(w.share for w in layers) == pytest.approx(1.0)


def test_there_is_no_hard_edge():
    """From one voxel to the next, 8 m on, the density changes by no more than a fraction of what it is at most."""
    density, _ = sheet.sheet_cloud((3000.0, 3000.0, 600.0), [20.0, 8.0, 8.0], 5, edge_softness=0.3, wispiness=0.6, trails=0.8)
    for axis in range(3):
        change = np.abs(np.diff(density, axis=axis))
        assert np.percentile(change[change > 0.0], 99.9) < 0.35 * density.max()
    faces = [density[0], density[-1], density[:, 0], density[:, -1], density[:, :, 0], density[:, :, -1]]
    assert all(face.max() == 0.0 for face in faces), "the sheet must end inside its grid"


def test_the_middle_and_its_surrounding_add_up():
    whole, box = made()
    near, near_box = made(ring=(0.0, 1600.0))
    far, far_box = made(ring=(1600.0, np.inf))
    assert far_box.shape == box.shape
    at = np.rint((near_box.origin - box.origin) / box.voxel).astype(int)
    far[tuple(slice(a, a + n) for a, n in zip(at, near.shape))] += near
    assert np.abs(far - whole).max() < 2.5 * sheet.FAINT


def test_voxels_moved_by_a_share_show_the_same_sheet():
    """Voxels moved by a half lie between the old ones and hold about the mean of their neighbors."""
    (a, box_a), (b, box_b) = made(), made(offset=0.5)
    assert np.allclose(box_b.origin - box_a.origin, 0.5 * np.array(SPACING))
    between = np.mean([a[i:a.shape[0] - 1 + i, j:a.shape[1] - 1 + j, k:a.shape[2] - 1 + k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], axis=0)
    assert np.abs(b[:-1, :-1, :-1] - between).mean() < 0.12 * a.mean()


def test_the_two_grids_of_a_sheet_share_no_plane():
    """Two volumes with a side in the same place show gray patches in Cycles."""
    p = clouds.params_from_spec({"preset": "altostratus", "size": [12000.0, 12000.0, 700.0], "detail_radius": 3000.0, "resolution": 120})
    near, far = (sheet.sheet_cloud(**{k: v for k, v in settings.items() if k != "version"})[1] for _, _, settings in clouds._sheet_parts(p, 3))
    for axis in range(3):
        apart = (far.origin[axis] - near.origin[axis]) / near.voxel[axis]
        assert 0.1 < apart % 1.0 < 0.9


def test_only_a_very_flat_sheet_is_marched_through():
    flat = lambda **size: clouds.is_flat(clouds.params_from_spec({"preset": "cirrostratus", **size}))
    assert flat(size=[160000.0, 160000.0, 160.0]) and flat(size=[2000.0, 160000.0, 160.0])
    assert not flat() and not flat(size=[90000.0, 90000.0, 600.0])
    assert not clouds.is_flat(clouds.params_from_spec({"preset": "fair_weather"}))


def test_a_coarse_grid_shows_the_same_sheet():
    fine, coarse = made(spacing=[40.0, 20.0, 20.0])[0][::2, ::2], made()[0]
    assert np.corrcoef(fine.ravel(), coarse.ravel())[0, 1] > 0.98
    assert coarse.mean() == pytest.approx(fine.mean(), rel=0.03)


def test_water_follows_the_settings():
    def columns(**changes):
        size = (30000.0, 30000.0, 700.0)
        density, box = sheet.sheet_cloud(size, [200.0, 100.0, 20.0], 2, ring=(0.0, 8000.0), **changes)
        n, m = (k // 4 for k in density.shape[:2])
        return density[n:-n, m:-m].sum(axis=2) * box.voxel[2] / size[2]

    # optical_depth is meant for a closed sheet, so the mean over its height is 1 there
    assert 0.8 < np.median(columns(coverage=0.97, wispiness=0.2, unevenness=0.0)) < 1.2
    assert columns(coverage=0.4).mean() < 0.7 * columns(coverage=0.9).mean()
    low = [np.cumsum(sheet.sheet_cloud(SIZE, SPACING, 2, base_water=w)[0].sum(axis=(0, 1))) for w in (0.1, 1.0)]
    third = len(low[0]) // 3
    assert low[0][third] / low[0][-1] < 0.7 * low[1][third] / low[1][-1]


@pytest.mark.parametrize("name", [n for n, p in clouds.PRESETS.items() if p.get("kind") == "sheet"])
def test_presets_make_a_sheet(name):
    p = clouds.params_from_spec({"preset": name, "resolution": 60})
    assert not p.notes
    parts = clouds._sheet_parts(p, 0)
    assert [part[0] for part in parts] == ["sheet_near", "sheet_far"]
    settings = {k: v for k, v in parts[0][2].items() if k != "version"}
    density, box = sheet.sheet_cloud(**settings)
    assert 0.5 < density.max() <= sheet.CEILING and density.dtype == np.float32
    assert box.origin[2] > -p.size[2] and box.origin[2] + box.voxel[2] * box.shape[2] < 2.0 * p.size[2]


def test_a_sheet_without_a_time_is_the_one_at_time_zero():
    still, first = (clouds._sheet_parts(clouds.params_from_spec({"preset": "altostratus", **t}), 1) for t in ({}, {"time": 0.0}))
    assert [s[2] for s in still] == [s[2] for s in first]
    later = clouds._sheet_parts(clouds.params_from_spec({"preset": "altostratus", "time": 1.0}), 1)
    assert later[0][2] != first[0][2]
