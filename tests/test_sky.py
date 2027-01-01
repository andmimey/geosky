"""Checks on clouds that live: the same cloud at every moment, a flat base, and no jumps in time."""

import numpy as np
import pytest

from geosky.sky import clouds, evolution

SIZE = (1100.0, 950.0, 900.0)


def cloud(time, seed=8, resolution=72, **changes):
    return evolution.living_cloud(SIZE, resolution, seed, time=time, lifetime=60.0, turret_life=16.0, **changes)


def on_lattice(density, grid, span=160):
    """The density placed in a larger box, so that two moments can be compared voxel by voxel."""
    first = np.rint(grid.origin / grid.voxel).astype(int) + span // 2
    out = np.zeros((span,) * 3, np.float32)
    out[tuple(slice(a, a + n) for a, n in zip(first, density.shape))] = density
    return out


def base_height(density, grid):
    """Height at which the middle of the cloud's underside reaches half density, in meters."""
    middle = on_lattice(density, grid)[70:90, 70:90].mean(axis=(0, 1))
    return (np.argmax(middle > 0.2) - 80) * grid.voxel


def test_same_moment_gives_the_same_cloud():
    assert np.array_equal(cloud(25.0, resolution=48)[0], cloud(25.0, resolution=48)[0])


@pytest.mark.parametrize("time", [14.0, 38.0])
def test_nothing_pops(time):
    """A tenth of the time brings about a tenth of the change, whatever happens in between."""
    now, soon, later = (on_lattice(*cloud(t)) for t in (time, time + 0.05, time + 0.5))
    assert np.abs(soon - now).mean() < 0.25 * np.abs(later - now).mean()


def test_places_without_a_bulge_stay_empty():
    """Where fewer bulges are in reach than are mixed, none of them may be counted twice."""
    one = evolution.Bulges(center=np.zeros((1, 3)), radius=np.array([20.0]), up=np.array([[0.0, 0.0, 1.0]]), turned=np.zeros(1),
                           key=np.arange(1), dry=np.zeros(1))
    grid = evolution.Grid(np.array([-40.0, -40.0, -40.0]), 5.0, (17, 17, 17))
    _, owners = evolution.splat(one, grid, 10.0)
    assert (owners[0] == 0).any()
    assert all((rest == -1).all() for rest in owners[1:])


def test_pits_fill_up_and_creases_stay():
    """A pit too narrow for light is filled; an open surface and a right-angled crease are left alone."""
    voxel, radii = 4.0, (30.0, 15.0)
    block = np.zeros((65, 65, 65), np.float32)
    block[:, :, :33] = 1.0                                  # cloud below, with a pit 28 m wide in its top
    block[29:36, 29:36, 14:33] = 0.0
    block[8:11, 20:50, 20:33] = 0.0                         # and a slit 12 m wide
    evolution.fill_pits(block, voxel, radii)
    assert block[32, 32, 16:22].min() > 0.3
    assert block[9, 30:40, 20:24].min() > 0.3
    assert block[44:54, 10:20, 34:].max() == 0.0

    crease = np.zeros((65, 65, 65), np.float32)
    crease[:, :, :33] = crease[:33] = 1.0
    evolution.fill_pits(crease, voxel, radii)
    assert crease[45:55, 20:45, 34:40].max() == 0.0 and crease[34:40, 20:45, 45:55].max() == 0.0


def test_scud_hangs_under_the_base_and_leaves_it_in_place():
    plain, ragged = (cloud(30.0, scud=amount) for amount in (0.0, 1.0))
    assert abs(base_height(*ragged) - base_height(*plain)) < 0.04 * SIZE[2]
    under = [on_lattice(*c)[:, :, :79].sum() for c in (plain, ragged)]
    assert under[1] > 1.2 * under[0]


def test_base_stays_at_one_height():
    heights = [base_height(*cloud(t)) for t in (20.0, 29.0, 38.0)]
    assert max(heights) - min(heights) <= 2 * SIZE[0] / 72


def test_cloud_builds_and_falls_apart():
    water = [float(d.sum()) for d, _ in (cloud(t) for t in (6.0, 30.0, 58.0))]
    assert water[1] > 2 * water[0] and water[1] > 2 * water[2]


def test_drawn_numbers_depend_on_every_part_of_the_key():
    a = evolution.draw(3, np.arange(1000), 7)
    assert 0.0 <= a.min() and a.max() < 1.0 and abs(a.mean() - 0.5) < 0.05
    assert not np.allclose(a, evolution.draw(4, np.arange(1000), 7))


def test_a_still_cloud_does_not_depend_on_the_life_settings():
    p = clouds.params_from_spec({"preset": "mediocris"})
    assert p.time is None
    assert "time" not in clouds._heap_settings(p, p.size, p.resolution, 0)


def test_bake_asks_for_a_time():
    with pytest.raises(ValueError):
        clouds.bake({"preset": "mediocris", "cache_dir": "unused"})


def test_bulges_of_many_sizes():
    """Bulges differ more in size with ``lobe_spread``, and the cloud still changes without jumps and keeps its base."""
    climate = evolution.Climate(SIZE, 8, 60.0, 16.0, 7, 0.6, (0.0, 0.0), (1.0, 0.0), 0.5, 1.0)
    columns = evolution.thermals(climate, 25.0)
    sizes = []
    for spread in (0.0, 1.0):
        bulges, _ = evolution.ride(columns, 9, 15, (0.34, 0.62), 118.0, 1.0, spread)
        grown = bulges.radius[bulges.radius > 0.0]
        sizes.append(np.percentile(grown, 95) / np.percentile(grown, 25))
    assert sizes[1] > 1.2 * sizes[0]
    now, soon, later = (on_lattice(*cloud(t, lobe_spread=1.0)) for t in (25.0, 25.05, 25.5))
    assert np.abs(soon - now).mean() < 0.25 * np.abs(later - now).mean()
    assert abs(base_height(*cloud(25.0, lobe_spread=1.0)) - base_height(*cloud(25.0))) <= 2 * cloud(25.0)[1].voxel


def test_a_cloud_without_spread_is_the_cloud_it_was():
    """At 0 the shape is the same, and so is what its file in a cache is named after."""
    assert np.array_equal(cloud(25.0, resolution=48)[0], cloud(25.0, resolution=48, lobe_spread=0.0)[0])
    asked = ({**more, "preset": "mediocris", "time": 20.0} for more in ({}, {"lobe_spread": 0.0}, {"lobe_spread": 0.5}))
    settings = [clouds._living_shape(clouds.params_from_spec(spec), 3)[2] for spec in asked]
    assert settings[0] == settings[1] and "lobe_spread" not in settings[0]
    assert settings[2]["lobe_spread"] == 0.5


LARGE = {"lobe_spread": 1.0, "cauliflower": True, "torn_edges": True, "broken_base": True}


def cover(density, water=2.0):
    """Share of the map that the cloud hides when one looks straight down on it."""
    return float((density.sum(axis=2) > water).mean())


def test_new_detail_is_off_unless_asked_for():
    p = clouds.params_from_spec({"preset": "mediocris", "time": 20.0})
    assert not any((p.cauliflower, p.torn_edges, p.broken_base, p.fold_limit, p.sky_haze)) and p.broken_layer == "none"
    assert not set(clouds.LIFE_OPTIONS) & set(clouds._living_shape(p, 3)[2]), "clouds kept in a cache are still found"
    usual = cloud(25.0, resolution=48)[0]
    assert np.array_equal(usual, cloud(25.0, resolution=48, **clouds.LIFE_OPTIONS)[0])
    for option in ("cauliflower", "torn_edges", "broken_base"):
        other = cloud(25.0, resolution=48, **{option: True})[0]
        assert other.shape != usual.shape or np.abs(other - usual).max() > 0.1, f"{option} changes the cloud"
        asked = clouds.params_from_spec({"preset": "mediocris", "time": 20.0, option: True})
        assert clouds._living_shape(asked, 3)[2][option] is True


@pytest.mark.parametrize("time", [17.0, 33.0])
def test_a_cloud_with_every_detail_changes_without_jumps(time):
    now, soon, later = (on_lattice(*cloud(t, **LARGE)) for t in (time, time + 0.05, time + 0.5))
    assert np.abs(soon - now).mean() < 0.25 * np.abs(later - now).mean()


def test_a_broken_base_lets_light_through():
    """Near its base the cloud has gaps, and it gets denser with height instead of starting as a flat plate."""
    plate, broken = (on_lattice(*cloud(30.0, scud=0.0, **more)) for more in ({}, {"broken_base": True}))
    low = np.s_[:, :, 80:84]
    assert broken[low].sum() < 0.8 * plate[low].sum()
    assert np.array_equal(plate[:, :, 110:], broken[:, :, 110:]), "the heads stay as they were"


def test_mist_in_the_folds():
    """More mist makes the deep folds lighter and takes nothing away."""
    usual, misty = (on_lattice(*cloud(30.0, **LARGE, fold_mist=share)) for share in (0.03, 0.5))
    assert (misty - usual).min() > -1e-3 and misty.sum() > usual.sum()


def test_one_fold_can_be_kept_from_getting_too_deep():
    """Between two walls the floor comes forward to the depth asked for, and the cloud beside them stays."""
    n, voxel, scale, depth = 128, 8.0, 1000.0, 60.0
    grid = evolution.Grid(np.array([-512.0, -512.0, 0.0]), voxel, (n, n, n))
    x, y, z = grid.axes()
    left, right = np.array([-90.0, 0.0, 560.0]), np.array([30.0, 0.0, 400.0])
    heads = evolution.Bulges(center=np.array([left, right]), radius=np.array([180.0, 120.0]), up=np.tile([0.0, 0.0, 1.0], (2, 1)),
                             turned=np.zeros(2), key=np.array([evolution.column_key(1, 8), evolution.column_key(2, 31)]), dry=np.zeros(2))
    block = np.zeros((n, n, n), np.float32)
    block[:, y > -150.0, :] = 1.0
    fold = np.abs(x) < 45.0
    block[np.ix_(fold, (y > -150.0) & (y < 100.0), np.ones(n, bool))] = 0.0
    before = block.copy()
    evolution._raise_floor(block, grid, heads, scale, *(int(k) for k in heads.key), depth)
    assert np.array_equal(block[~fold], before[~fold]), "only the fold changes"
    middle = np.argmin(np.abs(x)), slice(None), np.argmin(np.abs(z - 440.0))
    floor = y[np.argmax(block[middle] > 0.3)]
    assert -150.0 + 0.5 * depth < floor < 40.0, "the floor has come forward and not past the walls"
    missing = before.copy()
    evolution._raise_floor(missing, grid, heads, scale, 1, 2, depth)
    assert np.array_equal(missing, before), "nothing happens while the two heads are not there"
    with pytest.raises(ValueError, match="fold_limit"):
        clouds.params_from_spec({"preset": "mediocris", "time": 20.0, "fold_limit": [8, 31]})


def test_a_broken_bank_and_the_last_scraps_of_a_cloud():
    size = (9000.0, 2500.0, 1100.0)

    def layer(time, seed=3, remnants=False):
        return evolution.broken_layer(size, 120, seed, time=time, wind=(0.9, 0.4), remnants=remnants)

    (bank, low), (scraps, high) = layer(20.0), layer(20.0, remnants=True)
    assert 0.1 < cover(bank) < 0.8, "clouds with clear lanes between them"
    assert scraps.sum() < 0.5 * bank.sum() and high.origin[2] > low.origin[2] + 0.3 * size[2], "thin, and near the old tops only"
    for remnants in (False, True):
        now, soon, later = (on_lattice(*layer(t, remnants=remnants)) for t in (20.0, 20.05, 20.5))
        assert np.array_equal(now, on_lattice(*layer(20.0, remnants=remnants)))
        assert np.abs(soon - now).mean() < 0.25 * np.abs(later - now).mean()
    kind, _, settings = clouds._living_shape(clouds.params_from_spec({"preset": "mediocris", "time": 20.0, "broken_layer": "bank"}), 3)
    assert kind == "broken_layer" and settings["remnants"] is False and "towers" not in settings
