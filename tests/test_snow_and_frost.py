"""Snow and frost: where they lie, how deep, and what stands through. Needs no Blender."""

import numpy as np
import pytest

from geosky import spec as specs
from geosky.ground import frost, sheet, snow


class Slope:
    """A plane that falls toward the east at ``steep`` degrees."""

    def __init__(self, steep):
        self.steep, self.tan = steep, np.tan(np.radians(steep))

    def height_at(self, x, y):
        return -self.tan * np.asarray(x, float)

    def slope_at(self, x, y):
        return np.full(np.shape(x), float(self.steep))

    def normal_at(self, x, y):
        out = np.zeros((*np.shape(x), 3))
        out[..., 0], out[..., 2] = np.sin(np.radians(self.steep)), np.cos(np.radians(self.steep))
        return out


def _field(reach=6.0, n=161):
    g = np.linspace(-reach, reach, n)
    return np.meshgrid(g, g)


def _calm(**more):
    return snow.resolve({"preset": "fresh", "wind": 0.0, "ripples": 0.0, "patchy": 0.0, "melt": 0.0, **more})


def test_every_preset_resolves_without_notes():
    for name in snow.PRESETS:
        assert not snow.resolve(name).notes
    for name in frost.PRESETS:
        assert not frost.resolve(name).notes
    with pytest.raises(ValueError):
        snow.resolve("slush")
    with pytest.raises(ValueError):
        frost.resolve("rime")


def test_it_lies_as_deep_as_asked_and_slides_off_steep_ground():
    x, y = _field()
    level = snow.Cover(_calm(depth=0.3), Slope(0.0), 1).depth_at(x, y)
    assert level.mean() == pytest.approx(0.3, rel=0.15)
    bank = snow.Cover(_calm(depth=0.3), Slope(46.0), 1).depth_at(x, y)
    wall = snow.Cover(_calm(depth=0.3), Slope(68.0), 1).depth_at(x, y)
    assert 0.2 * level.mean() < bank.mean() < level.mean()
    assert wall.mean() < 0.15 * level.mean()


def test_wind_heaps_it_behind_a_rock_and_scours_before_it():
    a = np.linspace(0.0, 2 * np.pi, 400)
    rock = np.concatenate([np.column_stack([0.8 * r * np.cos(a), 0.8 * r * np.sin(a), 1.1 * np.sqrt(1 - r * r) * np.ones(400)]) for r in np.linspace(0.02, 0.99, 30)])
    flat = lambda x, y: np.zeros(np.shape(x))  # noqa: E731
    post = snow.stone(rock, flat, 90.0)
    p = snow.resolve({"preset": "fresh", "depth": 0.25, "wind": 0.9, "ripples": 0.0, "patchy": 0.0, "melt": 0.0})
    cover = snow.Cover(p, Slope(0.0), 3, [post], bearing=90.0)
    lee = cover.depth_at(np.array([1.5]), np.array([0.0]))[0]
    before = cover.depth_at(np.array([-1.0]), np.array([0.0]))[0]
    assert lee > 1.25 * 0.25 > 0.25 > before


def test_it_melts_back_from_a_trunk():
    melted = snow.Cover(snow.resolve({"preset": "fresh", "depth": 0.1, "melt": 0.9, "wind": 0.0, "ripples": 0.0, "patchy": 0.0}), Slope(0.0), 3, [snow.trunk(0.0, 0.0, 0.3)])
    near, far = melted.depth_at(np.array([0.36]), np.array([0.0]))[0], melted.depth_at(np.array([4.0]), np.array([0.0]))[0]
    assert near < 0.35 * far


def test_the_snow_line_follows_the_season():
    p = snow.resolve({"preset": "by_season", "snow_line": 400.0})
    winter, spring, summer = (snow.line_of(p, t) for t in (snow.COLDEST, 0.35, 0.62))
    assert winter == pytest.approx(400.0, abs=40.0)
    assert winter < spring < summer
    x, y = np.full(3, 0.0), np.zeros(3)

    class High(Slope):
        def height_at(self, x, y):
            return np.array([0.0, 500.0, 2000.0])

    depth = snow.Cover(p, High(0.0), 1, time=snow.COLDEST).depth_at(x, y)
    assert depth[0] < 0.01 < depth[2]


def test_thin_snow_leaves_the_grass_standing():
    depth = np.array([0.0, 0.05, 0.2, 0.6])
    share = snow.standing(depth, 0.2, 0.5)
    assert share[0] == pytest.approx(1.0, abs=0.05) and np.all(np.diff(share) < 0.0) and share[3] < 0.05


def test_snow_is_the_same_twice_and_differs_with_the_seed():
    x, y = _field(3.0, 61)
    first, again, other = (snow.Cover(snow.resolve("windblown"), Slope(3.0), s).depth_at(x, y) for s in (5, 5, 6))
    assert np.array_equal(first, again) and not np.array_equal(first, other)


def test_frost_stays_in_the_shade():
    p = frost.resolve("hoar")
    gone = frost.left(np.array([0.0, 0.3 * p.minutes, 3.0 * p.minutes]), p)
    assert gone[0] == pytest.approx(1.0) and np.all(np.diff(gone) < 0.0) and gone[2] < 0.1


def test_the_morning_sun_comes_up_in_the_east():
    way = frost.sun_path(15.0, 120.0, 50.0, np.array([0.0, 60.0]))
    assert way.shape == (2, 3)
    assert way[1, 2] < way[0, 2], "an hour ago it stood lower"
    assert way[0, 0] > 0.0


def test_needles_stand_on_their_mesh():
    points = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.1, 0.004, 0], [0.0, 0.004, 0]])
    at, tris = frost.needles(points, np.array([[0, 1, 2], [0, 2, 3]]), 0.003, 900.0, 4)[:2]
    assert len(tris) > 20 and np.abs(at[:, 2]).max() < 0.012


def test_a_sheet_is_finest_before_the_camera():
    from geosky.water.sheet import Eye

    made = sheet.lay_out(Eye(0.0, 0.0, 1.6, 0.0, 50.0, 0.05), 0.0, 60.0)
    used, sizes, corners = sheet.keep(made, np.ones(made.x.size, bool))
    assert used.size == made.x.size and sizes.sum() == corners.size
    ahead = (np.abs(made.x) < 0.3) & (made.y > 1.0)
    near, far = made.spacing[ahead & (made.y < 2.0)].mean(), made.spacing[ahead & (made.y > 30.0)].mean()
    assert near < 0.01 < far


def test_a_spec_takes_a_word():
    out = specs.normalize({"snow": "dusting", "frost": True})
    assert out["snow"] == {"preset": "dusting"} and out["frost"] is not None
    assert specs.normalize({})["snow"] is None and specs.normalize({})["frost"] is None


def test_snow_drifts_behind_a_wall_and_is_scoured_before_it():
    p = snow.resolve({"preset": "fresh", "wind": 1.0, "melt": 0.0})
    wall = snow.Screen(0.0, 0.0, 0.0, 12.0, 1.8, 0.3)                    # its front looks north
    open_land = snow.Cover(p, None, 3, (), bearing=0.0)
    cover = snow.Cover(p, None, 3, (), bearing=0.0, walls=[wall])        # the wind blows north: the front is the lee
    s = np.linspace(-4.0, 4.0, 60)
    lee, before = cover.depth_at(s, np.full(60, 0.9)), cover.depth_at(s, np.full(60, -0.42))
    assert lee.mean() > 1.5 * open_land.depth_at(s, np.full(60, 0.9)).mean()
    assert before.mean() < 0.5 * open_land.depth_at(s, np.full(60, -0.42)).mean()
    far = np.full(60, 30.0)
    assert np.allclose(cover.depth_at(s, far), open_land.depth_at(s, far))
