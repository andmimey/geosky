"""What must hold when grass bends in the wind and when a rock grows old. Plain numpy, no Blender."""

import numpy as np
import pytest

from geosky.ground import flora_geometry, grass, grass_geometry, grass_wind, rocks
from geosky.ground.rock_shape import RockField, _WornField, make_rock


def _plants():
    rng = np.random.default_rng(3)
    style = grass_geometry.BladeStyle(0.33, 0.0026, 1.0)
    yield grass_geometry.tuft(rng, style, 12, 0.05)
    for kind in grass_geometry.SEED_HEADS:
        yield grass_geometry.stalk_clump(rng, kind, 0.68, 2, 0.03, 0.12, 0.003)
    for make, *_ in flora_geometry.SPECIES.values():
        yield make(rng)


def test_stems_keep_their_length_and_root():
    rng = np.random.default_rng(1)
    lines = np.cumsum(rng.normal([0.0, 0.0, 0.08], 0.02, (40, grass_wind.AXIS_POINTS, 3)), axis=1)
    length = lambda p: np.linalg.norm(np.diff(p, axis=1), axis=2)
    for bend in (-0.1, 0.3, 1.0, 1.7):
        bent, _ = grass_wind.bend_axes(lines, np.ones(40), np.full(40, 1.5), bend)
        assert np.allclose(length(bent), length(lines))
        assert np.allclose(bent[:, 0], lines[:, 0])


def test_stems_bend_as_a_curve():
    upright = np.zeros((1, grass_wind.AXIS_POINTS, 3))
    upright[0, :, 2] = np.linspace(0.0, 0.6, grass_wind.AXIS_POINTS)
    bent, _ = grass_wind.bend_axes(upright, np.ones(1), np.full(1, 1.5), 0.8)
    step = np.diff(bent[0], axis=0)
    angle = np.arctan2(step[:, 0], step[:, 2])
    assert (np.diff(angle) > 0).all() and angle[0] < 0.1 and angle[-1] > 0.5


def test_plants_move_downwind_and_stay_rooted():
    for plant in _plants():
        model = plant.arrays()
        rest, bent = model["verts"], grass_wind.bend_model(model, 0.8)
        top = rest[:, 2] > 0.8 * rest[:, 2].max()
        assert np.isfinite(bent).all()
        assert (bent[top, 0] - rest[top, 0]).mean() > 0.02 * rest[:, 2].max()
        foot = (model["axis"] >= 0) & (model["along"] < 0.02) & (rest[:, 2] < 0.01)
        assert np.abs(bent[foot] - rest[foot]).max(initial=0.0) < 0.006


def test_gust_starts_and_ends_calm():
    table, start = grass_wind.response_table([1.0, 2.0], duration=1.5, count=1, sway=0.5)
    assert abs(table[:, 0]).max() < 1e-3 and abs(table[:, -1]).max() < 0.02
    assert 0.8 < table.max() < 1.5 and start < 0


def test_groups_and_flower_zones():
    params, place, _ = grass.resolve({"preset": "meadow", "groups": [{"kind": "poppy", "x": 1, "y": 2, "count": 3}, {"kind": "oat", "x": 0, "y": 0}],
                                      "exclude": [{"x": 0, "y": 0, "radius": 1, "only": "flowers"}, {"x": 5, "y": 0, "radius": 1}]})
    layers, cells = grass.group_layers(params, 1, place["groups"])
    assert [l["name"] for l in layers] == ["group 1 poppy", "group 2 oat"] and set(cells) == {grass.GROUPS, grass.GROUPS + 1}
    assert len(grass.zone_table(place)[0]) == 1 and len(grass.zone_table(place, flowers=True)[0]) == 2
    with pytest.raises(ValueError):
        grass.group_layers(params, 1, [{"kind": "tulip", "x": 0, "y": 0}])


def test_a_dense_spike_gives_way_less_than_a_panicle():
    params, place, _ = grass.resolve({"preset": "meadow", "groups": [{"kind": "spike", "x": 1, "y": 2}, {"kind": "panicle", "x": 0, "y": 1}, {"kind": "poppy", "x": 0, "y": 2}]})
    spike, panicle, poppy = (l["give"] for l in grass.group_layers(params, 1, place["groups"])[0])
    assert 0.0 < spike < panicle == poppy == 1.0
    assert set(grass.STALK_GIVE) == set(grass.STALK_RATE) == set(grass_geometry.SEED_HEADS)


def test_a_rock_only_loses_stone_as_it_ages():
    rng = np.random.default_rng(5)
    points = rng.uniform(-1.1, 1.1, (6000, 3))
    spec = {"preset": "boulder", "roundness": 0.5, "cracks": 2}
    fresh = RockField(rocks.aged(rocks.resolve({**spec, "age": 0.0})), 4)
    solid = fresh(points) < 0.0
    volumes = []
    for age in (0.0, 0.3, 0.6, 1.0):
        field = _WornField(fresh, RockField(rocks.aged(rocks.resolve({**spec, "age": age})), 4))
        now = field(points) < 0.0
        assert not (now & ~solid).any()
        volumes.append(now.sum())
    assert volumes[0] > 0 and all(a >= b for a, b in zip(volumes, volumes[1:]))


def test_a_rock_changes_little_from_one_age_to_the_next():
    tops = []
    for age in (0.40, 0.44):
        p = rocks.aged(rocks.resolve({"preset": "boulder", "age": age, "detail": 48}))
        points = make_rock(p, 4).points
        tops.append(np.array([points.min(axis=0), points.max(axis=0)]))
    assert np.abs(tops[0] - tops[1]).max() < 0.02


def test_far_ground_takes_the_color_of_its_field():
    color = {name: grass.field_color(grass.resolve({"preset": name})[0]) for name in grass.PRESETS}
    assert all((c > 0.02).all() and (c < 0.6).all() for c in color.values())
    green = lambda c: c[1] / c[0]
    assert green(color["lawn"]) > green(color["meadow"]) > green(color["dry_field"])
