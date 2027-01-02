"""A wood as one entry of a spec: where its trees stand, how they have fared, and where light gets in. No Blender."""

import math

import numpy as np
import pytest

from geosky import environments
from geosky.trees import crowded, species, tree, wood


def _plan(more=None, **how):
    return wood.plan({"preset": "redwood", "reach": 90.0, **(more or {})}, 3, **how)


def _gaps(x, y):
    return np.hypot(x[:, None] - x[None], y[:, None] - y[None]) + 999.0 * np.eye(len(x))


def test_every_preset_resolves_without_notes_and_names_what_exists():
    from geosky.ground import forest_floor
    for name, preset in wood.PRESETS.items():
        p = wood.resolve(name)
        assert not p.notes and preset["description"] and set(preset["environments"]) <= set(environments.ENVIRONMENTS)
        assert p.floor in forest_floor.PRESETS
    with pytest.raises(ValueError, match="unknown wood preset"):
        wood.resolve("jungle")
    with pytest.raises(ValueError):
        wood.resolve({"species": "plastic_palm"})


@pytest.mark.parametrize("glade", [{"radius": 5}, {"at": [0, 0]}, {"at": [0, 0], "radius": 4, "length": 20}, {"at": [0, 0], "radius": 4, "depth": 1}])
def test_a_glade_that_says_too_little_or_too_much_is_refused(glade):
    with pytest.raises(ValueError, match="wood.glades.0"):
        wood.resolve({"glades": [glade]})


def test_a_tall_tree_has_more_room_than_a_weak_one():
    at = _plan().places
    x, y, rank = (v[~at.under] for v in (at.x, at.y, at.rank))
    near = _gaps(x, y).min(1)
    assert near[rank > 0.8].mean() > 1.15 * near[rank < 0.35].mean()
    assert near.min() > 0.6 * 6.3
    assert rank.std() > 0.18 and _plan({"unequal": 0.0}).places.rank[:50].std() < 1e-6


def test_the_wood_fills_its_reach_evenly():
    made = _plan({"reach": 150.0, "understory": 0.0}).places
    d = np.hypot(made.x, made.y)
    assert d.max() <= 150.0
    inner, outer = (d < 75.0).sum() / 75.0 ** 2, (d >= 75.0).sum() / (150.0 ** 2 - 75.0 ** 2)
    assert inner == pytest.approx(outer, rel=0.1)


def test_a_glade_takes_out_trees_and_moves_none():
    whole, cut = _plan(), _plan({"glades": [{"at": [20.0, 30.0], "radius": 12.0}, {"at": [-10.0, 10.0], "length": 40.0, "width": 8.0, "bearing": 270.0}]})
    a, b = ({(round(u, 6), round(v, 6), int(m)) for u, v, m, under in zip(w.places.x, w.places.y, w.places.model, w.places.under) if not under} for w in (whole, cut))
    assert b < a
    x, y = np.array([p[:2] for p in b]).T
    assert np.hypot(x - 20, y - 30).min() >= 12.0
    assert not ((x < -12) & (x > -48) & (np.abs(y - 10.0) < 3.9)).any()
    gone = np.array([p[:2] for p in a - b])
    assert (np.hypot(gone[:, 0] - 20, gone[:, 1] - 30) < 12.0).sum() >= 4 and ((np.abs(gone[:, 1] - 10.0) < 4.1) & (gone[:, 0] < -9)).sum() >= 3


@pytest.mark.parametrize("azimuth", [15.0, 130.0, 250.0])
def test_lanes_run_toward_the_sun(azimuth):
    w = _plan({"sun_lanes": 5, "reach": 200.0}, sun_azimuth=azimuth, eyes=[(5.0, -8.0)])
    a = math.radians(azimuth)
    assert len(w.openings) == 5
    for x, y, x2, y2, half in w.openings:
        assert math.degrees(math.atan2(x2 - x, y2 - y)) % 360.0 == pytest.approx(azimuth)
        assert 45.0 < (x - 5.0) * math.sin(a) + (y + 8.0) * math.cos(a) < 90.0, "ahead of the camera"
        # a line of sight up the lane meets no trunk
        t = np.linspace(0, 1, 50)
        for u, v in zip(x + t * (x2 - x), y + t * (y2 - y)):
            assert np.hypot(w.places.x[~w.places.under] - u, w.places.y[~w.places.under] - v).min() >= half - 1e-9


def test_trunks_stand_where_you_put_them_and_the_camera_has_its_place():
    w = _plan({"trunks": [[2.0, 3.0, 1.0], [-4.0, 9.0]], "clear": 6.0}, eyes=[(0.0, 0.0), (30.0, 0.0)])
    at = w.places
    assert at.x[:2].tolist() == [2.0, -4.0] and at.rank[0] == 1.0
    d = np.hypot(at.x[~at.under], at.y[~at.under])
    assert (d < 6.0).sum() == 1 and np.hypot(at.x - 30.0, at.y)[~at.under].min() >= 6.0
    assert (at.near == (np.minimum(np.hypot(at.x, at.y), np.hypot(at.x - 30.0, at.y)) < 15.0)).all()


def test_no_tree_stands_where_there_is_no_ground():
    at = _plan(inside=lambda x, y: y > 10.0).places
    assert at.y.min() > 10.0
    w = _plan(inside=lambda x, y: np.zeros(len(x), bool))
    assert not len(w.places) and any("no trees" in n for n in w.notes)


def test_a_wood_is_grown_from_its_models_whatever_the_layout():
    one, two = _plan(), _plan({"glades": [{"at": [0, 40], "radius": 15}], "trunks": [[1, 9]], "center": [300, 0]})
    assert one.models == two.models
    tall = [m for m in one.models if m["name"].startswith("wood_")]
    assert len(tall) == 24 and len({m["seed"] for m in one.models}) == len(one.models)
    assert all(m["alone"] and m["position"] == [0.0, 0.0] for m in one.models)
    at = one.places
    assert set(at.model[~at.under]) <= set(range(24)) and at.model[at.under].min() >= 24
    ranks = np.array([m["rank"] for m in tall])
    assert np.corrcoef(ranks[at.model[~at.under]], at.rank[~at.under])[0, 1] > 0.9, "a tall tree repeats a tall one"


def test_species_come_in_their_shares():
    w = wood.plan({"preset": "mixed", "reach": 160.0, "understory": 0.0}, 1)
    names = np.array([w.models[m]["species"] for m in w.places.model])
    assert (names == "english_oak").mean() == pytest.approx(3 / 9, abs=0.06) and (names == "silver_birch").mean() == pytest.approx(1 / 9, abs=0.05)


def test_the_understory_keeps_out_of_the_trunks():
    at = _plan({"understory": 4.0}).places
    small, tall = at.under, ~at.under
    assert small.sum() > 200
    assert np.hypot(at.x[small][:, None] - at.x[tall], at.y[small][:, None] - at.y[tall]).min() > 1.0
    assert not _plan({"understory": 0.0}).places.under.any()


@pytest.mark.parametrize("name, age", [("coast_redwood", 70), ("norway_spruce", 50), ("beech", 50), ("english_oak", 50)])
def test_a_forest_grown_tree_is_a_pole_with_a_crown_on_top(name, age):
    def facts(**how):
        sk = tree.grow({"species": name, "age": age, "seed": 2, **how})[0].skeleton()
        z, main, young = sk.pos[:, 2], sk.order == 0, (sk.order > 0) & (sk.year - sk.birth <= 2)
        crown = np.percentile(np.hypot(*sk.pos[young, :2].T), 95)
        return z.max(), np.percentile(z[young], 3), crown, np.interp(1.3, z[main], sk.radius[main])

    (high, base, wide, girth), (high0, base0, wide0, girth0) = facts(grown_in="forest"), facts()
    assert base > 0.3 * high and base > 1.5 * base0
    assert wide / high < 0.9 * wide0 / high0 or wide < 0.65 * crowded.ROOM, "its crown is as narrow as the gap it holds"
    assert girth < girth0
    low = facts(grown_in="forest", rank=0.1)
    assert low[0] < 0.9 * high and low[3] < girth


def test_where_a_tree_grew_up_is_a_word_that_exists():
    with pytest.raises(ValueError, match="grown_in"):
        tree.resolve({"species": "beech", "grown_in": "a field"})
    p = tree.resolve({"species": "beech", "age": 60, "grown_in": "forest", "params": {"reach": 9.0}})["params"]
    assert p.reach == 9.0 and p.clear_trunk > 5.0, "what the entry names itself comes last"


def test_saplings_come_out_about_as_tall_as_asked():
    for name, tall, seed in (("coast_redwood", 4.0, 1), ("coast_redwood", 5.0, 6), ("coast_redwood", 5.0, 2), ("beech", 4.0, 1)):
        age, params = crowded.sapling(species.get(name)["params"], tall, np.random.default_rng(seed))
        sk = tree.grow({"species": name, "age": age, "seed": seed, "params": params})[0].skeleton()
        assert 0.6 * tall < sk.pos[:, 2].max() < 1.4 * tall, name


@pytest.mark.parametrize("name, most", [("japanese_maple", 5.0), ("beech", 5.0), ("rowan", 5.0), ("norway_spruce", 12.0), ("coast_redwood", 12.0)])
def test_light_gets_through_a_small_tree_in_the_shade(name, most):
    from geosky.trees import far
    age, young = crowded.sapling(species.get(name)["params"], 4.0, np.random.default_rng(2))
    grown, res, *_ = tree.grow({"species": name, "age": age, "seed": 5, "params": young})
    sk = grown.skeleton()
    assert 3.0 < sk.pos[:, 2].max() < 5.5
    q = far.foliage(sk, res, "summer", 1).verts.reshape(-1, 4, 3)
    leaves = 0.5 * np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1).sum()
    assert 0.3 < leaves / (math.pi * np.percentile(np.hypot(*sk.pos[:, :2].T), 97) ** 2) < most, "layers of leaves over the ground it covers"


@pytest.mark.parametrize("seed", [1, 3, 5])
def test_a_coast_redwood_keeps_one_straight_leader(seed):
    sk = tree.grow({"species": "coast_redwood", "age": 45, "seed": seed})[0].skeleton()
    line = [0]
    while sk.main[line[-1]] >= 0:
        line.append(int(sk.main[line[-1]]))
    bole = sk.pos[line].astype(float)
    z = np.arange(2.0, 0.85 * bole[:, 2].max(), 2.0)
    way = np.diff(np.column_stack([np.interp(z, bole[:, 2], bole[:, n]) for n in (0, 1)] + [z]), axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    assert np.degrees(np.arccos(np.clip((way[1:] * way[:-1]).sum(1), -1.0, 1.0))).max() < 8.0


def test_gaps_are_open_ground_and_move_no_tree():
    closed, gappy = (wood.plan({"preset": "beech", "gaps": g, "reach": 200.0, "sources": 2}, 3) for g in (0.0, 0.2))
    (x, y), (u, v) = ((w.places.x[~w.places.under], w.places.y[~w.places.under]) for w in (closed, gappy))
    assert set(zip(u, v)) < set(zip(x, y))
    assert 0.72 < len(u) / len(x) < 0.9
    q = np.random.default_rng(1).uniform(-300.0, 300.0, (2, 100000))
    assert wood.fallen(*q, gappy.params, 3).mean() == pytest.approx(0.2, abs=0.04)
    small = np.array([w.places.under.sum() for w in (closed, gappy)])
    assert small[1] > 1.2 * small[0], "small trees come up where there is light"
