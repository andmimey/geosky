"""Banks of mist: where they lie, what shape they have, and how they are kept. Needs no Blender."""

import json

import numpy as np
import pytest

from geosky import cache, catalog, spec as specs
from geosky.sky import air, mist


def valley(x, y):
    """A valley along y, 400 m deep and 3 km from crest to crest, with a gully every 700 m."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    side = np.minimum(np.abs(x) / 1500.0, 1.0)
    return 400.0 * side ** 1.5 - 40.0 * np.sin(np.pi * side) * np.cos(2.0 * np.pi * y / 700.0)


EYE = mist.View.looking((0.0, -2500.0, 260.0), (0.0, 0.0, 120.0), (0.7, 0.4))


def points(grid, least=0.02):
    """Places, heights and density of the voxels that hold mist."""
    i, j, k = np.nonzero(grid["values"] > least)
    (x0, y0, z0), (a, b, c) = grid["first"], grid["cell"]
    return x0 + a * i, y0 + b * j, z0 + c * k, grid["values"][i, j, k], np.full(len(i), a * b * c)


def weighted(values, grids_points, q):
    """Quantile of ``values`` by volume: near voxels are small and many."""
    order = np.argsort(values)
    share = np.cumsum(grids_points[order])
    return values[order][np.searchsorted(share, q * share[-1])]


def all_points(spec, **more):
    grids = mist.work_out(mist.banks_of(spec), valley, [EYE], detail=0.35, reach=4000.0, **more)
    assert grids
    return [np.concatenate(c) for c in zip(*(points(g) for g in grids))]


def test_every_preset_resolves_and_describes_itself():
    for name, preset in mist.PRESETS.items():
        assert preset["description"] and preset["environments"]
        assert mist.resolve(name).place == preset["place"]
    assert "banks" in catalog.PARTS


def test_a_bank_may_be_a_word_a_place_or_points():
    assert mist.resolve({}).place == "valley"
    assert mist.resolve({"place": "slopes"}).cover == mist.PRESETS["slopes"]["cover"]
    assert mist.resolve({"along": [[0, 0], [100, 0]]}).place == "line"
    assert mist.resolve({"preset": "veil", "seen": [[0.5, 0.5]]}).density == mist.PRESETS["veil"]["density"]
    for wrong in ({"along": [[1]]}, {"along": [[0, 0]], "seen": [[0, 0]]}, {"place": "line"}, {"place": "slopes", "along": [[0, 0]]}, {"between": [0.6, 0.2]}, "soup", {"hue": 3}):
        with pytest.raises(ValueError):
            mist.resolve(wrong)


def test_mist_in_a_valley_lies_on_its_floor():
    x, y, z, *_ = all_points(["valley"])
    assert np.percentile(z, 98) < 90.0 + 90.0                    # the floor lies between -40 and 40
    assert np.percentile(np.abs(x), 98) < 1100.0
    assert (z > valley(x, y) - 60.0).all()


def test_shreds_hang_on_the_slopes_and_not_on_the_floor():
    x, y, z, _, size = all_points([{"place": "slopes", "clear": 0.0}])
    assert weighted(np.abs(x), size, 0.03) > 180.0
    over = z - valley(x, y)
    assert np.percentile(over, 99) < 2.0 * 65.0
    assert (x < 0).any() and (x > 0).any()


def test_cover_says_how_much_of_the_slopes_carries_mist():
    few, many = (all_points([{"place": "slopes", "cover": c, "clear": 0.0}])[4].sum() for c in (0.15, 0.6))
    assert many > 2.0 * few > 0


def test_mist_lingers_in_the_gullies():
    x, y, _, d, size = all_points([{"place": "gullies", "cover": 1.0, "wide": 300.0, "clear": 0.0}])
    there = np.cos(2.0 * np.pi * y / 700.0)                       # 1 in a gully, -1 on a rib
    assert np.average(there, weights=d * size) > 0.35


def test_a_bank_lies_along_its_points():
    spec = {"along": [[-500, 0], [-300, 500]], "wide": 200.0, "deep": 60.0}
    x, y, z, *_ = all_points([spec])
    t = np.clip(((x + 500.0) * 200.0 + y * 500.0) / (200.0 ** 2 + 500.0 ** 2), 0.0, 1.0)
    away = np.hypot(x + 500.0 - 200.0 * t, y - 500.0 * t)
    assert away.max() < 1.35 * 100.0 + 20.0
    assert np.percentile(z - valley(x, y), 99) < 1.6 * 60.0


def test_a_bank_may_be_pointed_at_in_the_picture():
    (x, y, z), = mist.on_land([[0.5, 0.5]], EYE, valley)
    assert abs(x) < 1.0 and z == pytest.approx(float(valley(x, y)), abs=5.0)
    (x, y, z), = mist.on_land([[0.25, 0.4, 800.0]], EYE, valley)
    assert np.hypot(np.hypot(x, y + 2500.0), z - 260.0) == pytest.approx(800.0, abs=1e-6) and x < 0.0
    (x, y, z), = mist.on_land([[0.5, 0.01]], EYE, valley)         # in the sky: the land that stands nearest under it
    assert np.isfinite([x, y, z]).all()
    assert len(all_points([{"seen": [[0.3, 0.5], [0.45, 0.5]], "wide": 250.0}])[0]) > 50


def test_torn_mist_has_holes_and_soft_mist_has_none():
    spec = {"along": [[0, -200], [0, 600]], "wide": 500.0, "deep": 80.0}
    filled = {}
    for torn in (0.0, 1.0):
        grids = mist.work_out(mist.banks_of([{**spec, "torn": torn}]), valley, [EYE], detail=0.5, reach=4000.0)
        x, y, z, d, _ = (np.concatenate(c) for c in zip(*(points(g, 0.0) for g in grids)))
        core = (np.abs(x) < 80.0) & (y > 0.0) & (y < 400.0) & (z - valley(x, y) < 50.0) & (z > valley(x, y))
        filled[torn] = float(d[core].mean() / mist.resolve(spec).density)
    assert filled[0.0] > filled[1.0] + 0.1


def test_density_scales_the_mist():
    thin, thick = (all_points([{"along": [[0, 0], [0, 400]], "density": d}])[3].max() for d in (0.3, 0.6))
    assert thick == pytest.approx(2.0 * thin, rel=0.05)
    assert 0.1 < thin <= 0.3


def test_the_grids_hand_over_to_each_other():
    d = np.linspace(1.0, 11000.0, 4000)
    views_to = mist._rings([EYE], 12000.0)
    assert sum(mist._weight(d, near, far) for near, far, _ in views_to) == pytest.approx(np.ones(d.shape))
    assert all(a[2] < b[2] for a, b in zip(views_to, views_to[1:]))


def test_nothing_is_worked_out_behind_the_camera():
    _, y, *_ = all_points([{"along": [[0, -3400], [0, 0]], "wide": 300.0}])
    assert y.min() > -2600.0


def test_the_same_spec_gives_the_same_mist_and_another_seed_another():
    a, b, c = (all_points(["slopes"], seed=s) for s in (3, 3, 4))
    assert len(a[0]) == len(b[0]) and (a[3] == b[3]).all()
    assert len(a[0]) != len(c[0]) or (a[3] != c[3]).any()


def test_drift_moves_the_shreds_and_not_their_places():
    a, b = (all_points([{"along": [[0, -200], [0, 600]], "wide": 400.0, "shift": s}]) for s in (0.0, 60.0))
    assert abs(a[1].mean() - b[1].mean()) < 60.0 and len(a[0]) != len(b[0])


def test_the_key_follows_what_the_mist_depends_on():
    def key(banks=("slopes",), view=EYE, land=valley, seed=1, mark="a"):
        return mist._key(mist.banks_of(list(banks)), [view], land, seed, 4000.0, 1.0, mark)
    here = key()
    assert here == key() == key(land=lambda x, y: valley(x, y) + 1e-5)
    other = mist.View.looking((0.0, -2400.0, 260.0), (0.0, 0.0, 120.0), (0.7, 0.4))
    assert len({here, key(banks=("valley",)), key(view=other), key(land=lambda x, y: valley(x, y) + 30.0), key(seed=2), key(mark="b")}) == 6


def test_air_takes_banks_with_and_without_even_haze():
    assert not air.even({"banks": ["slopes"]}) and not air.even({"banks": "valley", "reach": 5000.0}) and not air.even(None)
    assert air.even("mist") and air.even({}) and air.even({"preset": "haze", "banks": ["valley"]}) and air.even({"visibility": 9.0, "banks": ["valley"]})
    assert air.resolve({"banks": "valley"}).banks == ["valley"]
    assert specs.normalize({"air": {"banks": ["slopes", {"place": "gullies"}]}})["air"]["banks"] == ["slopes", {"place": "gullies"}]
    with pytest.raises(ValueError):
        specs.normalize({"air": {"banks": ["soup"]}})


def test_a_camera_inside_a_bank_is_told_so():
    low = mist.View.looking((0.0, -500.0, 20.0), (0.0, 0.0, 40.0), (0.7, 0.4))
    grids = mist.work_out(mist.banks_of([{"preset": "valley", "torn": 0.0}]), valley, [low], detail=0.3, reach=600.0)
    assert 50.0 < mist.sight(grids, low) < 500.0
    assert mist.sight(grids, EYE) == np.inf


def test_mist_on_level_ground_needs_no_land():
    grids = mist.work_out(mist.banks_of(["field"]), lambda x, y: np.zeros(np.shape(x)), [mist.View.looking((0, 0, 1.7), (0, 10, 1.5))], detail=0.5, reach=300.0)
    z = np.concatenate([points(g)[2] for g in grids])
    assert len(z) and z.max() < 3.5


def test_a_machine_that_only_draws_says_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("GEOSKY_CACHE_ONLY", "1")
    with pytest.raises(cache.Missing, match="banks of mist"):
        mist._files(mist.banks_of(["slopes"]), valley, [EYE], 0, 4000.0, 0.4, str(tmp_path), "")
    stem = f"mist_{mist._key(mist.banks_of(['slopes']), [EYE], valley, 0, 4000.0, 0.4, '')}"
    (tmp_path / f"{stem}_0.vdb").write_text("grid")
    (tmp_path / f"{stem}.json").write_text(json.dumps({"grids": [{"file": f"{stem}_0.vdb"}], "seconds": 1.0}))
    facts, reused = mist._files(mist.banks_of(["slopes"]), valley, [EYE], 0, 4000.0, 0.4, str(tmp_path), "")
    assert reused and facts["grids"][0]["file"] == f"{stem}_0.vdb"
