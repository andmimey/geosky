"""More than one cut per class. No Blender or cloth solver."""
import json

import numpy as np
import pytest

from geosky import cli
from geosky.people import cast, fashion, lod, model, plain, population, poses, style, traits
from geosky.people.dressing import dress, wardrobe
from geosky.people.dressing.body import Person
from geosky.people.dressing.finish import Finished


def test_separate_garment_draw():
    for seed in range(20):
        base = style.draw(seed, "woman")
        for name in ("tee", "sweater", "shirt_dress", "skirt", "hoodie", "tracksuit"):
            other = style.draw(seed, "woman", clothes=name)
            for key in ("hair", "hair_color", "palette"):
                assert other[key] == base[key]
            if other["shoes"]["model"] == base["shoes"]["model"]:         # the same pair, unless the garment asks for another kind
                assert other["shoes"] == base["shoes"]
    for name in fashion.MODELS:
        look = fashion.person(name)
        person = cast.draw_who(look, [look["seed"]], False)[0]
        assert person["clothes"] in wardrobe.CLASSES
        assert person["hair"] == look["hair"]


def test_shoes_go_with_the_garment():
    def leather(name):
        return np.mean([style.draw(seed, "woman", clothes=name)["shoes"]["model"] == "leather" for seed in range(60)])
    assert leather("tracksuit") < .1 and leather("hoodie") < .25
    assert leather("skirt") > .6 and leather("suit") > .8


def test_classes_and_garments():
    def clothes(kind, sex):
        return [style.garment(p["clothes"], p["colors"]) for p in
                (style.wardrobe(seed, 25, {"clothes": kind}, sex) for seed in range(240))]
    assert set(clothes("everyday", 0)) == {"everyday", "sweater"}
    for name, kind in wardrobe.ORIGINAL.items():
        assert set(clothes({"class": kind, "garment": name}, 1)) == {kind}
    women, men = (clothes("formal", sex) for sex in (0, 1))
    for name in ("skirt", "shirt_dress"):
        assert 0 < men.count(name) < women.count(name)


def test_same_cut_in_command_and_mix(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_dress", lambda given, outfit: seen.append(outfit))
    monkeypatch.setattr(cli, "run_blender", lambda *a, **kw: {})
    request = {"class": {"sweater": 0, "shirt_dress": 1}, "colors": {"top": "rust"}}
    assert cli.main(["person", "--who", "large_city", "--clothes", json.dumps(request)]) == 0
    assert seen == ["shirt_dress"]
    mix = {"preset": "large_city", "clothes": [request]}
    p = population.draw(None, mix, 3)
    assert p.clothes == seen[0]
    assert p.colors["shirt_dress"]["color"] == p.colors["dress_skirt"]["color"] == style.colors.DYES["rust"]
    assert "belt" in p.colors["dress_skirt"]
    assert cast.draw_who({"who": mix}, [3], False)[0]["colors"] == p.colors


@pytest.fixture(scope="module")
def woman():
    try:
        m = model.Model()
    except FileNotFoundError:
        pytest.skip("no body file")
    return Person(identity=traits.design(m, "woman", seed=7))


def test_raglan_and_ribs(woman):
    _, (g,) = dress.cut(woman, ("sweater",), .02)
    assert g.report()["shoulder L"][0] < 3
    a = g.arrays()
    f = Finished({"tee_" + key: value for key, value in a.items()} |
                 dict(tee_style="sweater", tee_v=a["start"], body_v=woman.pose("sew")[0], body_skin=woman.skin), "tee")
    ribs = [(v, tri) for name, v, tri in f.details() if name == "rib"]
    assert len(ribs) == 6
    for v, tri in ribs:
        assert np.isfinite(v).all() and len(tri) > 100 and tri.max() < len(v)


@pytest.mark.parametrize("name", ["skirt", "shirt_dress"])
def test_one_open_hem(woman, name):
    m, (skirt, top) = dress.cut(woman, wardrobe.OUTFITS[name], .02)
    assert top.style == ("shirt" if name == "skirt" else name)
    levels = m["_levels"]
    assert {s[0] for s in skirt.seams} == {"side L", "side R", "band side L", "band side R", "waist front", "waist back"}
    for p in skirt.pieces[::2]:
        hem = p.uv[p.runs["hem"]]
        assert levels["ankle"] < hem[:, 1].min() < levels["knee"]
        assert np.ptp(hem[:, 0]) > 1.5 * np.ptp(p.uv[p.runs["waist"], 0])


def test_midi_at_every_distance(woman):
    for level in range(5):
        try:
            small = lod.LodModel(level=level, carriers=True)
        except FileNotFoundError:
            pytest.skip("no levels")
        body = poses.Body(small, woman.identity, woman.m.joint_names)
        v, _ = body(*poses.solve(body, "walk", seed=7, moment=1, rounds=2))
        for name in ("skirt", "shirt_dress"):
            cut = plain.Pattern(body.rest, body.joints, body.names, body.segment, small.triangles, name, level)
            dyes = style.plain(name, style.draw(3, "woman", clothes=name)["colors"])
            mask, points, panels, dye = cut.dress(v, dyes, 3)
            assert len(panels) and np.isfinite(points).all() and len(dye) == len(points)
            assert not mask[body.part("left_foot", "right_foot")].any()
            assert mask[body.part("left_leg", "right_leg")].all()
            assert .12 < points[:, 2].min() < .45
            # A single skirt bridges the legs across the front and back.
            cross = points[panels, 0]
            assert np.any((cross.min(1) < 0) & (cross.max(1) >= 0) & (points[panels, 2].max(1) < .55))


@pytest.mark.parametrize("name", ["hoodie", "tracksuit"])
def test_sportswear(woman, name):
    _, (legs, top) = dress.cut(woman, wardrobe.OUTFITS[name], .02)

    def finish(g):
        a = g.arrays()
        data = {g.name + "_" + k: v for k, v in dict(a, style=g.style, v=a["start"]).items()}
        f = Finished(dict(data, body_v=woman.pose("sew")[0], body_skin=woman.skin), g.name)
        parts = []
        for piece, v, tri in f.details():
            assert np.isfinite(v).all() and (not len(tri) or tri.max() < len(v))
            if len(tri):
                parts.append(piece)
        return parts

    parts = finish(top)
    if name == "hoodie":
        assert legs.style == "wide"
        assert parts.count("drawstring") == 2 and parts.count("pocket facing") == 2
        assert {"hood", "lining", "pouch", "cowl"} <= set(parts)
    else:
        assert {"stand", "zipper", "zip tape"} <= set(parts)
        assert parts.count("binding") == 2
        assert finish(legs).count("rib") == 4
        for p in legs.pieces:
            if "hem" in p.runs:
                assert np.ptp(p.uv[p.runs["hem"], 0]) < .21


def test_names_in_scene_and_catalog():
    for group, names in style.VARIANTS.items():
        assert all(name in style.CLOTHES for name in names)
        for name in names:
            request = dict(look="woman", clothes={"class": group, "garment": {name: 1}}, seed=32)
            p = cast.draw([request], 4, cast.Site(), [])[0]
            assert p.clothes == p.plain()["outfit"] == name
            assert set(p.colors) == set(wardrobe.OUTFITS[name])
    with pytest.raises(ValueError):
        style.draw(4, "man", clothes={"class": "everyday", "garment": "skirt"})
