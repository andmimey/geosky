"""A person's choices follow them from a mix to a picture. No Blender or sewing needed."""
import json

import numpy as np
import pytest

from geosky import cli, spec
from geosky.people import cast, dressing, fashion, figures, hair, population, style, suit
from geosky.people.dressing import sew


def test_one_stream_per_part():
    def draw(**asked):
        return population.draw(None, {"age": 34, "sex": "man", **asked}, 12)

    a = draw()
    for b in (draw(hair="bob"), draw(hair_color="blue"), draw(beard="full")):
        assert (a.colors, a.shoes, a.clothes) == (b.colors, b.shoes, b.clothes)
        assert a.eyes == b.eyes and a.skin == b.skin and a.measures == b.measures
    assert draw(hair="bob").hair_color == a.hair_color
    assert draw(hair_color="silver").hair["style"] == a.hair["style"]
    for b in (draw(shoes=False), draw(clothes="suit"), draw(colors="navy")):
        assert b.hair == a.hair
    assert draw(shoes=False).colors == a.colors
    assert draw(colors="navy").shoes == a.shoes
    assert draw(clothes="suit").palette == a.palette
    assert draw(clothes="suit").shoes == a.shoes


def test_names_lists_weights_and_details():
    mix = dict(hair={"bob": 2, "long": 1}, hair_color=["soft black", "pink"], beard={"none": 0, "short": 1},
               clothes={"class": ["formal", "everyday"]}, colors={"top": "wine"}, shoes={"leather": 1, "sneaker": 0})
    people = population.draw_group(None, mix, 60, 16)
    assert sum(w.hair["style"] == "bob" for w in people) == 40
    assert {p.hair_color for p in people} == {"soft black", "pink"}
    assert {p.clothes for p in people} == {"formal", "everyday"}
    assert all(p.hair["beard"] == 7 and p.shoes == "leather" for p in people)
    assert all(style.plain(p.clothes, p.colors)["top"] == style.colors.DYES["wine"] for p in people)
    for name in style.HAIR_COLORS:
        w = style.draw(5, "woman", age=85, texture=.99, hair={"style": "long", "part": 17}, hair_color=name)
        assert w["hair"]["style"] == "long" and w["hair"]["part"] == 17 and w["hair_color"] == name
        assert not hair.HairParams.from_dict(w["hair"]).notes
    for value in ([], {"bob": -1}, {"bob": 0}, "nonsense"):
        with pytest.raises(ValueError):
            style.draw(4, "man", hair=value)


def test_occasion_changes_the_group():
    def count(occasion):
        group = cast.draw([dict(count=50, occasion=occasion, area=dict(center=[0, 0], radius=45))], 4, cast.Site(), [])
        return sum(p.clothes == "athletic" for p in group)
    assert count("office") < 6 and count("sport") > 30


@pytest.mark.parametrize("who", [None, "large_city", {"age": 70, "sex": "man", "hair_color": ["red", "silver"]}])
def test_same_seed_in_scene_command_and_mix(monkeypatch, who):
    sent = {}
    monkeypatch.setattr(cli, "run_blender", lambda cmd, args, **kw: sent.update(args) or {})
    sewn = []
    monkeypatch.setattr(cli, "_dress", lambda given, outfit: sewn.append(outfit))
    options = ["--who", who if isinstance(who, str) else json.dumps(who)] if who else ["woman"]
    assert cli.main(["person", *options, "--seed", "12"]) == 0
    entry = {"who": who} if who else {"look": "woman"}
    p = cast.draw(spec.normalize({"people": [dict(entry, seed=12)]})["people"], 8, cast.Site(), [])[0]
    assert sent["hair"] == p.hair and sent["shoes"] == p.shoes and sent["suit"] == p.plain()
    assert sewn == ([] if p.clothes == "none" else [p.clothes])             # a portrait shows the collar
    assert cli.main(["person", *options, "--seed", "12", "--views", "eye,hand,palm"]) == 0 and len(sewn) <= 1
    if who:
        drawn = population.draw(None, who, seed=12)
        assert population.draw_group(None, who, 1, 12)[0].to_dict() == drawn.to_dict()
        assert drawn.hair == p.hair and drawn.colors == p.colors and drawn.shoes == p.shoes


def test_plain_suit_and_bare(monkeypatch):
    sent = {}
    monkeypatch.setattr(cli, "run_blender", lambda cmd, args, **kw: sent.update(args) or {})
    monkeypatch.setattr(cli, "_dress", lambda *a: pytest.fail("asked for sewing"))
    for flag, expected in [(["--clothes", "none"], True), (["--bare"], False)]:
        assert cli.main(["person", "man", "--views", "figure", "--hair", '["lob"]', "--hair-color", '{"blue":1}', *flag]) == 0
        assert sent["suit"] is expected and sent["hair"]["dye"] == "blue" and sent["hair"]["style"] == "lob"


@pytest.mark.parametrize("error", [dressing.MissingSolver(), dressing.NotWorn("bad fit")])
def test_one_line_when_sewing_fails(monkeypatch, capsys, error):
    from geosky.people import hand_pose, traits
    sent = {}
    monkeypatch.setattr(cli, "run_blender", lambda cmd, args, **kw: sent.update(args) or {})
    monkeypatch.setattr("geosky.people.Model", lambda: None)
    monkeypatch.setattr(traits, "design", lambda *a, **kw: None)
    monkeypatch.setattr(hand_pose, "standing", lambda *a, **kw: None)
    monkeypatch.setattr(dressing, "find", lambda *a, **kw: None)
    monkeypatch.setattr(dressing, "available", lambda: False)

    def fail(*a, **kw):
        raise error
    monkeypatch.setattr(dressing, "wear", fail)
    assert cli.main(["person", "--views", "figure"]) == 0
    message = capsys.readouterr().err
    assert len(message.splitlines()) == 1 and "plain suit" in message
    assert sent["clothes"] is None and sent["suit"]["top"] != sent["suit"]["trousers"]


def test_sewing_budget_and_missing_orders(tmp_path, monkeypatch):
    raw = dict(people=[{"seed": n, "position": [n, 0]} for n in range(4)] + [{"count": 2, "area": {"center": [0, 0], "radius": 20}}],
               sewing={"pixels": 400, "limit": 1})
    s = spec.normalize(raw)
    stage = figures.Stage(s["people"], 1, cast.Site(), [])
    stage.place()
    stage.levels = {p.name: ("full", px) for p, px in zip(stage.people, [399, 520, 650, 400, 900, 900])}
    assert [p.seed for p in sew.select(stage, **s["sewing"])] == [2]
    assert [p.seed for p in sew.select(stage, 400, 5)] == [2, 1, 3]
    assert not sew.select(stage, limit=0)
    monkeypatch.setattr(sew, "orders", lambda stage, people: [dict(name=p.name) for p in people])
    monkeypatch.setattr(sew, "garment", lambda order: None)
    monkeypatch.setattr(sew.solver, "available", lambda: False)
    sew.prepare(stage, tmp_path, **s["sewing"])
    assert json.loads((tmp_path / "sew.json").read_text()) == {"sew": [{"name": "person_3"}]}
    assert "plain suit" in stage.notes[-2]


def test_designed_hair_stays_as_given():
    for name in fashion.MODELS:
        look = fashion.person(name)
        p = cast.draw_who(look, [look["seed"]], False)[0]
        assert p["hair"] == look["hair"]


def test_raw_body_only_draws_a_style_when_asked():
    assert style.for_build(None, "man", None, None, None, None, None, True) == (None, None, None, True)
    for look in cast.LOOKS:
        p = cast.draw_who({"look": look}, [12], False)[0]
        result = style.for_build(12, look, None, None, None, None, None, True)
        assert result == (p["hair"], p["shoes"], None, style.plain(p["clothes"], p["colors"]))
    a, b, _, c = style.for_build(12, "man", 25, None, ["bob"], {"leather": 2}, "athletic", True, hair_color="pink")
    assert (a["style"], a["dye"], b, c["outfit"]) == ("bob", "pink", "leather", "athletic")


def test_shirt_sleeves_and_shorts_on_the_body():
    from geosky.people import Model
    try:
        m = Model()
    except FileNotFoundError:
        pytest.skip("no body file")
    segment = m.control[m.w_idx[:, 0]]
    data = dict(rest=m.template, rest_joints=m.template_joints, joint_names=m.joint_names, segment=segment)
    def covers(name, part):
        cut = suit.Cut(data, name)
        return (cut(m.template, cut.arm_share)[segment == m.J["left_" + part]] > 0).mean()
    assert covers("athletic", "arm") < covers("everyday", "arm") < covers("streetwear", "arm")
    assert covers("formal", "elbow") > .65 and covers("everyday", "elbow") < .05
    assert covers("athletic", "knee") < .05 and covers("everyday", "knee") > .9


def test_catalog_lists_the_choices(capsys):
    for part, name in (("hair", "bob"), ("clothes", "suit"), ("hair_color", "soft black"), ("colors", "wine"), ("occasion", "sport")):
        assert cli.main(["presets", part]) == 0
        assert name in json.loads(capsys.readouterr().out)[part]
    assert cli.main(["params", "style"]) == 0
    assert {p["name"] for p in json.loads(capsys.readouterr().out)["style"]} == set(style.PARTS)


def test_an_age_list_is_dealt_before_hair():
    people = cast.draw_who({"age": [23, 83], "hair_color": {"name": "brown", "gray": .25}}, list(range(20)), True)
    assert {p["age"] for p in people} == {23, 83}
    assert all(p["age"] == p["identity"].age and p["hair"]["gray"] == .25 for p in people)


def test_presewing_and_build_choose_the_same_visible_person(monkeypatch):
    people = [dict(position=[0, y], seed=seed) for seed, y in enumerate([0, 20])]
    camera = dict(location=[0, -4, 1], look_at=[0, 0, 1])
    raw = dict(people=people, cameras=[camera])
    monkeypatch.setattr(sew, "orders", lambda stage, people: [p.name for p in people])
    assert sew.scene(raw, None) == ["person_1"]
    assert sew.scene(dict(raw, sewing={"limit": 0}), None) == []
    assert sew.scene(dict(raw, sewing={"pixels": 100}), None) == ["person_1", "person_2"]
