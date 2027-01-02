"""People in a scene: what the spec takes, where they stand, how finely they are drawn and how they are posed. NumPy only."""

import json
import os

import numpy as np
import pytest

from geosky import spec as spec_mod
from geosky.people import cast, model

needs_body = pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body model is not here: geosky people fetch")


class Hill:
    """A slope with a pond, as a terrain's sampler."""

    def __init__(self, a=0.15, b=-0.2):
        self.a, self.b = a, b

    def height_at(self, x, y):
        return 3.0 + self.a * np.asarray(x, float) + self.b * np.asarray(y, float)

    def slope_at(self, x, y):
        return np.where(np.asarray(x) > 30, 45.0, np.degrees(np.arctan(np.hypot(self.a, self.b))))

    def under_water(self, x, y):
        return np.hypot(np.asarray(x) + 10, y) < 4


def test_spec_takes_people_and_says_what_it_does_not_know():
    out = spec_mod.normalize({"people": [{"look": "woman", "poes": "walk", "variety": 3}, {"count": 4}, "man"]})
    assert [e.get("look") for e in out["people"]] == ["woman", None, "man"] and out["people"][0]["variety"] == 1.2
    assert any("poes" in n for n in out["notes"]) and any("variety" in n for n in out["notes"])
    assert spec_mod.normalize({"trees": "english_oak"})["people"] == []
    for wrong in ({"pose": "fly"}, {"look": "robot"}, {"path": [[0, 0]]}, {"detail": 7}):
        with pytest.raises(ValueError):
            spec_mod.normalize({"people": [wrong]})


def test_nobody_stands_in_anything_or_in_anyone():
    notes = []
    given = cast.entries([{"count": 60, "area": {"center": [0, 0], "radius": 18}, "spacing": 1.4}], notes)
    trunks, branch = [(3.0, 3.0, 0.8), (-2.0, 6.0, 0.5)], [(6.0, -5.0, 5.2, 0.1)]                       # the branch hangs 0.8 m over the slope
    hill = Hill()
    branch = [(6.0, -5.0, float(hill.height_at(6.0, -5.0)) + 0.8, 0.1)]
    people = cast.draw(given, 1, cast.Site(hill, trunks, [(8.0, 8.0, 1.5)], branch), notes)
    at = np.array([p.position for p in people])
    assert len(people) == 60 and not notes
    for x, y, r in [*trunks, (8.0, 8.0, 1.5), (-10, 0, 3.99)]:
        assert np.hypot(at[:, 0] - x, at[:, 1] - y).min() > r
    assert np.hypot(at[:, 0] - 6, at[:, 1] + 5).min() > 0.2
    apart = np.linalg.norm(at[:, None] - at[None], axis=2) + 9 * np.eye(60)
    assert apart.min() > 0.6 and np.quantile(apart.min(1), 0.7) > 0.9                                  # friends stand closer than strangers
    again = cast.draw(given, 1, cast.Site(hill, trunks, [(8.0, 8.0, 1.5)], branch), [])
    assert [p.position for p in again] == [p.position for p in people]


def test_a_group_that_does_not_fit_says_so_and_one_person_is_moved_aside():
    notes = []
    given = cast.entries([{"position": [0.1, 0]}, {"count": 50, "area": {"center": [20, 0], "radius": 3}, "spacing": 3}], notes)
    people = cast.draw(given, 1, cast.Site(None, [(0, 0, 0.7)]), notes)
    assert np.hypot(*people[0].position) > 1.0 and len(people) < 20 and len(notes) == 2


def test_people_of_a_group_differ_and_no_suit_looks_like_skin():
    people = cast.draw(cast.entries([{"count": 80}], []), 2, cast.Site(), [])
    assert len({p.seed for p in people}) == 80 and len({p.pose for p in people}) >= 4 and {p.look for p in people} == {"woman", "man"}
    skin = np.array([p.skin["melanin"] for p in people])
    assert skin.min() < 0.2 and skin.max() > 0.6
    suits = np.array([p.suit for p in people])
    assert suits.max() < 0.3 and len(np.unique(suits.round(3), axis=0)) > 40
    assert (suits[:, 0] / suits[:, 2]).max() < 3.2                                                     # skin is far redder than it is blue, and lighter
    json.dumps([p.suit for p in people])


def test_who_somebody_is_does_not_depend_on_where_they_are_or_what_they_do(monkeypatch):
    given = cast.entries([{"count": 5}], [])
    monkeypatch.setattr(cast, "draw_who", lambda entry, seeds, group: [dict(look="man", variety=0.0, traits={}, age=40, skin={"melanin": 0.5}, hair={}, eyes={}, identity=[seed]) for seed in seeds])
    swapped = cast.draw(given, 2, cast.Site(), [])
    monkeypatch.undo()
    plain = cast.draw(given, 2, cast.Site(), [])
    assert [(p.position, p.pose, p.suit) for p in swapped] == [(p.position, p.pose, p.suit) for p in plain]
    assert all(p.look == "man" and p.identity == [p.seed] for p in swapped)


def test_without_population_a_mix_only_makes_a_note(monkeypatch):
    monkeypatch.setattr(cast, "_population", lambda: None)
    notes = []
    given = cast.entries([{"count": 12, "who": {"sex": {"woman": 1}}}], notes)
    assert len(notes) == 1 and "population" in notes[0]
    assert len(cast.draw(given, 1, cast.Site(), notes)) == 12


def test_a_mix_of_people_is_drawn_and_what_is_given_wins():
    pytest.importorskip("geosky.people.population")
    draw = lambda entry: cast.draw(cast.entries([entry], []), 1, cast.Site(), [])
    people = draw({"count": 20, "who": {"sex": {"woman": 3, "man": 1}, "age": [30, 60]}})
    assert sum(p.look == "woman" for p in people) in (14, 15, 16) and all(30 <= p.age <= 60 for p in people)
    assert all(hasattr(p.identity, "settings") for p in people)
    given = draw({"count": 10, "who": "large_city", "look": "man", "skin": 0.5, "hair": {"style": "crop"}, "age": 44})
    assert all(p.look == "man" and p.skin["melanin"] == pytest.approx(0.5) and p.hair["style"] == "crop" and p.age == 44 for p in given)
    alone = draw({"who": {"age": "old"}, "seed": 3})[0]
    assert alone.age >= 60 and alone.look in cast.LOOKS and draw({"look": "woman", "seed": 3})[0].identity is None


def test_walkers_follow_their_path():
    people = cast.draw(cast.entries([{"count": 20, "path": [[0, 0], [40, 0], [40, 40]], "path_width": 2}], []), 1, cast.Site(), [])
    for p in people:
        x, y = p.position
        assert p.pose == "walk" and (abs(y) < 2 or abs(x - 40) < 2)
        along = min(abs((p.facing - b + 180) % 360 - 180) for b in ((90, 270) if abs(y) < 2 and x < 38 else (0, 90, 180, 270)))
        assert along < 25


def test_level_follows_the_camera_that_needs_most():
    view = cast.View.looking("main", (0, -10, 1.6), (0, 0, 1.6), 50, (1600, 1000))
    near, far, behind = view.pixels_tall((0, 0, 0)), view.pixels_tall((0, 90, 0)), view.pixels_tall((0, -30, 0))
    assert near == pytest.approx(1.7 * 1600 * 50 / 36 / 10, rel=0.05) and behind == 0
    assert cast.level_for(near) == "full" and cast.level_for(far) in (3, 4) and cast.level_for(behind) == 4 and cast.level_for(near, 2) == 2
    assert view.pixels_tall((20, 0, 0)) == 0                                                           # beside the picture
    levels = [cast.level_for(t) for t in (400, 200, 100, 40, 10)]
    assert levels == ["full", 1, 2, 3, 4]
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert view.pixels_tall((*view.ground(rng, 5, 80), 0)) > 0


def test_a_seat_is_found_on_the_edge_of_a_rock():
    rock = lambda x, y: 0.46 * float(max(abs(x), abs(y)) < 0.6)
    x, y, facing, height = cast.seat_on(rock, lambda x, y: 0.0, (-0.6, -0.6), (0.6, 0.6), 180.0)
    assert height == pytest.approx(0.46) and -0.6 < y < -0.2 and abs(facing - 180) <= 25
    assert cast.seat_on(lambda x, y: 0.1, lambda x, y: 0.0, (-0.6, -0.6), (0.6, 0.6)) is None


@pytest.fixture(scope="module")
def body():
    if not os.path.exists(model.model_path()):
        pytest.skip("the body model is not here: geosky people fetch")
    from geosky.people import lod, poses, traits
    from geosky.people.model import Model
    m = Model()
    small = lod.LodModel(level=3, carriers=True)
    return poses, m, poses.Body(m).hands(), [poses.Body(small, traits.design(m, traits.LOOKS[look], seed=seed, variety=0.6), [str(n) for n in m.joint_names])
                                             for look, seed in (("woman", 21), ("man", 34))]


@needs_body
def test_every_pose_has_its_feet_on_a_slope(body):
    poses, _, fingers, bodies = body
    ground = lambda x, y: 0.15 * np.asarray(x) - 0.2 * np.asarray(y)
    for name in poses.POSES:
        for one in bodies:
            turns, shift = poses.solve(one, name, seed=4, ground=ground, fingers=fingers, seat=0.45 if name == "sit" else None, rounds=2)
            v, _ = one(turns, shift)
            gaps = []
            for s in ("left", "right"):
                foot = v[one.part(f"{s}_foot", f"{s}_toe_base")]
                gaps.append(float((foot[:, 2] - ground(foot[:, 0], foot[:, 1])).min()))
            assert min(gaps) > -0.004 and min(gaps) < 0.004, (name, gaps)
            assert np.isfinite(turns).all()


@needs_body
def test_arms_swing_against_the_legs(body):
    poses, _, fingers, bodies = body
    one = bodies[0]
    turns, shift = poses.solve(one, "walk", seed=1, fingers=fingers, moment=0, vary=0.0)
    _, joints = one(turns, shift)
    y = lambda n: joints[one.J[n]][1]
    legs, arms = y("left_foot") - y("right_foot"), y("left_hand") - y("right_hand")
    assert abs(legs) > 0.35 and legs * arms < 0


@needs_body
def test_two_people_never_stand_quite_alike(body):
    poses, _, fingers, bodies = body
    a, b = [poses.solve(bodies[0], "stand", seed=s, fingers=fingers)[0] for s in (1, 2)]
    assert np.abs(a - b).max() > 0.03


def test_there_is_a_shell_for_every_haircut():
    from geosky.people import hair, hair_shell
    with np.load(hair_shell.FILE) as kept:
        missing = [key for key in hair_shell.keys() if f"{key}/v" not in kept]
        assert not missing, "run tools/hair_shells.py"
        for key in hair_shell.keys():
            v, faces = kept[f"{key}/v"] / 1e4, kept[f"{key}/faces"]
            assert faces.max() < len(v) and 100 < len(v) < 500 and 1.2 < v[:, 2].max() < 2.0
    assert hair_shell.key_of(hair.HairParams.from_dict({"style": "crop", "length": 30, "bald": 0.7})) == "crop_32_0.8"
    assert all(hair_shell.key_of(hair.HairParams.from_dict({"style": k.split("_")[0]})) in hair_shell.keys() for k in hair_shell.keys())


def test_sculpted_people_come_through_a_scene():
    notes = []
    given = cast.entries([{"look": "man", "sculpt": {"lean": 0.7}}, {"count": 3, "sculpt": {"lean": -0.5}}], notes)
    people = cast.draw(given, 1, cast.Site(), notes)
    assert not notes and [p.sculpt["lean"] for p in people] == [0.7, -0.5, -0.5, -0.5]


@needs_body
def test_the_chin_is_lowered_by_as_much_as_asked_and_a_little_differently_for_each(body):
    from geosky.people import hand_pose
    poses, _, fingers, bodies = body
    one = bodies[0]

    def chin(name="stand", **more):
        turns, shift = poses.solve(one, name, seed=more.pop("seed", 3), fingers=fingers, **more)
        v, joints = one(turns, shift)
        head = one.part("head")
        face, back = one.rest[head][:, 1].argmin(), one.rest[head][:, 1].argmax()
        way = v[head][face] - v[head][back]
        return np.degrees(np.arctan2(-way[2], -way[1]))
    for name in ("stand", "walk"):
        zero = chin(name, vary=0.0, nod=0.0)
        assert chin(name, vary=0.0) - zero == pytest.approx(hand_pose.NOD, abs=0.6)
        assert chin(name, vary=0.0, look=(0.0, -9.0, 1.6)) > chin(name, vary=0.0, look=(0.0, -9.0, 1.6), nod=0.0) + 4.0
    lower = [chin(seed=s) - chin(seed=s, nod=0.0) for s in range(1, 9)]
    assert min(lower) > hand_pose.NOD - poses.NOD_VARIES - 0.6 and max(lower) < hand_pose.NOD + poses.NOD_VARIES + 0.6 and np.std(lower) > 0.4
    assert np.allclose(poses.solve(one, "sit", seed=3, seat=0.45, fingers=fingers)[0], poses.solve(one, "sit", seed=3, seat=0.45, fingers=fingers, nod=0.0)[0])


def test_everybody_has_shoes_unless_told_otherwise():
    draw = lambda **entry: cast.draw(cast.entries([entry], []), 3, cast.Site(), [])
    plain = draw(count=40, area={"center": [0, 0], "radius": 30})
    models = [p.shoes["model"] for p in plain]
    assert {"sneaker", "leather"} == set(models) and models.count("sneaker") > models.count("leather")
    bare = draw(count=40, area={"center": [0, 0], "radius": 30}, shoes=False)
    assert not any(p.shoes for p in bare)
    assert [(p.position, p.suit, p.pose) for p in bare] == [(p.position, p.suit, p.pose) for p in plain]      # shoes change nothing else
    some = draw(count=30, area={"center": [0, 0], "radius": 30}, shoes=["leather", {"model": "sneaker", "color": [0.1, 0.1, 0.1]}])
    assert {str(p.shoes) for p in some} == {"leather", str({"model": "sneaker", "color": [0.1, 0.1, 0.1]})}
    with pytest.raises(ValueError):
        cast.entries([{"shoes": "clogs"}], [])


@needs_body
def test_shoes_far_off_are_the_shoes_near_by():
    from geosky.people import lod, poses, shoes, traits
    from geosky.people.dressing.geometry import Points
    from geosky.people.shoes_far import Far
    m = model.Model()
    names, segment = [str(n) for n in m.joint_names], np.asarray(m.control)[np.asarray(m.w_idx)[:, 0]]
    far, who = Far(m.template, m.template_joints, segment, m.J), traits.design(m, {**traits.LOOKS["man"], "height": 1.5}, seed=5)
    rest, joints = m.shape(who)[:2]
    params = shoes.ShoeParams(model="sneaker")
    for level in (1, 2, 3, 4):
        small = lod.LodModel(level=level, carriers=True)
        body = poses.Body(small, who, names)
        turns, shift = poses.solve(body, "stand", seed=3, rounds=2, soles_high=shoes.height(params))
        v = np.asarray(body(turns, shift)[0], float)
        p, t, tint, gone, tucked = far.pair(params, level, small.vertex_indices, body.rest, v)
        assert len(p) == len(tint) and t.max() == len(p) - 1 and len(gone) == len(tucked) > 0
        assert np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])).sum() > 0                    # facing out
        assert abs(p[:, 2].min()) < (0.008 if level == 4 else 0.003)                                           # on the ground; at level 4 6 mm are a tenth of a pixel
        if level in (1, 4):
            posed = m(who, None, turns, shift)[0]
            near = np.concatenate([one.v for one in shoes.make(shoes.Foot(rest, posed, joints, segment, m.J, "left"), params).values()])
            assert np.median(Points(near).query(p[:len(p) // 2])[0]) < 0.004


def test_people_in_a_scene_are_divided_evenly_and_within_the_limit():
    from geosky.people.lod import even_level
    long, seen = np.full(35000, 5.0), np.ones(35000, bool)
    assert even_level(long, seen, 1e9) == 2                                  # 5 pixels, 2.5, 1.25
    assert even_level(2 * long, seen, 1e9) == 3
    assert even_level(8 * long, seen, 3e6) == 3                              # finer would be 9 million quads
    assert even_level(0.1 * long, seen, 1e9) == 1                            # the cage itself is never shown
    assert even_level(8 * long, ~seen, 1e9) == 1                             # behind the camera


@needs_body
def test_forward_hand_passes_beside_its_own_thigh(body):
    poses, _, fingers, bodies = body
    for one, seed in zip(bodies, (11, 4)):
        for moment in range(6):
            turns, shift = poses.solve(one, "walk", seed=seed, moment=moment, fingers=fingers)
            _, joints = one(turns, shift)
            for side, sign in (("left", 1), ("right", -1)):
                wrist = joints[one.J[side + "_hand"]]
                hip = joints[one.J[side + "_leg"]]
                if wrist[1] > hip[1]:
                    continue
                tips = [joints[i] for n, i in one.J.items() if n.startswith(side + "_hand_") and n.endswith("_4")]
                assert sign * (wrist[0] - hip[0]) > 0.10
                assert min(sign * (tip[0] - hip[0]) for tip in tips) > 0.05
                assert hip[1] - wrist[1] < 0.27
