"""Who a person is, drawn from weights. No Blender needed; what asks the body model is skipped until it is fetched."""

import dataclasses
import os
from collections import Counter

import numpy as np
import pytest

from geosky.people import age, hair, model, population, tape, traits

needs_body = pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body is not fetched")
draw, group = population.draw, population.draw_group


@pytest.fixture(scope="module")
def body():
    return model.Model()


def mean(people, name):
    return np.mean([p.measures[name] for p in people])


def test_every_name_and_preset_draws_somebody():
    for mix in [None, *population.PRESETS, *({"ancestry": a} for a in [*population.GROUPS, *population.BLENDS]), *({"build": b} for b in population.BUILDS),
                *({"sex": s} for s in population.SEXES), *({"age": a} for a in population.AGES), *({"skin": s} for s in population.SKINS)]:
        for who in group(None, mix, 3, 1):
            assert abs(sum(who.ancestry.values()) - 1) < 1e-9 and age.YOUNGEST <= who.age <= age.OLDEST and who.note
            hair.HairParams.from_dict(who.hair)
            assert not hair.HairParams.from_dict(who.hair).notes


def test_unknown_names_and_children_are_refused():
    for mix, word in (({"sex": "x"}, "woman"), ({"ancestry": {"martian": 1}}, "east_asian"), ({"age": [10, 30]}, "adults"), ({"age": 12}, "adults"), ({"ages": 30}, "ancestry"),
                      ({"sex": 1.2}, "0"), ({"ancestry": {"east_asian": 0}}, "above 0"), ({"bias": 3}, "1.5"), ("atlantis", "world")):
        with pytest.raises(ValueError, match=word):
            draw(None, mix)


def test_a_group_has_the_shares_that_were_asked():
    people = group(None, {"sex": {"woman": 1, "man": 1}, "ancestry": {"east_asian": 2, "west_african": 1}, "mixed": 0, "age": [25, 60]}, 30, 4)
    assert Counter(p.sex for p in people) == {0.0: 15, 1.0: 15}
    first = Counter(next(iter(p.ancestry)) for p in people)
    assert first == {"east_asian": 20, "west_african": 10}
    assert Counter(p.sex for p in people if "west_african" in p.ancestry)[1.0] in (4, 5, 6)
    ages = np.sort([p.age for p in people])
    assert abs(ages - np.linspace(25.6, 59.4, 30)).max() < 2.5
    assert len({p.seed for p in people}) == 30 and len({tuple(map(str, p.hair.items())) for p in people}) == 30
    counts = {Counter(p.sex for p in group(None, {"sex": {"woman": 1, "man": 1}}, 30, s, chance=True))[1.0] for s in range(8)}
    assert len(counts) > 2


def test_ancestry_may_be_mixed():
    people = group(None, {"ancestry": {"east_asian": 1, "north_european": 1}, "mixed": 0.5}, 40, 2)
    both = [p for p in people if len(p.ancestry) == 2]
    assert len(both) == 20 and all(0.1 < v < 0.9 for p in both for v in p.ancestry.values())
    one = draw(None, {"ancestry": {"blend": {"east_asian": 1, "south_european": 3}}}, 5)
    assert one.ancestry == {"south_european": 0.75, "east_asian": 0.25}
    tone = lambda a: np.mean([p.skin["melanin"] for p in group(None, {"ancestry": a}, 200, 3)])
    pale, dark = tone("north_european"), tone("west_african")
    assert abs(tone({"blend": {"north_european": 1, "west_african": 1}}) - (pale + dark) / 2) < 0.03


def test_the_same_seed_is_the_same_person():
    a, b = draw(None, "large_city", 9), draw(None, "large_city", 9)
    assert a.to_dict() == b.to_dict() and draw(None, "large_city", 10).to_dict() != a.to_dict()


def test_what_is_given_is_kept():
    who = draw(None, {"sex": 0.5, "age": 61, "height": 1.8, "bmi": 22, "skin": 0.4, "hair": {"style": "bob", "gray": 0.0}, "eyes": {"pupil": 3.0}, "traits": {"jaw_width": 1}}, 3)
    assert (who.sex, who.age, who.skin["melanin"], who.hair["style"], who.hair["gray"], who.eyes["pupil"]) == (0.5, 61, 0.4, "bob", 0.0, 3.0)
    assert abs(who.height - 1.8) < 1e-9 and abs(who.weight - 22 * 1.8 ** 2) < 1e-6 and who.eyes["skin"] == 0.4
    assert {p.hair["style"] for p in group(None, {"hair": {"bob": 1, "crop": 1}}, 8, 1)} == {"bob", "crop"}


def test_groups_lean_and_overlap():
    women, men = (group(None, {"ancestry": "south_asian", "sex": s, "age": [25, 45]}, 600, 1) for s in ("woman", "man"))
    tall = [np.array([p.height for p in g]) for g in (women, men)]
    assert 0.10 < tall[1].mean() - tall[0].mean() < 0.14 and 0.05 < tall[0].std() < 0.075
    assert 0.01 < np.mean(tall[0] > np.median(tall[1])) < 0.10
    between = group(None, {"ancestry": "south_asian", "sex": "between", "age": [25, 45]}, 300, 1)
    assert mean(women, "shoulder_breadth") + 10 < mean(between, "shoulder_breadth") < mean(men, "shoulder_breadth") - 10
    slim, heavy = (mean(group(None, {"build": b, "age": 40}, 200, 1), "waist_girth") for b in ("slim", "heavy"))
    assert heavy - slim > 150


def test_without_bias_there_is_one_population():
    of = lambda a, bias: group(None, {"ancestry": a, "sex": "woman" if a == "east_asian" else "man", "age": 30, "bias": bias}, 800, 6)
    tone, tall = (lambda g: np.mean([p.skin["melanin"] for p in g])), (lambda g: np.mean([p.height for p in g]))
    a, b = of("east_asian", 0.0), of("west_african", 0.0)
    assert "East Asia" not in a[0].note
    assert abs(tone(a) - tone(b)) < 0.04 and abs(tall(a) - tall(b)) < 0.015
    assert np.std([p.skin["melanin"] for p in a]) > 0.15                       # and it is as varied as the world
    far = [tone(of("west_african", x)) - tone(of("east_asian", x)) for x in (0.5, 1.0, 1.4)]
    assert far[0] < far[1] < far[2]


def test_dark_goes_with_dark():
    people = group(None, {"ancestry": "north_european", "age": 30}, 1500, 3)
    r = np.corrcoef([p.skin["melanin"] for p in people], [p.hair["pigment"] for p in people])[0, 1]
    assert 0.2 < r < 0.5
    blue = [p.hair["pigment"] for p in people if p.eyes["iris"][2] > p.eyes["iris"][0]]
    assert np.mean(blue) < np.mean([p.hair["pigment"] for p in people]) - 0.02
    old, young = (np.mean([p.hair["gray"] for p in group(None, {"age": y}, 100, 3)]) for y in (75, 30))
    assert old > 0.6 and young < 0.05


def test_coils_are_never_drawn_as_long_straight_hair():
    there = hair.HairParams.__dataclass_fields__["style"].metadata["choices"]
    for who in group(None, {"ancestry": "west_african"}, 40, 2):
        assert who.texture < 0.6 or who.hair["style"] in ("coily", "buzz", "bun", "ponytail") or not {"coily", "buzz"} & set(there) and who.hair["length"] < 8


def test_skin_hair_and_eyes_fit_their_parameters():
    from geosky.people.eyes import EyeParams
    for who in group(None, None, 200, 8):
        assert not EyeParams.from_dict(who.eyes).notes and not hair.HairParams.from_dict(who.hair).notes
        assert 0 <= who.skin["melanin"] <= 1 and 0 <= who.skin["beard"] <= 1 and 16 < who.weight / who.height ** 2 < 46


def test_age_is_left_to_age_py():
    """The mix gives years and the gray that goes with them; the face is aged once, by person.build."""
    young, old = (draw(None, {"sex": "woman", "ancestry": "east_european", "age": y}, 7) for y in (25, 80))
    assert np.array_equal(young.face, old.face) and young._own == old._own
    assert old.skin["age"] == 0.8 and set(age.settings(80)["hair"]) <= set(old.hair)
    shift = age.settings(80)["hair"]["brow_lower"] + 1                     # on top of the person's own brows
    assert old.hair["brow_lower"] == pytest.approx(young.hair["brow_lower"] + shift) and "brow_inner" not in young.hair
    assert draw(None, {"sex": "woman", "age": 80, "hair": {"brow_inner": 0.9}}, 7).hair["brow_inner"] == 0.9


@needs_body
def test_the_body_has_the_measures(body):
    people = group(body, None, 60, 5)
    names = population.identity_of and body._population.names
    drawn = np.array([[p.measures[n] for n in names] for p in people]) - body._population.zero
    got = np.array([[tape.measure(body, p.identity)[n] for n in names] for p in people])
    got -= np.array([tape.measure(body, np.zeros(body.identity_dim))[n] for n in names])
    off = (got - drawn).std(0) / drawn.std(0)
    hands = np.array([n.startswith("hand") for n in names])                    # the body model hardly has their length and breadth apart
    assert off[~hands].max() < 0.15 and off[hands].max() < 0.75
    assert abs(got[:, 0] - drawn[:, 0]).max() < 20                              # stature, in millimeters


@needs_body
def test_nobody_is_out_of_reach_and_nobody_twice(body):
    people = group(body, None, 200, 6)
    names, how, _ = traits.directions(body)
    back = np.linalg.pinv(traits._to_identity(body, np.eye(body.identity_dim)))
    z = np.array([p.identity for p in people]) @ back @ how.T / np.linalg.norm(how, axis=1)
    assert (np.abs(z) > 3.5).mean() < 0.004 and np.abs(z).max() < 5
    assert np.abs(np.corrcoef(z[:40]) - np.eye(40)).max() < 0.97


@needs_body
def test_a_trait_asked_for_comes_out(body):
    who = draw(body, {"sex": "man", "traits": {"nose_bend": 1.5, "jaw_width": -1}}, 2)
    got = traits.measure(body, who.identity)
    assert abs(got["nose_bend"][1] - 1.5) < 0.02 and abs(got["jaw_width"][1] + 1) < 0.02
    later = draw(None, {"sex": "man", "traits": {"nose_bend": 1.5, "jaw_width": -1}}, 2)
    assert np.allclose(population.identity_of(body, later), who.identity)
    assert dataclasses.is_dataclass(who) and "identity" not in who.to_dict()


def test_slim_is_slim_whatever_is_common():
    """Against the people around them alone, slim women of heavy groups would weigh what is average elsewhere."""
    for ancestry in ("pacific_islander", "east_european", "east_asian"):
        for sex in ("woman", "man"):
            mass = np.array([p.weight / p.height ** 2 for p in group(None, {"build": "slim", "sex": sex, "ancestry": ancestry, "age": [20, 80]}, 200, 1)])
            assert 18.3 < np.median(mass) < 22.5 and np.mean(mass > 24.5) < 0.03
    for build in (None, "slim"):
        assert min(p.weight / p.height ** 2 for p in group(None, {"build": build, "age": [20, 80]} if build else None, 1500, 2)) > 16.99


@needs_body
def test_hips_are_those_of_people_of_that_height_and_weight(body):
    names, change, mean = tape.directions(body)
    for sex, breadth in (("woman", 321), ("man", 307)):                           # ANSUR II at a body mass index near 20 and 1.60 m or 1.72 m
        people = group(body, {"sex": sex, "height": 1.60 if sex == "woman" else 1.72, "bmi": 20}, 60, 1)
        drawn = mean + np.array([p.identity for p in people], float) @ change.T
        assert abs(drawn[:, names.index("hip_breadth")].mean() - breadth) < 25


@needs_body
def test_a_belly_comes_with_weight_and_years(body):
    names, change, mean = tape.directions(body)
    row = names.index("belly")
    belly = lambda **mix: np.mean([mean[row] + change[row] @ np.asarray(p.identity, float) for p in group(body, mix, 60, 1)])
    for sex in ("woman", "man"):
        assert belly(sex=sex, build="slim", age=30) < 12
        assert belly(sex=sex, build="heavy", age=30) > belly(sex=sex, build="slim", age=30) + 8
        assert belly(sex=sex, bmi=24, age=75) > belly(sex=sex, bmi=24, age=30) + 5


@needs_body
def test_origin_means_leave_room_for_size_and_for_the_person(body):
    """Pair the seeds so that the same personal draw cancels on the two sides. No meshes needed."""
    solver = population._Solver(body)
    names = population.tables().face_names

    def faces(origin, sex, **given):
        people = group(None, {"ancestry": origin, "sex": sex, "age": 25, **given}, 8, 7)
        return np.array([solver.face_rows @ solver(p) for p in people])

    for sex in ("woman", "man"):
        north = faces("north_european", sex)
        for name, data in population.GROUPS.items():
            diff = (faces(name, sex) - north).mean(0)
            for n, value in zip(names, diff):
                asked = data["face"][n]
                if asked and n != "jaw_width":
                    assert abs(value - asked) < 0.35, (sex, name, n, value)
            if name == "south_asian":                                      # gaps follow the smaller body
                assert diff[names.index("mouth_width")] < -0.5
                assert diff[names.index("jaw_width")] < -1
            if name == "east_asian":                                       # wider jaw, less than at equal size
                assert 1 < diff[names.index("jaw_width")] < data["face"]["jaw_width"]
        # At fixed BMI neither part can hit the lower cutoff on its own.
        both = faces({"blend": {"west_african": 1, "north_european": 1}}, sex, bmi=23)
        parts = [faces(n, sex, bmi=23) for n in ("north_european", "west_african")]
        assert np.allclose(both, np.mean(parts, axis=0), atol=1e-6)


def test_mens_lips_stay_close_to_their_skin():
    red = {sex: np.mean([draw(None, {"sex": sex, "age": 30}, seed).skin["lips"] for seed in range(24)]) for sex in ("woman", "man")}
    assert red["man"] < 0.62 and red["woman"] - red["man"] > 0.15
    assert draw(None, {"sex": "man", "age": 30, "skin": {"lips": 0.9}}, 3).skin["lips"] == 0.9
    # a young man drawn from a mix has as much color in them as a plain one of the same skin
    drawn = [draw(None, {"preset": "europe", "sex": "man", "age": 25}, seed).skin for seed in range(24)]
    plain = [age.defaults(25, "man", {"melanin": skin["melanin"]}, seed)["skin"]["lips"] for seed, skin in enumerate(drawn)]
    assert abs(np.mean([skin["lips"] for skin in drawn]) - np.mean(plain)) < 0.05
