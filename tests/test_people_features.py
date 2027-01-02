"""Seeded details are fitted to the head before it moves."""
import os

import numpy as np
import pytest

from geosky.people import age, cast, features, model, population, surface, traits


def test_iris_color_and_rings_are_personal():
    pale, dark = [[features.eyes(i, skin) for i in range(120)] for skin in (.12, .68)]
    assert len({features.rings(e["seed"]) for e in pale}) == len(pale)
    assert np.std([e["iris_depth"] for e in pale]) > .09
    blue = lambda group: sum(e["iris"][2] > e["iris"][0] for e in group)
    assert 0 < blue(dark) < blue(pale) < len(pale)
    iris = [.11, .07, .05]
    for who in (None, "world"):
        entry = {"who": who, "eyes": {"iris": iris}}
        assert cast.draw_who(entry, [3], False)[0]["eyes"]["iris"] == iris


@pytest.mark.parametrize("who", [None, "world"])
def test_age_moves_each_persons_own_lids(who):
    def draw(age, **eyes):
        entry = dict(look="woman", who=who, age=age, eyes=eyes)
        return cast.draw_who(entry, [3], False)[0]["eyes"]

    young, old = draw(25), draw(85)
    assert old["seed"] == young["seed"] and old["iris_depth"] == young["iris_depth"]
    aged = age.settings(85, "woman", seed=3)["eyes"]                     # what age asks of an average lid: cover 1.7, crease at 3.2, lower lid at 0.4
    assert old["upper_cover"] == pytest.approx(young["upper_cover"] + aged["upper_cover"] - 1.7)
    assert old["lower_cover"] == pytest.approx(young.get("lower_cover", .4) + aged["lower_cover"] - .4)
    assert old["fold_height"] == pytest.approx(max(1.2, young["fold_height"] + aged["fold_height"] - 3.2))
    assert old["fold"] == pytest.approx(aged["fold"] * young["fold"])
    assert old["dullness"] == 1
    given = dict(fold=0., upper_cover=1.5, lower_cover=.2, fold_height=3., iris_depth=.3, dullness=0.)
    assert given.items() <= draw(85, **given).items()


def test_cut_and_pigment_leave_the_iris_alone():
    for look in ("man", "woman"):
        seeds = [2, 7, 10]
        a, b = [cast.draw_who({"look": look, "hair": hair}, seeds, False)
                for hair in ({"style": "buzz", "pigment": .2}, {"style": "long", "pigment": .9})]
        assert [p["eyes"]["iris"] for p in a] == [p["eyes"]["iris"] for p in b]


def test_population_draws_only_the_new_shapes():
    who = population.draw(None, seed=3)
    face = who.features()
    assert face == who.features()
    assert face.profile and face.lobe and face.peak and face.corners
    assert all(p["value"] == 0 for p in face.describe() if p["group"] == "size")


@pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body is not fetched")
def test_new_shapes_stay_on_the_head_and_give_features_room():
    m = model.Model()
    marks = traits.landmarks(m)
    names = ["eye_distance", "eye_width", "nose_bend", "lip_height", "philtrum_length", "cheek_width"]
    for look in traits.LOOKS:
        samples = []
        for seed in range(24):
            plain = surface.Figure.from_model(m, traits.design(m, look, seed))
            face = features.shape(m, plain, features.draw(traits.face_seed(look, seed)))
            below = m.template[:, 2] < m.template[face["pupils"], 2].mean() - .14
            assert np.array_equal(plain.rest[below], face.rest[below])
            samples.append([sum(s * face.rest[r, a].mean() for r, a, s in marks[k]) for k in names])
        spread = np.std(samples, axis=0) * 1000
        assert np.all(spread > [1.8, 1.4, 1., 2., 1.2, 5.]), spread
        assert np.all(spread < [4., 3.5, 2.6, 4., 3., 8.]), spread


def test_the_two_looks_draw_different_faces():
    woman, man = [cast.draw_who({"look": look}, [11], False)[0] for look in ("woman", "man")]
    assert woman["eyes"]["iris"] != man["eyes"]["iris"]
    assert woman["details"]["stand"] != man["details"]["stand"]


def ear_faults(model, person):
    return mesh_faults(model, person, person.quads[person["ears"][person.quads].any(1)])


def mesh_faults(model, person, q):
    """Count reversed triangles and crossings among the given quads."""
    triangles = q[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    points = person.vertices[triangles]

    def normals(p):
        return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])

    flipped = (normals(points) * normals(model.template[triangles])).sum(1) <= 0
    # Sweep from bottom to top. Only test pairs with overlapping boxes and no common vertex.
    low, high = points.min(1), points.max(1)
    order = low[:, 2].argsort()
    z = low[order, 2]
    start = np.arange(len(z)) + 1
    count = np.searchsorted(z, high[order, 2], side="right") - start
    i = np.repeat(order, count)
    offset = np.arange(len(i)) - np.repeat(count.cumsum() - count, count)
    j = order[np.repeat(start, count) + offset]
    near = ((low[i] <= high[j]) & (low[j] <= high[i])).all(1)
    i, j = i[near], j[near]
    apart = ~(triangles[i, :, None] == triangles[j, None, :]).any((1, 2))
    a, b = points[i[apart]], points[j[apart]]

    # A gap along either normal or the cross of two edges separates the triangles.
    def gap(axis):
        left = (axis[:, None] * a).sum(2)
        right = (axis[:, None] * b).sum(2)
        return (left.max(1) < right.min(1)) | (right.max(1) < left.min(1))

    clear = gap(normals(a)) | gap(normals(b))
    for u in (a - np.roll(a, 1, axis=1)).transpose(1, 0, 2):
        for v in (b - np.roll(b, 1, axis=1)).transpose(1, 0, 2):
            clear |= gap(np.cross(u, v))
    return int(flipped.sum()), int((~clear).sum())


def check_mouth_and_nose(m, person):
    # The two lips meet at rest, but neither should fold through itself.
    for part in ("upper_lip", "lower_lip", "nose_region"):
        assert mesh_faults(m, person, person.quads[person.faces(part)]) == (0, 0), part


@pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body is not fetched")
def test_population_mouth_corners():
    from geosky.people import expression

    m = model.Model()
    for origin in ("east_asian", "south_asian", "east_african"):
        mix = dict(sex="woman", age=25, ancestry=origin)
        who = population.draw_group(m, mix, 3, 17)[0]
        plain = surface.Figure.from_model(m, who.identity)
        check_mouth_and_nose(m, features.shape(m, plain, who.features()))

    # Mouth width also places the crease beside the nose in an older face.
    who = population.draw(m, dict(sex="woman", age=60, ancestry="east_asian"), 430)
    plain = surface.Figure.from_model(m, age.older(m, who.identity, who.age))
    head = features.shape(m, plain, who.features())
    head = age.sag(head, who.age, seed=who.skin["seed"], look=who.look)
    check_mouth_and_nose(m, head)
    settled = expression.settle_teeth(head, who.skin["seed"])
    mouth = expression._Mouth(settled, settled.vertices)
    # Allow for the cheek dipping between lining vertices below the corner.
    assert mouth.out(settled.vertices[mouth.lining])[0].max() < -surface.MM


def scores(m, person, cover):
    """Distances in mm on a settled head looking straight ahead."""
    from test_people_face import globe_through_lids

    v = person.vertices / surface.MM
    ref = (m.template - m.template[person["pupils"]].mean(0)) / surface.MM
    rims, nostrils = [], []
    for sign in (-1, 1):
        ear = v[person["ears"] & (sign * v[:, 0] > 0)]
        down = ear[:, 2].max() - ear[:, 2]
        width = sign * ear[:, 0]
        rims.append(width[down < 5].max() - width[(down >= 13) & (down < 20)].max())

        # Across the inlet, from septum to wing, and along it from front to back.
        def at(x, y, z):
            return v[np.linalg.norm(ref - [sign * x, y, z], axis=1).argmin()]

        nostrils.extend([sign * (at(11, -23, -42)[0] - at(4, -23, -43)[0]),
                         at(8, -18, -44)[1] - at(7, -27, -42)[1]])

    upper, lower = np.asarray(cover).T
    flipped, crossings = ear_faults(m, person)
    return dict(flipped=flipped, crossings=crossings, upper=upper.min(), most=upper.max(), lower=lower.min(), point=max(rims),
                globe=globe_through_lids(person), seam=seam(person), inlet=min(nostrils))


def seam(person):
    v = person.vertices / surface.MM
    # The two rows just behind the red of the lips.
    lips = []
    for name in ("upper_lip", "lower_lip"):
        touching = person.quads[person[name][person.quads].any(1)]
        row = v[person["mouth_sock"] & np.isin(np.arange(len(v)), touching)]
        row = row[row[:, 0].argsort()]
        lips.append(np.interp(np.linspace(-14, 14, 29), row[:, 0], row[:, 2]))
    return min(lips[0] - lips[1])


def faults(row):
    """A little white below is allowed. The upper lid should cover 1 to 2 mm."""
    limits = dict(flipped=(None, 0), crossings=(None, 0), upper=(1, None), most=(None, 2), lower=(-.35, None), point=(None, 2),
                  globe=(None, .12), seam=(0, None), inlet=(3, None))
    return [name for name, (low, high) in limits.items()
            if (low is not None and row[name] < low) or (high is not None and row[name] > high)]


@pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body is not fetched")
@pytest.mark.parametrize("look,seed", [("woman", 0), ("woman", 7), ("woman", 9), ("woman", 11), ("man", 2), ("man", 7), ("man", 10), ("man", 11)])
def test_resting_face(look, seed):
    from geosky.people import ears, eyes, sculpt

    m = model.Model()
    identity = traits.design(m, look, seed)
    plain = surface.Figure.from_model(m, identity)
    draw = traits.face_seed(look, seed)
    details = features.draw(draw)
    bones = sculpt.defaults(m, identity, look, seed, 25, None, {}, {}, {})[0]
    head = ears.fold(sculpt.shape(m, features.shape(m, plain, details, bones), bones), details)
    params = eyes.EyeParams.from_dict(features.eyes(draw, .2))
    if look == "man" and seed in (2, 10):
        assert params.fold_height > 1.9
    if look == "man" and seed == 2:
        marks = traits.landmarks(m)

        def distance(name):
            return sum(s * head.vertices[r, a].mean() for r, a, s in marks[name]) / surface.MM

        assert distance("philtrum_length") > 13.5
        assert distance("jaw_width") < 120.5
        assert distance("cheek_width") < 152
    person, report = eyes.settle(head, params=params)
    check_mouth_and_nose(m, person)
    row = scores(m, person, list(report["cover_mm"].values()))
    assert not faults(row), row
    if look == "woman" and seed == 7:
        assert row["upper"] > 1.85 and row["lower"] > 1
    if seed == 9:
        assert row["seam"] < 1.5


def test_given_shapes_replace_the_matching_draws():
    from geosky.people import sculpt

    for who in (None, "world"):
        entry = {"look": "man", "who": who, "sculpt": {"nose_bump": 0, "lid_hood": 1},
                 "traits": {"mouth_tilt": 0.2}, "eyes": {"fold": .5}}
        person = cast.draw_who(entry, [7], False)[0]
        assert person["eyes"]["fold_height"] == sculpt.eyes(entry["sculpt"])["fold_height"]
        assert person["eyes"]["fold"] == .5
        assert all(person["details"][name] == 0 for name in ("profile", "hood", "corners"))
        assert person["details"]["lobe"] != 0


@pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body is not fetched")
def test_thinner_lips_keep_their_order_with_age():
    from geosky.people import age, sculpt

    m = model.Model()
    for seed in (1, 7):
        identity = traits.design(m, "woman", seed)
        for years in (60, 80):
            plain = surface.Figure.from_model(m, age.older(m, identity, years))
            bones = sculpt.defaults(m, identity, "woman", seed, years, None, {}, {}, {})[0]
            head = sculpt.shape(m, features.shape(m, plain, features.draw(seed)), bones)
            assert seam(age.sag(head, years)) > 0


@pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body is not fetched")
def test_age_keeps_the_ear_wall_and_the_blink_closed():
    from geosky.people import age, ears, expression, eyes, sculpt
    from test_people_motion import in_sight

    m = model.Model()
    identity = traits.design(m, "man", 2)
    seed = traits.face_seed("man", 2)
    details = features.draw(seed)

    def head_at(years):
        plain = surface.Figure.from_model(m, age.older(m, identity, years))
        bones = sculpt.defaults(m, identity, "man", 2, years, None, {}, {}, {})[0]
        head = sculpt.shape(m, features.shape(m, plain, details, bones), bones)
        return ears.fold(age.sag(head, years), details)

    assert ear_faults(m, head_at(85)) == (0, 0)
    # At 65 one eye used to show through a full blink from below.
    head = head_at(65)
    params = age.aged_eyes(features.eyes(seed, .2), age.settings(65, "man", 2)["eyes"])
    settled, _ = eyes.settle(head, params=eyes.EyeParams.from_dict(params))
    face = expression.Face(m, expression.settle_teeth(settled, 2))
    shut = face({"blink": 1})
    for side in face.lids:
        assert in_sight(face, shut, side, 25) == 0
        assert in_sight(face, shut, side, -25) == 0


def test_fold_and_opening_vary_together_without_fixing_either():
    for group in ([features.eyes(i, .2) for i in range(96)],
                  [population.draw(None, {"age": 25}, i).eyes for i in range(96)]):
        assert any(e["fold"] == 0 for e in group)
        assert any(e["taper"] > .6 and e["fold"] > .5 for e in group)
        assert np.std([e["fold_height"] for e in group]) > .85
        assert np.std([e["upper_cover"] + e["lower_cover"] for e in group]) > .48
        assert min(e["upper_cover"] for e in group) > 1
