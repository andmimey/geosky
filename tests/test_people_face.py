"""Eyes, lips and hair on the body model: shapes only, no Blender needed."""

import os

import numpy as np
import pytest

from geosky.people import eyes, hair, model, surface

needs_body = pytest.mark.skipif(not os.path.exists(model.model_path()), reason="the body model is not here: geosky.people.fetch()")
CAMERA = (0.4, -1.8, 1.6)


# ---------------------------------------------------------------- without the body
def cube():
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    q = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    return v, q


def sheet(n=9):
    x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij")
    i = np.arange(n * n).reshape(n, n)
    return np.column_stack([x.ravel(), y.ravel(), np.zeros(n * n)]), np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)


def test_a_divided_cube_is_round_and_closed():
    v, q = cube()
    w, p, parent = surface.subdivide(v, q, 3)
    assert len(p) == 6 * 64 and len(w) == 386 and np.array_equal(np.bincount(parent), [64] * 6)
    r = np.linalg.norm(w, axis=1)
    assert r.max() / r.min() < 1.25
    assert abs(w.mean(0)).max() < 1e-12


def test_a_flat_sheet_stays_flat_and_keeps_its_border():
    v, q = sheet()
    w, _, _ = surface.subdivide(v, q, 2)
    assert abs(w[:, 2]).max() == 0
    inner = abs(v[:, :2]).max(1) < 1
    assert np.allclose(w[: len(v)][inner], v[inner])
    assert w[:, 0].max() <= 1 + 1e-12 and w[:, 0].max() > 0.99


def test_a_level_line_on_a_bowl_is_a_closed_circle():
    v, q = sheet(41)
    r = np.linalg.norm(v[:, :2], axis=1)
    lines = surface.level_lines(v, np.tile([0.0, 0, 1], (len(v), 1)), np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), r, 0.5)
    assert len(lines) == 1 and lines[0][2]
    assert np.allclose(np.linalg.norm(lines[0][0], axis=1), 0.5, atol=0.002)
    assert surface.level_lines(v, v, q[:, :3], r, 9.0) == []


def test_the_nearest_points_are_the_nearest():
    rng = np.random.default_rng(0)
    points, asked = rng.normal(size=(500, 3)) * [1, 1, 0.05], rng.normal(size=(200, 3)) * 2
    far, i = surface.Nearest(points)(asked, 3)
    all_far = np.sort(np.linalg.norm(asked[:, None] - points[None], axis=2), axis=1)[:, :3]
    assert np.allclose(far, all_far)
    assert np.allclose(np.linalg.norm(asked[:, None] - points[i], axis=2), far)
    close, _ = surface.Nearest(points)(asked, 1, within=0.1)
    inside = all_far[:, 0] < 0.1
    assert np.allclose(close[inside, 0], all_far[inside, 0]) and np.isinf(close[~inside, 0]).all()


def test_a_sphere_is_found_from_a_piece_of_it():
    rng = np.random.default_rng(1)
    p = surface.unit(rng.normal(size=(200, 3)) + [0, 0, 2]) * 0.0145 + [0.03, -0.1, 1.6]
    center, radius = surface.fit_sphere(p)
    assert np.allclose(center, [0.03, -0.1, 1.6], atol=1e-8) and abs(radius - 0.0145) < 1e-8


def fake_hair(name, n=4000):
    return hair.Strands(name, np.zeros((n, 4, 3)) + np.arange(n)[:, None, None], np.full(n, 4e-5), np.full(n, 0.5), np.ones(4))


def test_a_camera_that_moves_off_loses_hairs_but_never_swaps_them():
    before = None
    for d in np.geomspace(0.15, 30, 60):
        s = hair.thin([fake_hair("scalp")], d)[0]
        assert np.array_equal(s.points[:, 0, 0], np.arange(len(s)))                              # always the first ones
        assert abs(s.radius.sum() / (4000 * 4e-5) - 1) < 0.01                                    # and always as much hair to see
        assert before is None or 0.88 * before < len(s) <= before                                # no jump between near distances
        before = len(s)


def test_down_and_baby_hairs_are_gone_far_away():
    names = [s.name for s in hair.thin([fake_hair("scalp"), fake_hair("baby"), fake_hair("down")], 12.0)]
    assert names == ["scalp"]


def test_settings_explain_themselves_and_reject_unknown_names():
    for kind in (eyes.EyeParams, hair.HairParams):
        assert all(len(p["doc"]) > 15 for p in kind().describe())
        with pytest.raises(ValueError):
            kind.from_dict({"mullet": 1})
    with pytest.raises(ValueError):
        hair.HairParams.from_dict({"style": "mullet"})


# ---------------------------------------------------------------- with the body
@pytest.fixture(scope="module")
def body():
    return model.Model()


@pytest.fixture(scope="module", params=[0, 11])
def person(body, request):
    """The average person, and a random one."""
    identity = body.sample_identity(request.param) if request.param else None
    return surface.Figure.from_model(body, identity)


@pytest.fixture(scope="module")
def settled(person):
    return eyes.settle(person, look_at=CAMERA)


@pytest.fixture(scope="module")
def parts(settled):
    return eyes.parts(settled[0])


@needs_body
def test_the_lids_cover_the_iris_as_asked_on_anyone(person, settled):
    for asked in (None, eyes.EyeParams(upper_cover=2.6, lower_cover=0.0)):
        now = settled[0] if asked is None else eyes.settle(person, CAMERA, asked)[0]
        want = asked or eyes.EyeParams()
        for upper, lower in eyes.lid_cover(now).values():
            assert abs(upper - want.upper_cover) < 0.3 and abs(lower - want.lower_cover) < 0.3


@needs_body
def test_settling_moves_only_the_eyes_and_what_is_near_them(person, settled):
    moved = np.linalg.norm(settled[0].vertices - person.vertices, axis=1)
    centers = [g.center for g in eyes.globes(person).values()]
    near = np.min([np.linalg.norm(person.vertices - c, axis=1) for c in centers], axis=0) < 0.036
    assert moved[~near].max() == 0 and 0.0005 < moved.max() < 0.006


@needs_body
def test_both_eyes_look_at_the_point(settled):
    for globe in eyes.globes(settled[0]).values():
        assert globe.forward @ surface.unit(np.array(CAMERA) - globe.center) > 0.999


@needs_body
def test_the_eyes_do_not_roll_out_of_their_lids(person):
    now, turned = eyes.aim(person, look_at=(3, 0.5, 1.6))
    assert max(turned.values()) <= 22.01


@needs_body
def test_the_parts_are_thin_whole_and_on_the_eyes(settled, parts):
    centers = np.array([g.center for g in eyes.globes(settled[0]).values()])
    names = {s.name for s in parts.sheets}
    assert {"tears_left", "tears_right", "lid_edge_left", "caruncle_right", "plica_left", "lip_film"} <= names
    for s in parts.sheets:
        assert np.isfinite(s.vertices).all() and s.quads.min() == 0 and s.quads.max() == len(s.vertices) - 1
        assert all(len(v) == len(s.vertices) for v in s.values.values())
        if s.name != "lip_film":
            assert np.linalg.norm(s.vertices[:, None] - centers, axis=2).min(1).max() < 0.030


@needs_body
def test_the_lid_edge_is_a_narrow_band(parts):
    for s in parts.sheets:
        if s.material == "lid_edge":                                    # a wide one paints the lid red
            rows = s.vertices.reshape(8, -1, 3)
            red = s.values["film_t"].reshape(8, -1) < 0.9
            width = (np.linalg.norm(np.diff(rows, axis=0), axis=2) * red[:-1]).sum(0)
            assert width.max() < 0.0045


@needs_body
def test_lower_margin_fades_with_distance_along_the_skin(settled):
    person = eyes._lower_lids(settled[0])
    for globe in eyes.globes(person).values():
        opening = eyes._Opening(person, globe)
        film, _ = eyes._lid_edge(opening, full=True)
        middle = ~opening.upper & (abs(opening.flat[:, 0]) < .007)
        rows = film.vertices.reshape(8, -1, 3)[:, middle]
        fade = film.values["film_t"].reshape(8, -1)[:, middle]
        length = np.linalg.norm(np.diff(rows, axis=0), axis=2)
        share = np.clip((1 - fade[:-1]) / np.maximum(np.diff(fade, axis=0), 1e-9), 0, 1)
        assert 1.5 < np.median((length * share).sum(0)) / surface.MM < 2


@needs_body
def test_lashes_grow_out_of_the_lids(settled, parts):
    strands = {s.name: s for s in hair.grow(settled[0], parts.lids, hair.HairParams(density=0.2))}
    lashes = strands["lashes"]
    line = np.concatenate([lid.root for lid in parts.lids])
    assert surface.Nearest(line)(lashes.points[:, 0])[0].max() < 0.002
    forward = np.mean([g.forward for g in eyes.globes(settled[0]).values()], axis=0)
    assert ((lashes.points[:, -1] - lashes.points[:, 0]) @ forward > 0).mean() > 0.98
    length = np.linalg.norm(np.diff(lashes.points, axis=1), axis=2).sum(1)
    assert 0.0105 > length.max() > 0.007


@needs_body
@pytest.mark.parametrize("style", ["crop", "bob"])
def test_a_cut_fits_the_head(person, style):
    params = hair.HairParams(style=style, density=0.3)
    scalp = hair.grow(person, (), params)[0]
    root, crown = scalp.points[:, 0], person.vertices[person["skin"], 2].max()
    ears = person.vertices[person["ears"]]
    skin = np.flatnonzero(person["skin"])
    normal = surface.vertex_normals(person.vertices, person.quads[person.faces("skin")])[skin]
    assert np.isfinite(scalp.points).all()
    # hair down to the nape, none on the face, none left out at the crown
    behind = root[:, 1] > ears[:, 1].max() + 0.02
    assert ears[:, 2].min() - 0.045 < root[behind, 2].min() < ears[:, 2].min() + 0.005
    face = person.vertices[person["hockey_mask"] & ~person["forehead_region"]]
    assert surface.Nearest(face)(root)[0].min() > 0.0005
    top = person.vertices[skin][person.vertices[skin, 2] > crown - 0.03]
    assert surface.Nearest(root)(top)[0].max() < 0.006
    # none missing right above the ears, where the rim of the ear stands off the head
    ear = person["ears"][person.quads]
    joint = np.unique(person.quads[ear.any(1) & ~ear.all(1)])
    joint = joint[~person["ears"][joint]]
    above = person.vertices[joint][person.vertices[joint, 2] > np.percentile(person.vertices[joint, 2], 90)]
    assert surface.Nearest(root)(above)[0].max() < 0.007
    # the hair stays out of the head
    where = scalp.points[:3000, 4:].reshape(-1, 3)
    far, i = surface.Nearest(person.vertices[skin])(where, 1, within=0.02)
    i, near = i[:, 0], np.isfinite(far[:, 0])
    deep = ((where - person.vertices[skin][i]) * normal[i]).sum(1) < -0.002
    assert (deep & near).mean() < 0.02


@needs_body
def test_the_same_seed_gives_the_same_hair(person):
    params = hair.HairParams(density=0.2, seed=3)
    a, b = hair.grow(person, (), params)[0], hair.grow(person, (), params)[0]
    assert np.array_equal(a.points, b.points)
    assert len(a) != len(hair.grow(person, (), hair.HairParams(density=0.2, seed=4))[0])


@needs_body
def test_the_hair_turns_with_the_head(body):
    """The cut is made on the unposed head: a nod carries it along."""
    straight = surface.Figure.from_model(body)
    c, s = np.cos(0.5), np.sin(0.5)
    turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    turned = surface.Figure(straight.vertices @ turn, straight.rest, straight.quads, straight.groups)
    params = hair.HairParams(density=0.2)
    a, b = hair.grow(straight, (), params)[0], hair.grow(turned, (), params)[0]
    assert np.allclose(a.points @ turn, b.points, atol=1e-6)


@needs_body
@pytest.mark.parametrize("hood", [0.0, 1.9])
def test_the_lids_go_along_wherever_the_eyes_look(hood):
    """Beyond 12 degrees up the edge of the upper lid was taken for the lower one, and the eyes of hooded lids came out shut."""
    from geosky.people import traits
    body = model.Model()
    figure = surface.Figure.from_model(body, traits.design(body, {"lid_hood": hood}, seed=8, variety=0.5))
    between = np.mean([g.center for g in eyes.globes(figure).values()], axis=0)
    for aside, up in ((0, -20), (0, 15), (0, 20), (-20, 0), (18, 16)):
        at = between + 3 * np.array([np.tan(np.radians(aside)), -1.0, np.tan(np.radians(up))])
        now, found = eyes.settle(figure, at)
        for upper, lower in found["cover_mm"].values():
            assert abs(upper - 1.7) < 0.3 and abs(lower - 0.4) < 0.3, (aside, up)


@needs_body
def test_no_eye_comes_out_through_its_lid(body):
    """A cornea that turns under a lid lifts it. One woman in twelve had an iris in front of her upper lid when she looked aside."""
    for seed in (0, 11):
        figure = surface.Figure.from_model(body, body.sample_identity(seed) if seed else None)
        between = np.mean([g.center for g in eyes.globes(figure).values()], axis=0)
        rest = eyes._heights(figure)
        for aside in (-15, 15):
            now, _ = eyes.settle(figure, between + 3 * np.array([np.tan(np.radians(aside)), -1.0, 0.0]))
            for side, (near, height, _, globe) in eyes._heights(now).items():
                before = dict(zip(*rest[side][:2]))
                front = globe.local(now.vertices[near])[:, 2] > 0
                out = np.array([before.get(k, -1.0) for k in near]) > 0.0005
                assert height[out & front].min() > 0.0003, (seed, aside, side)


def globe_through_lids(person):
    """How many millimeters the clear shell stands in front of the outer skin of the lids, away from the corners."""
    worst = 0.0
    for globe in eyes.globes(person).values():
        points, normals, quads, skin, shell, _ = eyes._piece(person, globe, levels=2)
        own_shell = eyes._shell(points[np.unique(quads[shell])], globe)
        on = np.unique(quads[skin])
        reach, own = own_shell(points[on])
        q, high = globe.local(points[on]) / surface.MM, (own - reach) / surface.MM
        outer = (normals[on] * surface.unit(points[on] - globe.center)).sum(1) > 0.6
        lid = outer & (high > -2.5) & (abs(q[:, 1]) > 1) & (abs(q[:, 0]) < 8) & (q[:, 2] > 5)
        worst = max(worst, -high[lid].min())
    return worst


@needs_body
@pytest.mark.parametrize("seed", [31, 49])                        # the globe comes through the upper lids of one, the lower lids of the other
def test_no_globe_comes_through_a_lid(seed):
    m = model.Model()
    person = surface.Figure.from_model(m, m.sample_identity(seed, 1.0))
    assert globe_through_lids(person) > 0.3
    now, _ = eyes.settle(person, None, eyes.EyeParams())
    assert globe_through_lids(now) < 0.12


@needs_body
def test_the_brow_stays_when_the_lid_is_lifted(person):
    """It was turned along with the lid as far as 2.4 radii of the eye, and broke into a crease there: 2.5 mm at 2 radii."""
    between = np.mean([g.center for g in eyes.globes(person).values()], axis=0)
    now, _ = eyes.settle(person, between + [0.0, -1.26, 0.2])
    moved = np.linalg.norm(now.vertices - person.vertices, axis=1)
    for globe in eyes.globes(person).values():
        far = np.linalg.norm(person.vertices - globe.center, axis=1)
        assert moved[(far > 2.0 * globe.radius) & (far < 3.0 * globe.radius)].max() < 0.0001


# ---------------------------------------------------------------- lashes and the fold of the lid, close up
def along(lid, roots):
    """For each root of a lash the place on the line of its lid, in millimeters from the inner corner, and how far from the line it is."""
    way = np.concatenate([[0], np.linalg.norm(np.diff(lid.root, axis=0), axis=1).cumsum()]) * 1000
    far, i = surface.Nearest(lid.root)(roots)
    return way[i[:, 0]], far[:, 0], way[-1]


@needs_body
def test_lashes_run_from_the_inner_to_the_outer_corner_without_a_gap(settled, parts):
    """The inner half of the lower row was missing: it stood behind the rim of the lid and grew into the skin."""
    around = eyes.skin_around(settled[0])
    for lid in parts.lids:
        s = hair._lashes(np.random.default_rng(4), [lid], hair.HairParams(), around)
        points, normals = around[lid.side]
        tips = s.points[:, 4:].reshape(-1, 3)
        i = surface.Nearest(points)(tips)[1][:, 0]
        clear = (((tips - points[i]) * normals[i]).sum(1) > 0).reshape(len(s), -1).all(1)
        assert clear.mean() > 0.97                                       # what grows into the skin is not seen
        at, _, length = along(lid, s.points[clear, 0])
        at = np.sort(at)
        assert at[0] < 0.16 * length and at[-1] > 0.94 * length
        middle = at[(at > 0.12 * length)]
        assert np.diff(middle).max() < (1.0 if lid.upper else 1.6)
        assert (90 < len(s) < 210) if lid.upper else (65 < len(s) < 110)
        long = np.linalg.norm(np.diff(s.points, axis=1), axis=2).sum(1) * 1000
        share = along(lid, s.points[:, 0])[0] / length
        assert np.median(long[share > 0.6]) > 1.25 * np.median(long[share < 0.25])
        low, high = (6.2, 8.0) if lid.upper else (3.8, 6.0)
        assert low < np.median(long) < high


@needs_body
def test_some_lashes_turn_gray_and_the_rest_stay_as_they_are(parts):
    plain, gray = (hair._lashes(np.random.default_rng(4), parts.lids[:1], hair.HairParams(lash_gray=g)) for g in (0.0, 0.4))
    turned = gray.pigment != plain.pigment
    assert 0.25 < turned.mean() < 0.55 and gray.pigment[turned].max() < 0.02
    assert np.array_equal(gray.points, plain.points)


@needs_body
def test_lashes_do_not_go_through_the_eyeball(settled, parts):
    lashes = next(s for s in hair.grow(settled[0], parts.lids, hair.HairParams(density=0.1)) if s.name == "lashes").points
    for side, globe in eyes.globes(settled[0]).items():
        points, _, quads, _, shell, _ = eyes._piece(settled[0], globe)
        mine = lashes[np.linalg.norm(lashes[:, 0] - globe.center, axis=1) < 0.025][:, 1:].reshape(-1, 3)
        radius, own = eyes._shell(points[np.unique(quads[shell])], globe)(mine)
        assert (own - radius).min() > 0


@needs_body
def test_the_fold_of_the_lid_runs_beside_its_edge(person):
    """It was a half circle 5 to 8 mm over the lid and looked like a second lid. A fold lies as far away as asked, nearer at the inner corner."""
    for high in (2.0, 3.2, 5.0):
        now = eyes.settle(person, CAMERA, eyes.EyeParams(fold_height=high))[0]
        for side, globe in eyes.globes(now).items():
            p = globe.local(now.vertices.astype(float))
            edge = eyes._upper_edge(now, globe)
            points, _, _, _, _, mark = eyes._piece(now, globe)
            q = globe.local(points)
            on = (np.abs(mark) < 0.00015) & (q[:, 2] > 0) & (q[:, 1] > -0.004)
            u, line, slope = edge(q[on, 0])
            gap = (q[on, 1] - line) / np.sqrt(1 + slope ** 2) * 1000
            inner, middle, outer = (np.median(gap[(u > a) & (u < b)]) for a, b in ((0.05, 0.2), (0.4, 0.65), (0.75, 0.95)))
            assert abs(middle - high) < 0.9, (side, high, middle)
            assert inner < 0.85 * middle and abs(outer - middle) < 1.4
        deep = now.marks["lid_fold"][:, 1]
        assert deep.max() <= 1.0 and deep.min() == 0


@needs_body
def test_brow_hairs_stand_evenly(person):
    """By chance alone they stood in tufts with bare skin between."""
    roots = hair._brows(np.random.default_rng(2), hair._Skin(person), hair.HairParams()).points[:, 0]
    for sign in (1, -1):
        one = roots[roots[:, 0] * sign > 0]
        near = np.sort(np.linalg.norm(one[:, None] - one[None], axis=2), 1)[:, 1] * 1000
        assert np.percentile(near, 5) > 0.3                              # 0.1 for places drawn at random
        assert 350 < len(one) < 900


@needs_body
def test_drawn_lashes_leave_the_rim_before_curling(settled):
    person = settled[0]
    around = eyes.skin_around(person)
    for lid in eyes.parts(person, eyes.EyeParams(seed=1)).lids:
        for pigment in (.2, .92):
            lashes = hair._lashes(np.random.default_rng(3), [lid], hair.HairParams(pigment=pigment), around)
            assert lashes.pigment.min() > max(.75, pigment)
            start = lashes.points[:, 2] - lashes.points[:, 0]
            assert np.mean((start @ lid.forward > 0) & (start @ lid.up < 0)) > .9
            if lid.upper:
                assert np.median((lashes.points[:, -1] - lashes.points[:, -3]) @ lid.up) > .0005
