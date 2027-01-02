"""Sewn clothes: drafting, measures, the wardrobe's key, and what happens without a solver. NumPy only; no solver is run.

Tests that need the body file are skipped until ``geosky people fetch`` has been run."""
import sys

import numpy as np
import pytest

_kept = {n: m for n, m in sys.modules.items() if n.split(".")[0] == "scipy"}
sys.modules.update({n: None for n in [*_kept, "scipy", "scipy.spatial"]})       # nothing here may lean on it
try:
    from geosky.people import dressing                                # noqa: E402
    from geosky.people.dressing import geometry, solver, wardrobe     # noqa: E402
    from geosky.people.dressing.timeline import timeline              # noqa: E402
finally:                                                              # and the tests that follow get it back
    for _name in ("scipy", "scipy.spatial"):
        sys.modules.pop(_name, None)
    sys.modules.update(_kept)


@pytest.fixture(autouse=True)
def nobody_solves(monkeypatch):
    monkeypatch.delenv(solver.VARIABLE, raising=False)
    monkeypatch.setattr(solver, "core", lambda: None)
    solver.use(None)
    yield
    solver.use(None)


@pytest.fixture(scope="module")
def people():
    from geosky.people import Model, traits
    try:
        m = Model()
    except Exception as exc:
        pytest.skip(f"no body file: {exc}")
    from geosky.people.dressing.body import Person
    return {look: Person(identity=traits.design(m, traits.LOOKS[look], seed=1, variety=0.6)) for look in ("woman", "man")}


@pytest.fixture(scope="module")
def drafts(people):
    from geosky.people.dressing.dress import cut
    return {k: cut(p, ("trousers", "tee"), 0.02) for k, p in people.items()}


def test_triangles_fill_the_square_and_no_point_lies_in_a_circle():
    p = np.random.default_rng(2).random((120, 2))
    t = geometry.delaunay(p)
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    area = 0.5 * ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    h = p[geometry.hull(p)]
    whole = 0.5 * (h[:, 0] * np.roll(h[:, 1], -1) - h[:, 1] * np.roll(h[:, 0], -1)).sum()
    assert (area > 0).all() and np.isclose(area.sum(), whole)
    d = 2 * ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    bb, cc = ((b - a) ** 2).sum(1), ((c - a) ** 2).sum(1)
    mid = a + np.c_[(c - a)[:, 1] * bb - (b - a)[:, 1] * cc, (b - a)[:, 0] * cc - (c - a)[:, 0] * bb] / d[:, None]
    r = np.linalg.norm(mid - a, axis=1)
    assert (np.linalg.norm(p[None] - mid[:, None], axis=2) > r[:, None] - 1e-9).all()


def test_the_curve_keeps_its_points_and_never_overshoots():
    x, y = np.array([0.0, 1.0, 2.0, 5.0]), np.array([0.0, 3.0, 3.1, 1.0])
    assert np.allclose(geometry.monotone(x, y, x), y)
    fine = geometry.monotone(x, y, np.linspace(0, 5, 400))
    assert fine.min() >= 0 and fine.max() <= 3.1 + 1e-12


def test_parts_that_do_not_touch_get_their_own_number():
    mark = geometry.parts([(0, 1), (1, 2), (4, 3)], 6)
    assert mark[0] == mark[1] == mark[2] and mark[3] == mark[4] and len(set(mark)) == 3


def test_a_cut_through_the_body_is_measured_all_round():
    from geosky.people.dressing.measure import girth
    a = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    assert np.isclose(girth(np.c_[0.1 * np.cos(a), 0.1 * np.sin(a)]), 0.2 * np.pi, rtol=1e-3)


def test_measures_are_a_persons(people):
    from geosky.people.dressing.measure import measure
    for p in people.values():
        m = measure(p)
        assert 70 < m["bust"] < 130 and 50 < m["waist"] < m["hips"] < 130
        L = m["_levels"]
        assert L["crotch"] < L["hips"] < L["waist"] < L["bust"] < L["neck"]


def test_the_tape_stays_above_the_waist_even_on_short_bodies(people):
    from geosky.people import age, population, traits
    from geosky.people.dressing.body import Person
    from geosky.people.dressing.measure import measure

    model = people["woman"].m
    order = "ankle knee crotch hips waist underbust bust armpit shoulder neck".split()
    for look in ("woman", "man"):
        for seed in (1, 3, 4, 14, 15, 37, 139, 176):
            person = Person(identity=traits.design(model, look, seed=seed))
            levels = measure(person)["_levels"]
            assert np.all(np.diff([levels[k] for k in order]) > 0), (look, seed, levels)
    short = population.draw(model, "older_people", seed=4)
    person = Person(identity=age.older(model, short.identity, short.age))
    levels = measure(person)["_levels"]
    assert levels["waist"] < levels["underbust"] < levels["bust"]


def test_every_piece_is_a_sheet_without_folded_triangles(drafts):
    for m, garments in drafts.values():
        for g in garments:
            for p in g.pieces:
                a, b, c = (p.uv[p.tri[:, k]] for k in range(3))
                area = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
                assert (area > 0).all() or (area < 0).all()
                assert len(np.unique(p.tri)) == len(p.uv)


def test_a_shirt_narrower_than_the_bust_is_sewn_wide_enough_to_pass_it(drafts):
    for m, garments in drafts.values():
        tee = garments[1]
        front, back = tee.pieces[:2]
        side = front.runs.get("side L")
        if side is None:                                              # past the closed dart
            side = front.runs["side low L"] + front.runs["side up L"][1:]
        round_ = 2 * (front.uv[side, 0] + back.uv[back.runs["side L"], 0])
        assert round_.min() * tee.info["wide"] >= m["bust"] / 100
        assert tee.info["wide"] < 1.2


def test_a_full_bust_gets_a_dart_that_closes_and_leaves_front_and_back_as_long_at_the_side(drafts):
    seen = set()
    for m, garments in drafts.values():
        sewn = garments[1].report()
        seen.add("dart front L" in sewn)
        if "dart front L" in sewn:
            assert abs(sewn["dart front L"][2]) < 0.5
            front, back = (sum(sewn[f"side {part} L"][k] for part in ("low", "up")) for k in (0, 1))
            assert abs(front / back - 1) < 0.03
    assert seen == {True, False}                                        # women and men are both among them


def test_short_sleeves_have_room_for_the_arm_at_the_opening(people, drafts):
    from geosky.people.dressing.measure import cut, girth
    for look, person in people.items():
        sleeve = drafts[look][1][1].pieces[2]
        hem = sleeve.runs["hem"]
        ring = sleeve.xyz[hem]
        axes = np.linalg.svd(ring - ring.mean(0), full_matrices=False)[2]
        arm = person.tris[(person.part[person.tris] == 1).all(axis=1)]
        skin = cut(person.pose("sew")[0], arm, ring.mean(0), axes[2])
        ease = np.ptp(sleeve.uv[hem, 0]) - girth(skin @ axes[:2].T)
        assert 0.040 <= ease <= 0.060


def test_the_trousers_waist_fits_the_waist(drafts):
    for m, garments in drafts.values():
        assert garments[0].info["waist"] < garments[0].info["hip"]


def test_the_timeline_rises_and_the_shrinking_shirt_ends_at_its_own_size():
    cloth = {"name": "tee", "param": {"friction": 0.25, "bend": 1.2}, "press": 12.0, "wide": 1.1}
    line = timeline({"sew": 1.4, "hold": 0.3, "fall": 0.9, "slides": 0.8, "tug": 3.0, "free": 4.48, "garments": [cloth]})
    for track in (line["gravity"], *line["garments"]["tee"].values()):
        t = [x for x, _ in track]
        assert all(b > a for a, b in zip(t, t[1:]))
    assert line["garments"]["tee"]["shrink-x"][0][1] == 1.1 and line["garments"]["tee"]["shrink-x"][-1][1] == 1.0
    assert line["gravity"][0][1] == 0 and line["gravity"][-1][1] == pytest.approx(-9.8)


def test_the_key_knows_body_pose_clothes_and_code():
    who, pose = np.zeros(5), np.zeros((4, 3))
    k = lambda *a, **b: wardrobe.key(*a, **{"code": "x", **b})
    first = k(who, pose)
    assert first == k(who.astype(np.float32), pose + 1e-9)
    others = [k(who + 0.01, pose), k(who, pose + 0.01), k(who, pose, ("tee",)), k(who, pose, h=0.012), k(who, pose, code="y"), k(who, pose, seated=True)]
    assert len({first, *others}) == 7


def test_without_a_solver_it_says_what_to_install(tmp_path, monkeypatch):
    assert not solver.available()
    with pytest.raises(solver.MissingSolver, match=solver.VARIABLE):
        wardrobe.wear(np.zeros(5), np.zeros((4, 3)), cache=str(tmp_path))
    with pytest.raises(solver.MissingSolver):
        solver.solve({}, {})
    monkeypatch.setenv(solver.VARIABLE, str(tmp_path))                # a folder without a solver in it
    assert not solver.available()


def test_another_solver_can_take_the_place():
    solver.use(lambda data, job, **more: ({"index": np.arange(1)}, {"finished": True}))
    assert solver.available() and solver.solve({}, {})[1]["finished"]


def test_no_point_of_the_mesh_is_left_out(monkeypatch):
    points = np.random.default_rng(1).random((60, 2))
    whole, calls = geometry._delaunay, []
    def loses_one(p):                                                  # as rounding does it, now and then
        calls.append(1)
        out = whole(p)
        return out[(out != 7).all(axis=1)] if len(calls) == 1 else out
    monkeypatch.setattr(geometry, "_delaunay", loses_one)
    out = geometry.delaunay(points)
    assert len(calls) == 2 and len(np.unique(out)) == 60


@pytest.mark.parametrize("log, said", [
    ({"error": "a seam was still 2.0 mm open when it was joined", "poses": {}}, "2.0 mm open"),
    ({"error": "", "finished": True, "poses": {"given": {"trousers": {"seam_gap_mm_max": 0.0, "band_slid_mm": 68.0}}}}, "slid 68 mm"),
    ({"error": "", "finished": False, "poses": {"given": "broke down"}}, "broke down")])
def test_what_did_not_go_on_is_told_and_not_kept(tmp_path, monkeypatch, log, said):
    from geosky.people.dressing import body, dress
    monkeypatch.setattr(solver, "core", lambda: object())
    monkeypatch.setattr(body, "Person", lambda identity: type("P", (), {"poses": {}})())
    monkeypatch.setattr(dress, "dress", lambda *a, **k: ({**log, "tries": [{"worn": False}]},))
    who, pose = np.zeros(5), np.zeros((4, 3))
    with pytest.raises(dressing.NotWorn, match=said):
        dressing.wear(who, pose, cache=str(tmp_path))
    assert dressing.find(who, pose, cache=str(tmp_path)) is None


def test_another_build_of_the_solver_makes_another_garment(tmp_path, monkeypatch):
    from geosky import native
    names = []
    for build in (b"one", b"two"):
        (tmp_path / "core").write_bytes(build)
        monkeypatch.setattr(native, "core", type("C", (), {"cloth_run": None}))
        monkeypatch.setattr(native, "FILE", str(tmp_path / "core"))
        names.append(wardrobe.version())
    assert names[0] != names[1]


def test_geoskys_own_solver_comes_before_the_other(tmp_path, monkeypatch):
    class Cloth:
        @staticmethod
        def drape(data, job, params, keep):
            rest = {"tee": data["tee_start"]}
            return rest, {"kept": [rest] * len(keep), "seconds": 0.0}
    monkeypatch.setattr(solver, "core", lambda: Cloth)
    data = {"times": np.array([0.0, 1.0]), "tee_start": np.zeros((3, 3), np.float32)}
    out, report = solver.solve(data, {"session": {"fps": 30.0}}, out=str(tmp_path / "x"))
    assert solver.available() and out["tee"].shape == (31, 3, 3) and len(out["index"]) == 31 and report["finished"]
    assert (tmp_path / "x_job.npz").exists() and (tmp_path / "x_job.json").exists()


def test_a_job_the_solver_refuses_is_a_failed_try(tmp_path, monkeypatch):
    class Cloth:
        @staticmethod
        def drape(*a, **k):
            raise ValueError("This job cannot be solved. The cloth starts inside the body.")
    monkeypatch.setattr(solver, "core", lambda: Cloth)
    data = {"times": np.array([0.0, 1.0]), "tee_start": np.zeros((3, 3), np.float32)}
    out, info = solver.solve(data, {"session": {"fps": 30.0}, "garments": [{"name": "tee"}]}, out=str(tmp_path / "x"))
    assert out["tee"].shape == (1, 3, 3) and not info["finished"] and "inside the body" in wardrobe.why({**info, "poses": {}})


def test_the_waistband_is_checked_here_and_not_left_to_the_solver():
    from geosky.people.dressing import dress
    log = {"finished": True, "report": {"finished": True}, "poses": {"given": {"trousers": {"seam_gap_mm_max": 0.0, "band_slid_mm": 47.0}}}}
    assert not dress.worn(log) and "slid 47 mm" in wardrobe.why(log)
    log["poses"]["given"]["trousers"]["band_slid_mm"] = 34.0
    assert dress.worn(log)
    del log["poses"]["given"]["trousers"]["band_slid_mm"]             # not measured is not passed
    assert not dress.worn(log)


def test_what_is_kept_is_worn_without_solving(tmp_path):
    who, pose = np.zeros(5), np.zeros((4, 3))
    path = tmp_path / "wardrobe" / (wardrobe.key(who, pose) + ".npz")
    path.parent.mkdir()
    np.savez(path, body_v=np.zeros((4, 3)), push=np.zeros((4, 3)), identity=who, rotations=pose)
    assert wardrobe.wear(who, pose, cache=str(tmp_path)) == str(path)


def test_a_sculpted_face_leaves_the_skin_under_the_clothes_alone(people):
    from dataclasses import fields

    from geosky.people import Model, sculpt
    from geosky.people.surface import Figure
    model = Model()
    plain = Figure.from_model(model, None)
    full = {f.name: 1.0 for f in fields(sculpt.SculptParams) if isinstance(f.default, float)}
    moved = np.linalg.norm(sculpt.shape(model, plain, full).vertices - plain.vertices, axis=1)
    shoulders = plain.vertices[:, 2] < 0.80 * plain.vertices[:, 2].max()
    assert len(full) > 5 and moved.max() > 1e-3 and moved[shoulders].max() < 1e-4


def test_nothing_is_sculpted_below_the_edge_of_a_collar():
    from geosky.people.dressing import finish
    a = np.linspace(-np.pi, np.pi, 80, endpoint=False)
    ring = np.c_[0.07 * np.cos(a), 0.07 * np.sin(a), 1.40 + 0.02 * np.sin(a)]          # higher behind than in front
    skin = np.array([[0, -0.06, 1.37], [0, -0.06, 1.41], [0, 0.06, 1.41], [0, 0.06, 1.45], [0, -0.05, 1.6], [0.2, 0.0, 1.35]])
    free = finish.above_collar({"tee_piece_names": np.array(["tee front", "rib front"]), "tee_v": ring, "tee_piece": np.ones(80, int), "body_v": skin})
    assert free.tolist() == [0, 1, 0, 1, 1, 0]


def test_a_broken_file_in_the_wardrobe_counts_as_not_there(tmp_path):
    who, pose = np.zeros(5), np.zeros((4, 3))
    path = tmp_path / "wardrobe" / (wardrobe.key(who, pose) + ".npz")
    path.parent.mkdir()
    np.savez(path, body_v=np.random.default_rng(0).random((500, 3)), push=np.zeros((500, 3)), identity=who, rotations=pose)
    whole = path.read_bytes()
    assert dressing.find(who, pose, cache=str(tmp_path)) == str(path)
    for broken in (whole[:len(whole) // 2], b"", whole[:3000] + b"x" + whole[3001:]):
        path.write_bytes(broken)
        assert dressing.find(who, pose, cache=str(tmp_path)) is None


def test_a_pose_given_as_turns_lets_the_arms_be_held_further_out(people):
    p = next(iter(people.values()))
    p.poses["given"] = p.hang()
    reach = []
    for deg in (0, 4, 8, 4):
        p.open_arms("given", deg)
        reach.append(p.pose("given")[1][[p.J["left_hand"], p.J["right_hand"]], 0])
    left, right = np.array(reach).T
    assert left[2] > left[1] + 0.02 > left[0] + 0.04 and right[2] < right[1] - 0.02 < right[0] - 0.04
    assert left[3] == left[1]                                        # told from the first pose, not added up


def test_a_seam_is_drawn_where_it_is_and_not_over_whole_triangles():
    """Two squares sewn along one side: after cutting, only points on the seam itself have no distance to it."""
    from geosky.people.dressing.finish import Finished
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]) * 0.02
    uv = np.vstack([square, square])
    v = np.vstack([np.c_[square, np.zeros(4)], np.c_[square + [0.02, 0], np.zeros(4)]])
    tri = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    d = {"g_v": v, "g_tri": tri, "g_uv": uv, "g_ties": np.array([[1, 4], [2, 7]]), "g_seam": np.zeros(2, int), "g_seam_names": np.array(["side"]),
         "g_piece": np.repeat([0, 1], 4), "g_border": np.ones(8, bool), "g_piece_names": np.array(["a", "b"])}
    f = Finished(d, "g", rounds=2)
    assert len(f.tri) == 4 * 16
    on = f.seam_d < 1e-9
    assert on.sum() == 5 and np.ptp(f.v[on][:, 0]) < 1e-9                  # four short edges in one line
    at, ok = f.onto(1, np.array([[0.007, 0.004]]), 0.0)
    assert ok[0] and 0.02 < at[0, 0] < 0.03 and abs(at[0, 2]) < 1e-9


def test_a_fold_stuck_across_the_back_is_not_worn():
    from geosky.people.dressing import dress, wardrobe
    x, z = np.meshgrid(np.linspace(-0.08, 0.08, 9), np.linspace(1.0, 1.3, 16), indexing="ij")
    v = np.stack([x, np.full_like(x, 0.1), z], axis=-1)
    at = np.arange(x.size).reshape(x.shape)
    a, b, c, d = (q.ravel() for q in (at[:-1, :-1], at[1:, :-1], at[1:, 1:], at[:-1, 1:]))
    tri, piece = np.vstack([np.c_[a, b, c], np.c_[a, c, d]]), np.zeros(x.size, int)
    assert dress.folded_over(v.reshape(-1, 3), tri, piece, 0) == (0, 0)
    v[:, 8:, 2] -= 0.04                                               # one row comes down past the row below it
    cm2, any_way = dress.folded_over(v.reshape(-1, 3), tri, piece, 0)
    assert 20 < cm2 < 50 and cm2 == any_way
    upright = np.stack([x, np.full_like(x, 0.1), z], axis=-1)
    upright[5:, :, 0] -= 0.04
    along, any_way = dress.folded_over(upright.reshape(-1, 3), tri, piece, 0)
    assert along == 0 and any_way > 20                                # a pleat from top to bottom is how a loose shirt hangs
    fine = {"seam_gap_mm_max": 0.0, "band_slid_mm": 3.0}
    log = {"finished": True, "report": {}, "error": None, "poses": {"given": {"trousers": fine, "tee": {**fine, "folded_over_cm2": 0.0}}}}
    assert dress.worn(log)
    log["poses"]["given"]["tee"]["folded_over_cm2"] = cm2
    assert not dress.worn(log) and "across the back" in wardrobe.why(log)


@pytest.mark.parametrize("who, age", [(None, None), (None, 70), ("woman", None)])
def test_clothes_are_cut_for_the_body_that_will_be_drawn(monkeypatch, who, age):
    """An age changes the body, and people of the population always have one: build() refuses clothes made for another body."""
    from geosky import cli
    from geosky.people import Model, age as years, dressing, population, traits
    try:
        model, asked = Model(), {}
    except FileNotFoundError as exc:
        pytest.skip(f"no body file: {exc}")
    monkeypatch.setattr(dressing, "find", lambda *a, **k: "kept")
    monkeypatch.setattr(dressing, "wear", lambda identity, turns, **k: asked.update(identity=identity, turns=turns) or "kept")
    given = {"look": "woman", "traits": {}, "seed": 4, "variety": 0.5, "views": ["front"], "weight": "right", "age": age}
    if who:
        given["who"] = who = sorted(population.PRESETS)[0]
        drawn = population.draw(model, {"preset": who, "traits": {}}, seed=4)
        wanted = years.older(model, drawn.identity, drawn.age)
    else:
        wanted = traits.design(model, dict(traits.LOOKS["woman"]), seed=4, variety=0.5)
        wanted = years.older(model, wanted, age) if age else wanted
    assert cli._dress(given)
    assert np.allclose(asked["identity"], wanted, atol=1e-5)


def test_shoes_make_another_garment_cut_to_the_ground_under_them(people):
    from geosky.people.dressing import wardrobe
    from geosky.people.dressing.dress import cut
    from geosky.people.dressing.shod import worn_with
    from geosky.people.shoes import ShoeParams, height
    white, blue, boot = ShoeParams(), ShoeParams(color=(0.1, 0.1, 0.3)), ShoeParams(model="leather")
    assert wardrobe.in_shoes(None) == {} and wardrobe.in_shoes(white) == wardrobe.in_shoes(blue) != wardrobe.in_shoes(boot)
    assert worn_with(None) == "" and worn_with(white) != worn_with(boot)
    person = people[0] if isinstance(people, (list, tuple)) else next(iter(people.values()))
    low = [min(p.uv[:, 1].min() for p in cut(person, ("trousers",), 0.03, ground=g)[1][0].pieces) for g in (0.0, -height(white))]
    assert abs(low[0] - low[1] - (height(white) + 0.018)) < 1e-6        # barefoot the hem stays 18 mm further off the ground


@pytest.mark.parametrize("style,sole", [("trousers", 20), ("tailored", 16)])
def test_back_hems_clear_the_floor_in_shoes(people, style, sole):
    from geosky.people.dressing.dress import cut
    from geosky.people.dressing.finish import Finished
    person = people["man"]
    g = cut(person, (style,), 0.02, ground=-sole / 1000)[1][0]
    a = g.arrays()
    # Start both legs high, as if they caught on the shoe. Move the whole person as the renderer does.
    shift = np.array([0.3, -0.1, 0.6])
    d = {"trousers_" + k: v for k, v in a.items()}
    d.update(trousers_style=style, trousers_v=a["start"] + shift + [0, 0, 0.048],
             body_v=person.pose("stand")[0] + shift, shoes=f"leather {sole}.0 mm")
    f = Finished(d, "trousers", rounds=1)
    for name in ("back L", "back R"):
        at = (f.piece == f.names.index(name)) & (f.hem_flat == 0)
        height = f.v[f.new[at], 2].min() - shift[2] + sole / 1000
        assert 0.010 <= height <= 0.015


def test_the_feet_point_down_while_trousers_are_sewn_and_the_body_stays_where_it_is(people):
    person = people[0] if isinstance(people, (list, tuple)) else next(iter(people.values()))
    hips, sole = person.J["hips"], lambda v: v[:, 2].min()
    way = person.path(["sew", "stand"], steps=4)
    flat = {k: a for k, a in person.poses["sew"].items() if not k.endswith("_foot")}
    assert abs(person.pose("sew")[1][hips, 2] - person.at(flat)[1][hips, 2]) < 1e-6
    assert sole(way[0]) < -0.08 and abs(sole(way[-1])) < 1e-4 and np.all(np.diff([sole(v) for v in way]) > 0)


def test_the_solver_feels_a_closed_shell_around_each_foot(people):
    from geosky.people.dressing.shod import Shells
    from geosky.people.shoes import ShoeParams
    person = people[0] if isinstance(people, (list, tuple)) else next(iter(people.values()))
    body = np.stack([person.pose("sew")[0], person.pose("stand")[0]])
    v, tri = Shells(person, ShoeParams()).frames(body, [0.0, 1.0])
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    inside_out = lambda x: np.einsum("ij,ij->i", x[tri[:, 0]], np.cross(x[tri[:, 1]], x[tri[:, 2]])).sum()
    assert 0 < inside_out(v[0].astype(float)) < 0.7 * inside_out(v[1].astype(float))


def test_a_new_file_that_shapes_bodies_makes_new_garments(tmp_path):
    for name, text in (("model", "from . import lod"), ("deform", "def f():\n    from .relief import hanging, Relief"), ("lod", ""), ("relief", "from .deform import normals"), ("hair", "")):
        (tmp_path / f"{name}.py").write_text(text)
    before = wardrobe.shapes_a_body(str(tmp_path))
    assert len(before) == 4                                             # not the hair
    (tmp_path / "relief.py").write_text("from .deform import normals\nMORE = 1")
    assert wardrobe.shapes_a_body(str(tmp_path)) != before
    (tmp_path / "hair.py").write_text("MORE = 1")
    after = wardrobe.shapes_a_body(str(tmp_path))
    (tmp_path / "relief.py").write_text("from .deform import normals\nfrom .elbow import point")
    (tmp_path / "elbow.py").write_text("")
    assert len(wardrobe.shapes_a_body(str(tmp_path))) == len(after) + 1
    real = b"".join(wardrobe.shapes_a_body())
    assert b"class Deformer" in real and b"class Model" in real


def test_tailored_trousers_have_a_high_narrow_band_and_a_crease_down_each_leg(people, drafts):
    from geosky.people.dressing.dress import cut, press
    for look, person in people.items():
        plain = drafts[look][1][0]
        _, (g,) = cut(person, ("tailored",), h=0.02)
        assert g.info["band_z"] > plain.info["band_z"]
        assert np.ptp(g.pieces[-1].uv[:, 1]) < np.ptp(plain.pieces[-1].uv[:, 1])
        v = g.arrays()["start"].copy()
        press(g, v)
        for p in g.pieces[:4]:
            row = p.runs["crease"]
            assert np.ptp(p.uv[row, 0]) < 1e-6
            assert np.ptp(p.uv[row, 1]) > 0.5
            edges = {tuple(sorted(pair)) for t in p.tri for pair in zip(t, np.roll(t, 1))}
            assert all((a, b) in edges for a, b in zip(row, row[1:]))
            outward = -1 if p.name.startswith("front") else 1
            assert outward * (v[row[0], 1] - p.xyz[row[0], 1]) > 0.003
            v = v[len(p.uv):]


def test_a_long_rise_starts_close_to_the_ends_of_the_band(people):
    from geosky.people import traits
    from geosky.people.dressing.body import Person
    from geosky.people.dressing.dress import cut
    look = dict(traits.LOOKS["woman"], waist_width=1.6, hip_width=1.2, chest_depth=1, arm_depth=1, belly_depth=1.6)
    person = Person(identity=traits.design(people["woman"].m, look, seed=3, variety=0.5))
    for style in ("trousers", "tailored"):
        g = cut(person, (style,), 0.02)[1][0]
        for name, p, a, band, b in g.seams:
            if name.startswith("waist") and name.endswith("out"):
                assert abs(p.xyz[a[0], 0] - band.xyz[b[0], 0]) < 0.070
        if style == "trousers":
            assert g.info["sew_ease"] > 1.048


def test_streetwear_has_straight_legs_a_dropped_shoulder_and_room_at_the_elbow(people, drafts):
    from geosky.people.dressing.dress import cut
    for look, person in people.items():
        m, (legs, shirt) = cut(person, ("wide", "oversized"), 0.02, ground=-0.025)
        plain, tee = drafts[look][1]
        assert legs.info["band_z"] > plain.info["band_z"]
        for p in legs.pieces[:4]:
            assert np.ptp(p.uv[p.runs["hem"], 0]) > 0.29
            for edge in ("side", "inseam"):
                x, z = p.uv[p.runs[edge]].T
                assert np.ptp(x[z < -0.13]) < 0.001
        front, sleeve = shirt.pieces[0], shirt.pieces[2]
        assert front.uv[front.runs["shoulder L"][0], 0] > m["_levels"]["x_shoulder"] + 0.06
        assert np.ptp(sleeve.uv[sleeve.runs["hem"], 0]) > m["_bicep"] / 100 + 0.09
        assert np.ptp(front.uv[front.runs["hem"], 0]) <= shirt.info["chest"] / 2 + 0.005
        assert shirt.info["chest"] > tee.info["chest"] + 0.12


def test_shorts_gather_at_the_waist_and_the_tank_has_bound_openings(people):
    from geosky.people.dressing.dress import cut
    from geosky.people.dressing.pattern import length
    for person in people.values():
        m, (shorts, tank) = cut(person, ("shorts", "tank"), 0.02)
        for p in shorts.pieces[:4]:
            assert 0.15 <= length(p.uv[p.runs["inseam"]]) <= 0.18
            waist = sum(length(p.uv[p.runs[k]]) for k in ("waist in", "waist out"))
            assert waist > 1.05 * shorts.info["waist"] / 4
        assert tank.info["chest"] <= max(m["bust"], m["_belly"]) / 100 + 0.04
        assert not any(p.name.startswith("sleeve") for p in tank.pieces)
        for edge, strip, count in (("armhole", "binding", 4), ("neck", "rib", 2)):
            seams = [b.name for name, _, _, b, _ in tank.seams if name.startswith(edge)]
            assert len(set(seams)) == count and all(name.startswith(strip) for name in seams)


def test_refitting_a_tight_tank_lengthens_the_binding_and_keeps_the_shorts(people):
    from geosky.people.dressing.dress import cut
    from geosky.people.dressing.pattern import length

    outfit = wardrobe.OUTFITS["athletic"]
    _, (shorts, tank) = cut(people["man"], outfit, 0.014)
    _, (same, deeper) = cut(people["man"], outfit, 0.014, refit={"tank"})
    assert np.array_equal(shorts.arrays()["uv"], same.arrays()["uv"])
    for a, b in zip(tank.pieces, deeper.pieces):
        if a.name.startswith("binding"):
            assert length(b.uv[b.runs["foot"]]) > length(a.uv[a.runs["foot"]]) + 0.025


def test_clothes_alone_or_by_class_use_the_same_outfit_to_find_and_sew(monkeypatch, people):
    from geosky import cli
    asked = []
    monkeypatch.setattr(cli, "run_blender", lambda *a, **kw: {})
    monkeypatch.setattr(dressing, "find", lambda *a, **kw: asked.append(kw["what"]) or "kept")
    monkeypatch.setattr(dressing, "wear", lambda *a, **kw: asked.append(kw["what"]) or "kept")
    for option, outfit in [([], ("trousers", "tee")), (["everyday"], ("trousers", "tee")), (["streetwear"], ("wide", "oversized")),
                           (["athletic"], ("shorts", "tank")), (["formal"], ("tailored", "shirt"))]:
        asked.clear()
        assert cli.main(["person", "woman", "--clothes", *option]) == 0
        assert asked == [outfit, outfit]


@pytest.mark.parametrize("look", ["woman", "man"])
def test_tank_leaves_room_above_the_seat_on_a_thin_body(people, look):
    from geosky.people import traits
    from geosky.people.dressing.body import Person
    from geosky.people.dressing.dress import cut
    thin = dict(waist_width=-1.65, hip_width=-1.25, chest_depth=-1.65, arm_depth=-1.3, belly_depth=-1.75)
    person = Person(identity=traits.design(people[look].m, {**traits.LOOKS[look], **thin}, seed=3, variety=.5))
    m, (_, tank) = cut(person, ("shorts", "tank"), .02)
    back = tank.pieces[1]
    side = back.uv[back.runs["side L"]]
    waist = side[np.abs(side[:, 1] - m["_levels"]["waist"]).argmin(), 0]
    assert .90 * tank.info["chest"] < 4 * waist < 2 * np.ptp(back.uv[back.runs["hem"], 0])


def test_formal_shirt_has_one_front_and_firm_cuffs(people, drafts):
    from geosky.people.dressing.dress import cut, firmness
    from geosky.people.dressing.finish import Finished
    for look, person in people.items():
        _, (_, shirt) = cut(person, wardrobe.OUTFITS["formal"], 0.02)
        front, back, left, right = shirt.pieces
        assert shirt.info["chest"] < drafts[look][1][1].info["chest"]
        assert np.ptp(front.uv[front.runs["hem"], 1]) > 0.020
        a = shirt.arrays()
        firm = firmness(shirt)
        for k in (2, 3):
            sleeve = a["piece"] == k
            up = a["uv"][sleeve, 1]
            up = up - up.min()
            assert up.max() > 0.45
            assert firm[sleeve][up < 0.045].min() == 1
            assert firm[sleeve][up > 0.080].max() == 0

        # Use the starting mesh to check that every decoration lands on its piece, even over a dart.
        d = {"tee_" + k: v for k, v in a.items()}
        d.update(tee_style="shirt", tee_v=a["start"], body_v=person.pose("sew")[0], body_skin=person.skin)
        f = Finished(d, "tee")
        assert np.array_equal(f.neck[0], front.runs["neck"])
        hem = f.v[f.new[len(front.uv) + np.asarray(back.runs["hem"])], 2]
        assert min(hem[0], hem[-1]) > hem[len(hem) // 2] + 0.010
        parts = list(f.shirt())
        assert sum(name == "button" for name, _, _ in parts) == 9
        strip = next(v for name, v, _ in parts if name == "placket")
        assert strip[:, 2].min() > 0.5 and np.ptp(strip[:, 2]) > 0.35
        stand = next(v for name, v, _ in parts if name == "stand")
        low, high = np.split(stand, 2)
        assert np.allclose(np.linalg.norm(high - low, axis=1), 0.030)


def test_collar_on_a_round_neck():
    """A neck of known radius and a sloping shoulder, without a cloth solve."""
    from geosky.people.dressing.finish import Finished
    a = np.arange(160) * (2 * np.pi / 160)
    out = np.c_[-np.sin(a), -np.cos(a), np.zeros_like(a)]
    up = np.array([0., 0., 1.])
    skin = np.vstack([0.055 * out + h * up for h in np.arange(-0.04, 0.08, 0.002)])
    base = 0.060 * out + 0.016 * out[:, 1:2] * up
    f = Finished.__new__(Finished)
    f.d = dict(body_v=skin, body_skin=np.ones(len(skin), bool))
    f.v = np.vstack([base + h * (out - up) for h in np.arange(0, 0.060, 0.002)])
    f.n = np.tile((out + up) / np.sqrt(2), (len(f.v) // len(a), 1))
    parts = {name: v for name, v, _ in f._collar(base[::5])}
    low, high = np.split(parts["stand"], 2)
    room = np.linalg.norm(high[:, :2], axis=1) - 0.055
    assert room.min() >= 0.005 and room.max() <= 0.008
    assert high[0, 2] < high[len(high) // 2, 2] - 0.025
    fall = parts["fall"].reshape(-1, 121, 3)
    points = fall[-1, [0, -1]] - fall[0, [0, -1]]
    assert np.allclose(np.linalg.norm(points, axis=1), 0.069, atol=0.0005)
    assert 80 < np.degrees(np.arctan2(abs(points[:, 0]), -points[:, 2])).sum() < 95
    assert 0.036 < np.linalg.norm(fall[-1, 60] - fall[0, 60]) < 0.040
    stitch = parts["stitch"].reshape(-1, 2, 3).mean(1)
    assert 0.0045 < np.linalg.norm(stitch - fall[-1, 60], axis=1).min() < 0.0055

    # The same stand takes a longer, softer button-down fall.
    oxford = list(f._collar(base[::5], oxford=True))
    rolled = next(v for n, v, t in oxford if n == "fall").reshape(-1, 121, 3)
    tip = rolled[-1, [0, -1]] - rolled[0, [0, -1]]
    assert np.allclose(np.linalg.norm(tip, axis=1), .085, atol=.002)
    assert np.all(np.linalg.norm(rolled[9, [4, -5], :2], axis=1) > .075)
    buttons = [v for n, v, t in oxford if n == "point button"]
    assert len(buttons) == 2
    for j, v in zip((4, -5), buttons):
        assert np.linalg.norm(rolled[-4, j] - v[0:33].mean(0)) < .002


def test_suit_asks_for_the_shirt_and_leather_shoes(monkeypatch, people):
    from geosky import cli
    asked = []
    monkeypatch.setattr(cli, "run_blender", lambda cmd, args, **kw: asked.append(args["shoes"]["model"]) or {})
    monkeypatch.setattr(dressing, "find", lambda *a, **kw: "kept")
    monkeypatch.setattr(dressing, "wear", lambda *a, **kw: asked.append((kw["what"], kw["shoes"])) or "kept")
    assert cli.main(["person", "woman", "--clothes", "suit"]) == 0
    assert asked == [(("tailored", "shirt", "jacket"), "leather"), "leather"]


def test_jacket_closes_at_waist_and_curves_away_over_the_fly():
    from geosky.people.dressing.jacket import Jacket
    coat = Jacket.__new__(Jacket)
    coat.hem, coat.waist, coat.neck = 0.76, 1.08, np.array([0., 0., 1.40])
    below, button, above = coat.width(np.array([0.76, 1.08, 1.36]))
    assert button == 0 and 0.045 < below < 0.075 and 0.045 < above < 0.075
    assert coat.width(0.92) < below / 4


@pytest.mark.parametrize("upper", [-1, 1])
def test_jacket_fronts_overlap_and_clear_each_other(upper):
    from geosky.people.dressing.jacket import Jacket
    coat = Jacket.__new__(Jacket)
    coat.hem, coat.waist, coat.neck = .76, 1.08, np.array([0., 0., 1.40])
    coat.middle, coat.upper = 0., upper
    coat.face = lambda x, z, lift: np.stack(np.broadcast_arrays(x, -lift, z), -1)
    top, under = [coat._front(side, coat.waist, np.array([0., .019])) for side in (upper, -upper)]
    assert upper * top[0, 0] == pytest.approx(-.019)
    assert upper * under[0, 0] == pytest.approx(.019)
    assert top[1, 0] == under[1, 0] == 0.
    assert top[1, 1] + .00256 < under[1, 1]
    assert upper * coat._front(upper, coat.waist + .025, 0.)[0] < 0
    assert upper * coat._front(upper, coat.waist - .096, 0.)[0] > 0


def test_suit_flaps_welt_buttons_and_notches():
    from geosky.people.dressing.jacket import Jacket, _face
    coat = Jacket.__new__(Jacket)
    coat.hem, coat.waist, coat.neck = 0.76, 1.08, np.array([0., 0., 1.40])
    coat.middle = 0.
    x, z = np.meshgrid(np.arange(-0.17, 0.17, 0.006), np.arange(0.75, 1.42, 0.006))
    coat.face = coat.back = _face(np.c_[x.ravel(), np.full(x.size, -0.12), z.ravel()])
    angle = np.linspace(-np.pi, np.pi, 121)
    coat.fall = np.array([np.c_[r * np.sin(angle), r * np.cos(angle), np.full(121, h)]
                          for r, h in [(0.06, 1.42), (0.07, 1.38)]])
    coat.tri, coat.keep = np.empty((0, 3), int), slice(None)
    coat.v = np.array([[s * 0.22, 0., h] for s in (-1, 1) for h in (0.843, 0.858, 0.873)])
    coat.cuffs = [(np.arange(i, i + 3), np.array([s * 0.19, -0.03, 0.8]), np.array([0., 0., 1.])) for i, s in [(0, -1), (3, 1)]]
    parts = list(coat.pieces())
    assert sum(name == "horn" for name, _, _ in parts) == 8
    assert sum(name == "coat button" for name, _, _ in parts) == 3
    assert sum(name == "buttonhole" for name, _, _ in parts) == 1
    assert sum(name == "pick" for name, _, _ in parts) == 4
    studs = [v.mean(0) for n, v, t in parts if n == "horn"]
    assert np.allclose(np.diff(np.array(studs).reshape(2, 4, 3)[:, :, 2]), .013, atol=.001)
    coat.bib = coat.face
    blade, knot = coat._tie()
    assert .075 < np.ptp(blade[1][:, 0]) < .080
    assert .036 < np.ptp(knot[1][:, 2]) < .046
    pockets = [np.ptp(v[:, 2]) for name, v, _ in parts if name == "pocket"]
    assert len(pockets) == 3 and sum(h > 0.04 for h in pockets) == 2
    for name, v, _ in parts:
        if name == "collar":
            assert 0.009 < coat.fall[0, 60, 2] - v.reshape(22, -1, 3)[1, 0, 2] < 0.012
        if name == "lapel":
            assert v[:, 2].min() == pytest.approx(coat.waist)


def test_lapels_mirror_and_clear_the_front():
    from geosky.people.dressing.jacket import Jacket
    coat = Jacket.__new__(Jacket)
    coat.hem, coat.waist, coat.neck = 0.76, 1.08, np.array([0., 0., 1.40])
    coat.middle = 0.

    def chest(x, z, lift=0):
        x, z = np.broadcast_arrays(x, z)
        return np.stack([x, x ** 2 - 0.12 - lift, z], -1)

    coat.face = chest
    pair = []
    for side in (-1, 1):
        v, tri = next((v, t) for name, v, t in coat.fronts(side) if name == "lapel")
        a, b, c = v[tri].transpose(1, 0, 2)
        assert np.cross(b - a, c - a)[:, 1].sum() < 0
        pair.append(v * [side, 1, 1])
        blade = v.reshape(101, -1, 3)[-1, 3:-4]
        assert .085 < np.linalg.norm(blade[-1] - blade[0]) < .095
        # Across the blade, clear both half thicknesses as well as the air gap.
        x, y, z = v.T
        blade = (abs(x) - coat.width(z) > 0.040) & (abs(x) - coat.width(z) < 0.050) & (z > 1.29)
        air = (chest(x, z)[:, 1] - y) / np.sqrt(1 + 4 * x ** 2) - 0.00208
        assert blade.any() and np.all((air[blade] > 0.002) & (air[blade] < 0.003))
    np.testing.assert_allclose(*pair, atol=1e-10)


def test_dyes_follow_the_seed_and_stay_out_of_the_wardrobe(monkeypatch, people):
    from geosky import cli
    from geosky.people.dressing.colors import choose, DYES
    for outfit in dressing.wardrobe.OUTFITS:
        choices = [choose(outfit, seed) for seed in range(24)]
        assert choices == [choose(outfit, seed) for seed in range(24)]
        assert len({str(c) for c, _ in choices}) >= 4
    keys, drawn = [], []
    def wear(identity, turns, what, shoes):
        keys.append(dressing.key(identity, turns, what, code="same", **dressing.in_shoes(shoes)))
        return "kept"
    monkeypatch.setattr(dressing, "find", lambda *a, **kw: "kept")
    monkeypatch.setattr(dressing, "wear", wear)
    monkeypatch.setattr(cli, "run_blender", lambda cmd, args, **kw: drawn.append((args["clothes_colors"], args["shoes"]["color"])) or {})
    for palette in ("navy", '{"shirt":"stripe","jacket":"gray","shoes":"tan"}'):
        assert cli.main(["person", "man", "--clothes", "suit", "--colors", palette]) == 0
    assert keys[0] == keys[1]
    assert drawn[0][0]["tailored"]["color"] == DYES["navy"]
    cloth, upper = drawn[1]
    assert cloth["shirt"]["stripe"] and cloth["jacket"]["color"] == DYES["gray"] and upper == DYES["tan"]


def test_walking_keeps_a_separate_garment_even_for_the_same_turns(tmp_path, monkeypatch):
    from geosky.people.dressing import dress, walk
    identity, turns = np.zeros(5), np.zeros((4, 3))
    # The standing name before walks were added, independent of the installed solver.
    assert wardrobe.key(identity, turns, code="x") == "8f348526eeaa08a2d732"
    monkeypatch.setattr(solver, "core", lambda: object())
    monkeypatch.setattr(walk, "Walker", lambda identity, rotations: type("Walker", (), {"poses": {}})())
    calls = []

    def sew(person, poses, work, *args, **kwargs):
        import os
        calls.append(poses)
        os.makedirs(os.path.dirname(work))
        np.savez(work + "_walk.npz", identity=identity, rotations=turns, body_v=turns, push=turns)
        return ({"tries": [{"worn": True}]},)

    monkeypatch.setattr(dress, "dress", sew)
    path = wardrobe.wear(identity, turns, walking=True, cache=tmp_path)
    assert path == wardrobe.wear(identity, turns, walking=True, cache=tmp_path)
    assert calls == [("given", "walk")]
    with np.load(path) as made:
        assert made["walking"]
    assert wardrobe.find(identity, turns, cache=tmp_path) is None
    assert wardrobe.find(identity, turns + .01, walking=True, cache=tmp_path) is None


def test_person_walk_uses_the_seed_and_standing_keeps_its_turns(people, monkeypatch):
    from geosky import cli
    from geosky.people import hand_pose, poses
    asked = []
    monkeypatch.setattr(cli, "run_blender", lambda *a, **kw: {})
    monkeypatch.setattr(dressing, "find", lambda *a, **kw: "kept")
    monkeypatch.setattr(dressing, "wear", lambda who, turns, **kw: asked.append((who, turns, kw)) or "kept")
    command = ["person", "woman", "--seed", "3", "--clothes", "everyday"]
    for option in ([], ["--pose", "walk"], ["--pose", "walk", "--moment", "0"]):
        assert cli.main(command + option) == 0
    model = people["woman"].m
    who, stand, args = asked[0]
    assert "walking" not in args
    np.testing.assert_array_equal(stand, hand_pose.standing(model, who, weight="right"))
    body = poses.Body(model, who)
    assert asked[1][2]["walking"]
    np.testing.assert_array_equal(asked[1][1], poses.solve(body, "walk", seed=3, fingers=body.hands())[0])
    assert not np.allclose(asked[1][1], asked[2][1])
    assert cli.main(["person", "man", "--pose", "walk", "--clothes", "suit"]) == 2
    assert len(asked) == 3


def test_scene_keeps_the_outfit_and_needs_the_whole_body():
    from geosky import spec
    walker = dict(look="woman", pose="walk", clothes="everyday", moment=4)
    out = spec.normalize({"people": [walker, "man"]})
    assert out["people"] == [dict(walker, detail="full"), {"look": "man"}]
    with pytest.raises(ValueError, match="jacket"):
        spec.normalize({"people": dict(walker, clothes="suit")})


def test_a_swinging_thumb_clears_the_thigh(people):
    from geosky.people import hand_pose, traits
    from geosky.people.dressing.walk import Walker, turns
    model = people["man"].m
    identity = traits.design(model, traits.LOOKS["man"], seed=5)
    step = turns(model, identity, 5, moment=1)
    walker = Walker(identity, step)
    frames = walker.path(["given", "walk"], steps=30)
    assert len(frames) == 12
    assert min(hand_pose._room(model, v) for v in frames[::2]) > .008
    np.testing.assert_allclose(frames[-1], walker.pose("walk")[0], atol=1e-6)
    legs = [model.J[name] for name in ("left_leg", "left_knee", "right_leg", "right_knee")]
    np.testing.assert_array_equal(walker.named("walk")[legs], step[legs])


def test_sewn_clothes_travel_without_the_core_but_not_across_sources(tmp_path, monkeypatch):
    from geosky import native
    from geosky.people.dressing import body, dress
    identity, turns = np.zeros(5), np.zeros((4, 3))
    monkeypatch.setattr(body, "Person", lambda identity: type("P", (), {"poses": {}})())
    monkeypatch.setattr(solver, "core", lambda: object())
    monkeypatch.setattr(native, "core", type("C", (), {"cloth_run": None}))
    core = tmp_path / "core"
    core.write_bytes(b"Linux")
    monkeypatch.setattr(native, "FILE", core)

    def sew(person, poses, work, *args, **kwargs):
        import os
        os.makedirs(os.path.dirname(work))
        np.savez(work + "_given.npz", identity=identity, rotations=turns, body_v=turns, push=turns)
        return ({"tries": [{"worn": True}]},)

    monkeypatch.setattr(dress, "dress", sew)
    path = wardrobe.wear(identity, turns, cache=tmp_path)
    monkeypatch.setattr(native, "core", None)
    monkeypatch.setattr(solver, "core", lambda: None)
    assert wardrobe.wear(identity, turns, cache=tmp_path) == path
    from pathlib import Path
    with monkeypatch.context() as patch:
        read = Path.read_bytes
        patch.setattr(Path, "read_bytes", lambda p: b"changed" if p.name == "cloth.rs" else read(p))
        assert wardrobe.find(identity, turns, cache=tmp_path) is None
    monkeypatch.setattr(wardrobe, "shapes_a_body", lambda: [b"changed"])
    assert wardrobe.find(identity, turns, cache=tmp_path) is None


def test_sew_takes_the_same_turns_from_a_scene_and_from_a_build(tmp_path, monkeypatch, people):
    import json
    from geosky import cli, spec
    from geosky.people import cast, figures
    from geosky.people.dressing import sew
    raw = {"people": [{"pose": "walk", "look": "woman", "age": 50, "moment": 2, "clothes": "formal",
                       "look_at": "main", "shoes": "leather"}, {"look": "man", "position": [2, 0]}],
           "cameras": [{"name": "main", "location": [1, -4, 2]}]}
    scene = tmp_path / "scene.json"
    scene.write_text(json.dumps(raw))
    s = spec.normalize(raw)
    stage = figures.Stage(s["people"], s["seed"], cast.Site(), [])
    stage.place()
    stage.face_to({"main": [1, -4, 2]})
    monkeypatch.setenv("GEOSKY_CACHE", str(tmp_path))
    with pytest.raises(solver.MissingSolver, match="geosky sew"):
        sew.missing(stage, tmp_path)
    jobs = []
    monkeypatch.setattr(wardrobe, "wear", lambda *args, **kw: jobs.append((args, kw)))
    for path in (scene, tmp_path / "sew.json"):
        assert cli.main(["sew", str(path)]) == 0
    assert len(jobs) == 2
    for a, b in zip(jobs[0][0], jobs[1][0]):
        np.testing.assert_array_equal(a, b)
    assert jobs[0][1] == jobs[1][1] == {"shoes": "leather", "walking": True, "portable": True}


def _finish(person, outfit):
    """The same pattern, once on its starting form and once on a flat table for measuring trim."""
    from geosky.people.dressing.dress import cut
    from geosky.people.dressing.finish import Finished
    _, pair = cut(person, wardrobe.OUTFITS[outfit][:2], .02)
    for garment, g, style in zip(pair, ("trousers", "tee"), wardrobe.OUTFITS[outfit]):
        a = garment.arrays()
        d = {g + "_" + k: v for k, v in a.items()}
        d.update(body_v=person.pose("sew")[0], body_skin=person.skin, jacket=outfit == "suit")
        d[g + "_style"], d[g + "_v"] = style, a["start"]
        f = Finished(d, g)
        # Check the raised panels on the body first, including the curved hems and darts.
        for name, v, tri in (f.shirt() if f.buttoned else f.details()):
            assert len(tri) and np.isfinite(v).all(), name
            _, uv = f.patterns.get(id(v), (None, None))
            if uv is None:
                continue
            piece = next(k for k in range(len(f.names)) if
                         f.flat[f.piece == k, 0].min() <= uv[0, 0] <= f.flat[f.piece == k, 0].max())
            on, valid = f.onto(piece, uv, 0)
            gap = np.linalg.norm(v - on, axis=1)
            assert valid.all()
            if name == "locker loop":
                assert .005 < gap.max() < .006 and gap[[0, -1]].max() < .002
            else:
                assert gap.max() <= .00201, name
        # The finish maps every point through the triangle it belongs to.
        f.v = np.c_[f.flat, np.zeros(len(f.flat))]
        f.n = np.tile([0., 0., 1.], (len(f.v), 1))
        f.tri = f.flat_tri
        yield f


def _sizes(parts, name, count):
    pieces = [v for label, v, tri in parts if label == name]
    assert len(pieces) == count
    for v in pieces:
        assert np.isfinite(v).all() and abs(v[:, 2]).max() <= .00201
    return np.array([np.ptp(v[:, :2], axis=0) for v in pieces])


def test_oxford_trim_and_flannel(people):
    for person in people.values():
        l, f = _finish(person, "formal")
        parts = list(f.shirt())
        assert sum(n == "thread" for n, v, t in parts) >= 11
        assert _sizes(parts, "placket", 1)[0, 0] == pytest.approx(.033)
        assert np.allclose(_sizes(parts, "chest pocket", 1), [.110, .130], atol=.002)
        assert np.allclose(_sizes(parts, "sleeve placket", 2), [.018, .106])
        assert _sizes(parts, "box pleat", 1)[0, 0] == pytest.approx(.038)
        assert any(name == "locker loop" for name, *_ in parts)
        assert sum(name == "point button" for name, *_ in parts) == 2
        buttons = [v for name, v, _ in parts if name == "button"]
        assert len(buttons) == 9
        assert all(.010 <= np.ptp(v[:, 0]) <= .011 for v in buttons[:6])
        assert np.allclose(np.diff([v[:, 1].mean() for v in buttons[:6]]), -.09, atol=.012)
        # The last two front lines are inset 6 mm from the folded edges.
        x = next(v for n, v, t in parts if n == "placket")[:, 0].mean()
        stitches = np.array(f.stitches())[:, 2]
        placket = stitches[stitches[:, 2] > .0019]
        assert len(placket) > 180 and np.allclose(abs(placket[:, 0] - x), .0105)
        assert all(np.isclose(np.ptp(v[:, 2]), .0024) for v in buttons[:6])
        parts = list(l.details())
        assert len([v for n, v, t in parts if n == "leg cuff"]) == 4
        assert np.allclose(_sizes(parts, "leg welt", 4)[:, 0], .128)
        assert np.allclose(_sizes(parts, "leg pleat", 2)[:, 1], .142)
        assert all(len(t) for n, v, t in parts if n == "leg loop")


def test_jeans_and_tube_tee(people):
    for person in people.values():
        l, f = _finish(person, "everyday")
        parts = list(l.details())
        assert np.allclose(_sizes(parts, "leg patch", 2)[:, 0], .136)
        coin = _sizes(parts, "leg coin", 1)[0]
        assert .050 < coin[0] < .067 and .070 < coin[1] < .074
        mouth = next(v for n, v, t in parts if n == "leg coin").reshape(24, -1, 3)[-1]
        assert np.ptp(mouth[:, 0]) == pytest.approx(.053)
        tack = next(v for n, v, t in parts if n == "waist button")
        assert np.ptp(tack[:, 0]) == pytest.approx(.016)
        assert np.ptp(tack[:, 2]) == pytest.approx(.003)
        assert np.allclose(_sizes(parts, "leg loop", 5), [.012, .036])
        assert sum(n == "rivet" for n, *_ in parts) == 4
        assert sum(n == "waist button" for n, *_ in parts) == 1
        assert sum(len(t) for _, _, t in parts) > sum(len(t) for _, _, t in l.details(False))
        for g, rows in [(l, [.010, .012]), (f, [.020, .024])]:
            hem = g.flat[g.piece == 0, 1].min()
            assert np.allclose([line[:, 1].min() - hem for k, line in g.lines() if k == 0], rows, atol=.001)
        rib = [v for n, v, t in f.details() if n == "rib"]
        assert len(rib) == 2
        for v in rib:
            assert abs(v[:, 2]).max() < .002
            lo, hi = v.reshape(9, -1, 3)[[0, -1]]
            assert .018 < np.median(np.linalg.norm(hi - lo, axis=1)) < .023


def test_sateen_fatigues(people):
    for person in people.values():
        l, f = _finish(person, "streetwear")
        parts = list(l.details())
        front = _sizes(parts, "leg utility", 2)
        assert (front[:, 0] > .13).all() and np.allclose(front[:, 1], .234)
        assert np.allclose(_sizes(parts, "leg cargo", 2)[:, 1], .168)
        assert np.allclose(_sizes(parts, "leg flap", 2)[:, 1], .0565, atol=.002)
        assert sum(n == "flap button" for n, *_ in parts) == 2
        _sizes(list(f.details()), "rib", 2)


def test_track_binding_and_split(people):
    for person in people.values():
        l, f = _finish(person, "athletic")
        parts = list(l.details())
        assert np.allclose(_sizes(parts, "elastic", 2)[:, 1], .03)
        assert sum(n == "cord" for n, *_ in parts) == 2
        assert np.allclose(_sizes(parts, "binding", 4)[:, 1], .064)
        assert 0 < l.show.sum() < len(l.tri)
        for grid in l.tape.values():
            assert np.allclose(np.linalg.norm(grid[-1, 1:] - grid[0, 1:], axis=1), .009)
        _sizes(list(f.details()), "binding", 6)
        f.chest_band = True
        assert _sizes(list(f.details()), "chest band", 1)[0, 1] == pytest.approx(.044)
        f.chest_band = False
        assert not any(n == "chest band" for n, *_ in f.details())


def test_chest_band_reaches_both_armholes(people):
    def section(points, y):
        a, b = points, np.roll(points, 1, axis=1)
        cross = (a[:, :, 1] > y) != (b[:, :, 1] > y)
        x, h = a[cross].T[:2]
        dx, dh = (b[cross] - a[cross]).T[:2]
        edges, count = np.unique(np.round(x + dx * (y - h) / dh, 8), return_counts=True)
        return edges[count == 1]

    for person in people.values():
        _, f = _finish(person, "athletic")
        f.chest_band = True
        _, v, tri = next(item for item in f.details() if item[0] == "chest band")
        front = f.flat_tri[f.piece[f.flat_tri[:, 0]] == f.names.index("tee front")]
        for y in v[:, 1].min() + np.linspace(.0001, .0439, 25):
            np.testing.assert_allclose(section(v[tri], y), section(f.flat[front], y), atol=1e-7)


def test_boxy_hem_stops_at_high_hip(people):
    from geosky.people.dressing.dress import cut
    from geosky.people.dressing.finish import Finished
    for person in people.values():
        _, (tee,) = cut(person, ("oversized",), .02)
        a = tee.arrays()
        body, joints = person.pose("stand")
        d = {"tee_" + k: v for k, v in a.items()}
        d.update(tee_style="oversized", tee_v=a["start"],
                 body_v=body, identity=person.identity, rotations=person.rotations(person.named("stand")))
        f = Finished(d, "tee")
        rim = f.new[(f.piece < 2) & (f.hem_flat == 0)]
        below = joints[person.J["spine_1"], 2] - f.v[rim, 2]
        assert .04 < np.percentile(below, 5) <= np.percentile(below, 95) < .07


def test_small_folds_run_across_the_shortened_edges():
    from geosky.people.dressing.finish import Finished, _sheet
    # Press the right half of a rectangle together along the weft.
    u, h = np.meshgrid(np.arange(33) * .014, np.arange(25) * .014)
    _, uv, tri = _sheet("", np.stack([u, h], 2))
    x, y = uv.T
    v = np.c_[x - .13 * np.maximum(0., x - .224), y, x * 0]
    d = dict(tee_v=v, tee_tri=tri, tee_uv=uv, tee_ties=np.empty((0, 2), int),
             tee_seam=np.empty(0, int), tee_seam_names=np.array([], str),
             tee_piece_names=["panel"], tee_piece=np.zeros(len(v), int),
             tee_border=(x == 0) | (y == 0) | (x == x.max()) | (y == y.max()))
    flat = Finished(d, "tee", rounds=2, folds=0)
    cloth = Finished(d, "tee", rounds=2)
    reference = Finished({k.replace("tee_", "panel_"): value for k, value in d.items()}, "panel", rounds=2)
    assert np.array_equal(flat.v, reference.v) and np.array_equal(flat.tri, reference.tri)
    assert np.array_equal(flat.v[:, 2], np.zeros(len(flat.v)))
    assert np.array_equal(flat.v[:, :2], cloth.v[:, :2])
    z = cloth.v[:, 2]
    assert .0004 < abs(z).max() < .001
    assert z[flat.v[:, 0] > .26].std() > 2 * z[flat.v[:, 0] < .16].std()
    a, b = cloth.tri[:, :2].T
    dx, dy = abs(flat.v[b] - flat.v[a])[:, :2].T
    dz = abs(z[b] - z[a])
    assert dz[dy < 1e-8].mean() > 2 * dz[dx < 1e-8].mean()


def test_tuck_follows_the_band_and_leaves_the_cuffs_free(people):
    from geosky.people.dressing.dress import cut
    from geosky.people.dressing.finish import Finished
    person = people["woman"]
    _, pair = cut(person, ("tailored", "shirt"), .02)
    d = dict(body_v=person.pose("sew")[0], body_skin=person.skin)
    for item, g, style in zip(pair, ("trousers", "tee"), ("tailored", "shirt")):
        a = item.arrays()
        d.update({g + "_" + k: value for k, value in a.items()})
        d[g + "_v"], d[g + "_style"] = a["start"], style
    legs, top = (Finished(d, g, rounds=1) for g in ("trousers", "tee"))
    before = top.v.copy()
    top.tuck(legs)
    torso = np.repeat(top.piece[top.flat_tri[:, 0]] < 2, 4)
    sleeves = np.unique(top.tri[~torso])
    assert top.show[~torso].all() and np.array_equal(before[sleeves], top.v[sleeves])
    assert not top.show.all()
    assert top.v[top.tri[torso & top.show], 2].min() > legs.v[:, 2].max() - .07
    assert all(top.outside(v)[tri].any(1).all() for _, v, tri in top.shirt(False))
    legs.belt = True
    trim = list(legs.details(False))
    assert sum(name == "buckle" for name, *_ in trim) == 2
    assert sum(name == "leg loop" for name, *_ in trim) == 5
    belt, = [v.reshape(11, -1, 3) for name, v, tri in trim if name == "belt"]
    height = np.linalg.norm(belt[-1] - belt[0], axis=1)
    assert .026 < np.median(height) < .034
    assert np.allclose(height, .030)


def test_belt_uses_the_shoe_dye_and_fold_strength_is_for_finishing():
    from geosky.people.dressing.colors import choose, DYES
    for outfit in ("formal", "suit"):
        legs = [choose(outfit, seed, {"shoes": "tan", "folds": 0})[0]["tailored"] for seed in range(12)]
        assert {leg.get("belt") for leg in legs} == {None, DYES["tan"]}
        assert all(leg["folds"] == 0 for leg in legs)
