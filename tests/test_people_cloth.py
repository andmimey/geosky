"""The cloth solver on small problems with known answers: how far cloth stretches and bends under its own weight, that
it stays off the body and out of itself, that seams close, and that the same input gives the same bytes."""

import numpy as np
import pytest

from geosky import native
from geosky.people import cloth

compiled = pytest.mark.skipif(native.core is None, reason=f"the compiled core is {native.state}")
G = 9.8


def sheet(wide, long, edge):
    """A flat piece: pattern coordinates and triangles, its diagonals turned to and fro."""
    a, b = round(wide / edge), round(long / edge)
    u, v = np.meshgrid(np.linspace(0, wide, a + 1), np.linspace(0, long, b + 1))
    at = np.arange((a + 1) * (b + 1)).reshape(b + 1, a + 1)
    p, q, r, s = at[:-1, :-1].ravel(), at[:-1, 1:].ravel(), at[1:, 1:].ravel(), at[1:, :-1].ravel()
    turn = (np.add.outer(np.arange(b), np.arange(a)).ravel() % 2 == 0)[:, None]
    one = np.where(turn, np.c_[p, q, r], np.c_[p, q, s])
    two = np.where(turn, np.c_[p, r, s], np.c_[q, r, s])
    return np.c_[u.ravel(), v.ravel()], np.vstack([one, two])


def ball(radius, n=24):
    """A closed sphere around the origin."""
    turn, rise = np.arange(2 * n) * np.pi / n, np.linspace(-np.pi / 2, np.pi / 2, n + 1)[1:-1]
    ring = np.array([(np.cos(r) * np.cos(t), np.cos(r) * np.sin(t), np.sin(r)) for r in rise for t in turn])
    m, tri = 2 * n, []
    for k in range(n - 2):
        for i in range(m):
            a, b = k * m + i, k * m + (i + 1) % m
            tri += [(a, b, b + m), (a, b + m, a + m)]
    low, high, last = len(ring), len(ring) + 1, (n - 2) * m
    tri += [((i + 1) % m, i, low) for i in range(m)] + [(last + i, last + (i + 1) % m, high) for i in range(m)]
    return radius * np.vstack([ring, [[0, 0, -1], [0, 0, 1]]]), np.array(tri)


def solve(uv, tri, start, seconds=1.0, ties=(), pinned=None, body=None, young=2000.0, bend=1.0, sew=0.0, limit=0.0, params=None, more=None):
    """One garment called "cloth", with its weight from the moment the seams are closed."""
    arrays = {"cloth_uv": uv, "cloth_tri": tri, "cloth_start": start, "cloth_ties": np.array(ties, int).reshape(-1, 2), "times": np.array([0.0, seconds])}
    if pinned is not None:
        arrays["cloth_pinned"] = pinned
    if body is not None:
        arrays.update(body=np.array([body[0], body[0]]), body_tri=body[1])
    arrays.update(more or {})
    job = {"garments": [{"name": "cloth", "param": {"young-mod": young, "bend": bend, "friction": 0.3, "shear-scale": 0.5, "strain-limit": limit}}],
           "timeline": {"gravity": [[sew, 0.0], [sew + 0.05, -G]], "stitch-closing": [[0.0, 1.0], [sew, 0.0]] if sew else [[0.0, 0.0]],
                        "stitch-join-time": sew + 0.05, "garments": {"cloth": {"friction": [[0.0, 0.3]], "bend": [[0.0, bend]]}}}}
    worn, report = cloth.drape(arrays, job, {"threads": 4, **(params or {})})
    return worn["cloth"], report


@compiled
@pytest.mark.parametrize("young", [2000.0, 20000.0])
def test_hanging_cloth_stretches_as_its_material(young):
    uv, tri = sheet(0.06, 0.6, 0.012)
    x, _ = solve(uv, tri, np.c_[uv[:, 0], 0 * uv[:, 0], uv[:, 1]], pinned=uv[:, 1] > 0.599, young=young, seconds=1.5)
    assert -x[:, 2].min() == pytest.approx(G * 0.6 ** 2 / (2 * young), rel=0.15)


def bending(uv, tri):
    """The matrix K with energy z'Kz / 2 for a nearly flat sheet of bending stiffness 1, written down independently: the
    curvature at each inner edge from the slopes on both its sides."""
    area = 0.5 * np.abs(np.linalg.det(uv[tri[:, 1:]] - uv[tri[:, :1]]))
    slope = np.linalg.inv(np.dstack([np.ones((len(tri), 3)), uv[tri]]))[:, 1:]             # (faces, xy, corners)
    sides, rows = {}, []
    for t, f in enumerate(tri):
        for a, b in zip(f, np.roll(f, -1)):
            sides.setdefault((min(a, b), max(a, b)), []).append(t)
    for (a, b), faces in sides.items():
        if len(faces) == 2:
            row, along = np.zeros(len(uv)), uv[b] - uv[a]
            for t, sign in zip(faces, (1, -1)):
                np.add.at(row, tri[t], sign * (np.array([-along[1], along[0]]) @ slope[t]))
            rows.append(row / np.sqrt(area[faces].sum()))
    return np.array(rows).T @ np.array(rows), np.bincount(tri.ravel(), np.repeat(area / 3, 3), len(uv))


def test_bending_of_a_cylinder():
    """The energy of a sheet rolled up with radius 1/c is B c^2 / 2 for each square meter; inside, away from the edges."""
    uv, tri = sheet(0.48, 0.48, 0.016)
    z = 0.5 * uv[:, 0] ** 2
    K, _ = bending(uv, tri)
    assert z @ K @ z == pytest.approx(0.48 ** 2, rel=0.08)


@compiled
def test_cloth_sinks_as_its_bending_stiffness_says():
    """A strip clamped at one end sinks as far as the same mesh solved directly, as a linear system."""
    uv, tri = sheet(0.06, 0.072, 0.012)
    held = uv[:, 1] < 0.0121
    stiff = G * 0.06 ** 4 / (8 * 0.004)
    K, weight = bending(uv, tri)
    z = np.zeros(len(uv))
    z[~held] = np.linalg.solve(stiff * K[~held][:, ~held], -G * weight[~held])
    x, _ = solve(uv, tri, np.c_[uv, 0 * uv[:, 0]], pinned=held, bend=stiff / cloth.RULES["bend"], seconds=1.5)
    end = uv[:, 1] > 0.0719
    assert x[end, 2].mean() == pytest.approx(z[end].mean(), rel=0.05)


@compiled
def test_cloth_on_a_ball_stays_out_of_it_and_of_itself():
    uv, tri = sheet(0.4, 0.4, 0.016)
    body = ball(0.1)
    x, report = solve(uv, tri, np.c_[uv - 0.2, np.full(len(uv), 0.11)], body=body)
    assert report["inside_body"] == report["cloth_through_cloth"] == report["cloth_through_skin"] == 0
    far = native.core.cloth_outside(x, body[0], body[1])
    assert cloth.RULES["clearance"] - 0.0005 < far.min() < cloth.RULES["clearance"] + 0.0005      # it lies on the ball
    assert x[:, 2].min() < -0.03                                                                  # and hangs down around it
    assert report["speed_mm_s_most"] < 10.0


@compiled
def test_seams_close_and_hold():
    """Two squares side by side, 4 cm apart, sewn together; the one is held, the other hangs from it."""
    uv, tri = sheet(0.12, 0.12, 0.012)
    n = len(uv)
    both, faces = np.vstack([uv, uv + (0.2, 0)]), np.vstack([tri, tri + n])
    start = np.vstack([np.c_[uv[:, 0], 0 * uv[:, 0], uv[:, 1]], np.c_[uv[:, 0], 0 * uv[:, 0], uv[:, 1] - 0.16]])
    ties = np.c_[np.flatnonzero(uv[:, 1] < 1e-9), n + np.flatnonzero(uv[:, 1] > 0.1199)]
    x, report = solve(both, faces, start, ties=ties, pinned=np.r_[uv[:, 1] > 0.1199, np.zeros(n, bool)], sew=0.4, seconds=1.2)
    assert report["gap_before_joining_mm"] < 0.1 and report["seam_gap_mm"] == 0.0
    assert -x[:, 2].min() == pytest.approx(0.12, abs=0.002)


def wall(y, thick):
    """A closed box 0.4 m wide and 0.3 m high whose one side is at ``y``."""
    p = np.array([(a, b, c) for a in (-0.2, 0.2) for b in sorted((y, y + thick)) for c in (-0.3, 0.0)])
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return p, np.array([t for a, b, c, d in q for t in ((a, b, c), (a, c, d))])


@compiled
def test_layers_pinched_between_two_walls_come_to_rest():
    """Two layers that hang from above, and walls that close to 5 mm where the layers would need 7. Nothing gives way there, so any
    force that is carried on without limit, or any overlap that is turned into speed, grows until the cloth flies off."""
    uv, tri = sheet(0.2, 0.3, 0.012)
    n, times = len(uv), np.array([0.0, 0.3, 0.6, 2.0])
    layer = lambda y: np.c_[uv[:, 0] - 0.1, np.full(n, y), uv[:, 1] - 0.2]
    frames = [np.vstack([wall(-y, -0.05)[0], wall(y, 0.05)[0]]) for y in (0.02, 0.02, 0.0025, 0.0025)]
    faces = wall(0.0, 1.0)[1]
    arrays = {"cloth_uv": np.vstack([uv, uv + (0.5, 0)]), "cloth_tri": np.vstack([tri, tri + n]), "cloth_start": np.vstack([layer(-0.004), layer(0.004)]),
              "cloth_ties": np.zeros((0, 2), int), "cloth_pinned": np.tile(uv[:, 1] > 0.299, 2), "body": np.array(frames), "body_tri": np.vstack([faces, faces + 8]), "times": times}
    x, report = solve(arrays["cloth_uv"], arrays["cloth_tri"], arrays["cloth_start"], more=arrays)
    assert np.isfinite(x).all()
    assert report["finished"], report["why"]
    assert report["settled_again"] == 0 and report["moves_on_mm_most"] < cloth.RULES["stays"]


@compiled
def test_same_input_same_bytes():
    uv, tri = sheet(0.3, 0.3, 0.02)
    start = np.c_[uv - (0.13, 0.17), np.full(len(uv), 0.11)]
    one, *others = (solve(uv, tri, start, body=ball(0.1, 12), seconds=0.4, params={"threads": k})[0].tobytes() for k in (1, 3, 8, 8))
    assert all(o == one for o in others)


@compiled
def test_a_job_that_cannot_succeed_is_called_unfinished():
    """A tube is sewn around a ball that is far too thick for it."""
    uv, tri = sheet(0.24, 0.06, 0.012)
    body, turn = ball(0.1), 2 * np.pi * uv[:, 0] / 0.24
    start = np.c_[0.16 * np.cos(0.9 * turn), 0.16 * np.sin(0.9 * turn), uv[:, 1] - 0.03]
    ties = np.c_[np.flatnonzero(uv[:, 0] < 1e-9), np.flatnonzero(uv[:, 0] > 0.2399)]
    _, report = solve(uv, tri, start, ties=ties, body=body, sew=0.3, seconds=0.8, limit=0.1)
    assert report["finished"] is False and report["why"]


@compiled
def test_a_good_job_is_called_finished():
    uv, tri = sheet(0.06, 0.3, 0.012)
    _, report = solve(uv, tri, np.c_[uv[:, 0], 0 * uv[:, 0], uv[:, 1]], pinned=uv[:, 1] > 0.299)
    assert report["finished"] is True and report["why"] == ""


@compiled
@pytest.mark.parametrize("harm, words", [
    (lambda a: a.update(cloth_uv=np.vstack([a["cloth_uv"], [9, 9]]), cloth_start=np.vstack([a["cloth_start"], [9, 9, 9]])), "belong to no triangle"),
    (lambda a: a["cloth_uv"].__setitem__((slice(None), 1), 0.0), "without area"),
    (lambda a: a.update(cloth_ties=np.array([[0, 10 ** 6]])), "ties name vertices"),
    (lambda a: a["cloth_start"].__setitem__((3, 1), np.nan), "not finite"),
    (lambda a: a["cloth_start"].__setitem__((slice(None), 2), 0.0), "inside the body"),
    (lambda a: a["cloth_start"].__setitem__(slice(0, 2), [(0.033, 0.027, 0.15), (0.033, 0.027, 0.12)]), "starts crossed"),
    (lambda a: a.pop("cloth_tri"), "lacks cloth_tri")])
def test_a_job_that_cannot_work_is_refused_in_words(harm, words):
    uv, tri = sheet(0.2, 0.2, 0.02)
    body = ball(0.1, 12)
    arrays = {"cloth_uv": uv, "cloth_tri": tri, "cloth_start": np.c_[uv - 0.1, np.full(len(uv), 0.13)], "cloth_ties": np.zeros((0, 2), int),
              "times": np.array([0.0, 0.1]), "body": np.array([body[0], body[0]]), "body_tri": body[1]}
    job = {"garments": [{"name": "cloth", "param": {"young-mod": 2000.0, "bend": 1.0, "friction": 0.3}}]}
    assert cloth.problems(arrays, job) == []
    harm(arrays)
    with pytest.raises(ValueError, match=words):
        cloth.drape(arrays, job)


def test_joined_vertices_get_one_number():
    group = cloth.join(6, np.array([[0, 3], [3, 5], [1, 2]]))
    assert group[0] == group[3] == group[5] and group[1] == group[2] and len(set(group)) == 3


def test_says_what_is_missing(monkeypatch):
    monkeypatch.setattr(native, "core", None)
    with pytest.raises(RuntimeError, match="compiled core"):
        cloth.drape({}, {})
