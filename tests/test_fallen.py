"""Fallen trunks, shed branchlets and ferns on the floor of a wood. No Blender."""

from types import SimpleNamespace

import numpy as np
import pytest

from geosky.ground import fallen, ferns
from geosky.ground import forest_floor as floors
from geosky.spacing import keep_apart

TREES = [floors.Trunk(2.0, 6.0, 0.9, 4.0, "coast_redwood", True), floors.Trunk(-3.0, 9.0, 0.5, 3.0, "coast_redwood", True)]


def _view(x=0.0, y=0.0):
    """A camera at eye height that looks north."""
    return SimpleNamespace(place=np.array([x, y, 1.5]), turn=np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), width=0.6, shift=(0.0, 0.0))


def _lay(spec, trees=TREES, views=None, seed=3):
    return fallen.lay(floors.Floor(floors.resolve(spec), trees, seed), [_view()] if views is None else views)


def _places(found):
    return np.column_stack([found["x"], found["y"]])


def test_only_the_redwood_floor_has_them_by_itself():
    for name in floors.PRESETS:
        laid = _lay(name)
        assert (len(laid["logs"]) > 0) == (len(laid["ferns"]["x"]) > 0) == (len(laid["branchlets"]["x"]) > 0) == (name == "redwood"), name


def test_nothing_lies_in_a_trunk():
    laid = _lay({"preset": "redwood", "logs": 300.0, "fern_drifts": 1.0, "ferns": 2.0})
    for name in ("branchlets", "ferns"):
        xy = _places(laid[name])
        assert len(xy) > 50
        for t in TREES:
            assert np.hypot(xy[:, 0] - t.x, xy[:, 1] - t.y).min() > 0.9 * t.radius, name
    assert laid["logs"]
    for log in laid["logs"]:
        for t in TREES:
            assert fallen.gap(log, np.array([[t.x, t.y]]))[0] >= t.radius + log["radius"]
        assert fallen.gap(log, np.zeros((1, 2)))[0] >= 2.0, "no trunk over the camera"
        assert fallen.gap(log, _places(laid["ferns"])).min() > 0.8 * log["radius"], "and no fern inside a trunk"


def test_the_trunk_you_ask_for_lies_where_you_say():
    laid = _lay({"preset": "beech_wood", "fallen": [{"at": [3.0, 12.0], "bearing": 90.0, "length": 10.0}]})
    assert len(laid["logs"]) == 1
    a, b = fallen.ends(laid["logs"][0])
    assert np.allclose(a, [-2, 12]) and np.allclose(b, [8, 12])
    with pytest.raises(ValueError, match="needs \"at\""):
        _lay({"preset": "beech_wood", "fallen": [{"length": 3}]})


def test_they_stay_where_they_are_when_the_camera_moves():
    one, two = (_lay("redwood", views=[_view(x)]) for x in (0.0, 0.4))
    a, b = ({tuple(p) for p in _places(laid["branchlets"]).round(6)} for laid in (one, two))
    assert len(a & b) > 0.7 * len(a)
    near = [log for log in one["logs"] if np.hypot(*log["at"]) < 50.0]
    assert near and all(log in two["logs"] for log in near)


def test_ferns_keep_together_and_have_room():
    laid = _lay({"preset": "redwood", "ferns": 1.0, "logs": 0.0}, trees=[])["ferns"]
    xy, size = _places(laid), laid["size"]
    assert len(xy) > 200
    gaps = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) + 99 * np.eye(len(xy))
    assert (gaps >= 0.3 * (size[:, None] + size[None]) - 1e-9).all()


@pytest.mark.parametrize("share", [0.1, 0.35, 0.7])
def test_drifts_cover_the_share_of_the_ground_asked_for(share):
    x, y = np.random.default_rng(1).uniform(-150, 150, (2, 20000))
    assert fallen.drifts(x, y, share, 5).mean() == pytest.approx(share, abs=0.06)


def test_a_fern_is_a_crown_of_fronds_with_dead_ones_below():
    f = ferns.fern(np.random.default_rng(1))
    v, t = f["verts"], f["tris"]
    assert t.max() < len(v) and len(f["kind"]) == len(t) and len(f["color"]) == len(v)
    assert set(np.unique(f["kind"])) == {ferns.GREEN, ferns.DEAD}
    assert 1.0 < np.ptp(v[:, 0]) < 2.2 and 0.35 < v[:, 2].max() < 1.1 and v[:, 2].min() > -0.5
    top = v[t[f["kind"] == ferns.GREEN]][:, :, 2].mean()
    assert v[t[f["kind"] == ferns.DEAD]][:, :, 2].mean() < 0.6 * top
    assert np.ptp(ferns.fern(np.random.default_rng(1), 0.5)["verts"][:, 0]) == pytest.approx(0.5 * np.ptp(v[:, 0]))


def test_keep_apart_leaves_each_its_room():
    rng = np.random.default_rng(3)
    places, room = rng.uniform(0, 20, (900, 2)), rng.uniform(0.5, 3.0, 900)
    kept = keep_apart(places, room, taken=[[10.0, 10.0]], taken_room=6.0)
    xy, r = places[kept], room[kept]
    gap = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) + 99 * np.eye(len(xy))
    assert (gap >= 0.5 * (r[:, None] + r[None]) - 1e-9).all()
    assert (np.hypot(*(xy - 10.0).T) >= 0.5 * (r + 6.0) - 1e-9).all()
    for i in np.nonzero(~kept)[0][::40]:
        near = np.hypot(*(xy - places[i]).T) < 0.5 * (r + room[i])
        assert near.any() or np.hypot(*(places[i] - 10.0)) < 0.5 * (room[i] + 6.0), "nothing is refused that had room"


def test_a_fallen_trunk_is_uneven_and_torn_at_its_ends():
    a = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    s = np.linspace(0.0, 10.0, 60)
    line = np.column_stack([s, np.zeros(60), np.full(60, 0.3)])
    ring = 0.3 * np.column_stack([np.zeros(24), np.cos(a), np.sin(a)])
    verts = (line[:, None] + ring[None]).reshape(-1, 3)
    out = fallen.weathered(verts, line, np.full(60, 0.3), 4).reshape(60, 24, 3)
    away = np.linalg.norm(out[5:-5, :, 1:] - [0.0, 0.3], axis=2)
    assert 0.01 < away.std() < 0.05 and 0.2 < away.min() and away.max() < 0.4
    assert out[0, :, 0].min() > -0.01 and np.ptp(out[0, :, 0]) > 0.08, "splinters of every length"
    assert out[-1, :, 0].max() < 10.01 and np.ptp(out[-1, :, 0]) > 0.08
    assert np.allclose(out[5:-5, :, 0], verts.reshape(60, 24, 3)[5:-5, :, 0]), "the rest keeps its place along the trunk"
