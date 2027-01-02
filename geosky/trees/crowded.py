"""How a tree of any species grows when it has come up among others. Pure Python.

A species preset is a tree with room: leaves to the ground, a broad crown, a stout trunk. In a wood the same species is a pole
with a crown on top. Its side branches die in the shade before they get thick, the crown stays as narrow as the gap it holds, and
the leader goes straight for the light. Not all trees of a wood fare alike either. A few dominate, most hold their place, and some
hang on thin and low in the shade of the rest; that place is the ``rank`` of a tree, 1 for the tallest down to 0.

In a spec a single tree asks for it with ``"grown_in": "forest"`` and, if wanted, ``"rank"`` and ``"room"``. Whole woods
(wood.py) are made of such trees.
"""

from __future__ import annotations

import math

#: what a tree can have grown up in
PLACES = ("open", "forest")
#: rank and room (meters between it and its neighbors) of a tree that does not name them
RANK, ROOM = 0.75, 6.5
#: the highest crown base that the growth parameters allow, in meters
CLEAR = 30.0


def height(own: dict, age: float) -> float:
    """About how tall a tree with growth parameters ``own`` is at ``age``, in meters."""
    top, fast = float(own.get("max_height", 25.0)), float(own.get("shoot_length", 0.5))
    return top * (1.0 - math.exp(-1.15 * fast * max(age, 0.0) / top))


def params(own: dict, age: float, rank: float = RANK, room: float = ROOM) -> dict:
    """The growth parameters that a crowded tree has in place of those of its species, ``own``.

    ``rank`` is how it has fared, 0 to 1, and ``room`` the distance in meters at which its neighbors stand.
    """
    rank = min(max(float(rank), 0.0), 1.0)
    side = float(own.get("side_vigor", 0.8))
    out = {"max_height": round(float(own.get("max_height", 25.0)) * (0.69 + 0.36 * rank), 1),
           "shoot_length": round(float(own.get("shoot_length", 0.5)) * (0.76 + 0.32 * rank), 3),
           "reach": round(min(0.5 * room * (0.72 + 0.5 * rank), 1.5 * float(own.get("reach", 6.0))), 2)}
    tall = height({**own, **out}, age)
    out.update(
        # the boughs below the roof of the wood are gone, and what is left of them is dropped as soon as it is shaded
        clear_trunk=round(min(max(0.48 * tall, float(own.get("clear_trunk", 0.0))), CLEAR), 1),
        shed_threshold=round(min(float(own.get("shed_threshold", 0.15)) + 0.16, 0.34), 2),
        shed_patience=2,
        epicormic=0.0,
        # one straight leader; a crown that fills its small space
        leader_upward=max(float(own.get("leader_upward", 2.0)), 4.0),
        tip_abortion=0.0 if side < 0.55 else min(float(own.get("tip_abortion", 0.02)), 0.02),
        phototropism=min(float(own.get("phototropism", 0.6)), 0.35),
        side_vigor=round(min(max(side * 1.2, 0.42), 0.62), 2) if side < 0.55 else round(min(side, 0.62), 2),
        crook=min(float(own.get("crook", 0.1)), 0.12),
        # a slender trunk
        pipe_exponent=round(float(own.get("pipe_exponent", 2.4)) + 0.13, 2) if side < 0.55 else min(float(own.get("pipe_exponent", 2.4)), 2.25),
        girth_gain=round(0.875 * float(own.get("girth_gain", 0.06)), 3),
        ground_clearance=0.0)
    if own.get("side_vigor_mature") is not None:
        out["side_vigor_mature"] = round(min(float(own["side_vigor_mature"]), 0.8), 2)
    if own.get("twig_vigor") is not None:
        out["twig_vigor"] = round(min(float(own["twig_vigor"]) + 0.12, 0.95), 2)
    return out


def apply(spec: dict, own: dict, age: float) -> dict:
    """The growth parameters of a tree entry: those of its species, changed by where it grew up, and last what it names itself."""
    place = spec.get("grown_in", "open")
    if place not in PLACES:
        raise ValueError(f"unknown grown_in {place!r}; known: {', '.join(PLACES)}")
    changed = params(own, age, spec.get("rank", RANK), spec.get("room", ROOM)) if place == "forest" else {}
    return {**own, **changed, **spec.get("params", {})}


def sapling(own: dict, tall: float, rng) -> tuple[int, dict]:
    """Age and growth parameters, in place of those of its species ``own``, of a small tree about ``tall`` meters high that waits in the shade of a wood."""
    conifer = float(own.get("side_vigor", 0.8)) < 0.55
    fast = float(own.get("shoot_length", 0.5)) * (0.45 if conifer else 0.75)
    top = max(1.6 * tall, 2.0)
    age = max(round(-math.log(1.0 - min(tall / top, 0.9)) * top / (1.15 * fast)), 4)
    out = {"max_height": round(top, 1), "shoot_length": round(fast, 3), "epicormic": 0.0, "irregularity": round(float(rng.uniform(0.5, 0.65)), 2), "ground_clearance": 0.1,
           # what it has it keeps, as little as that is
           "shed_threshold": round(min(float(own.get("shed_threshold", 0.15)), 0.06), 2)}
    if conifer:
        out.update(reach=round(0.42 * tall, 2), clear_trunk=0.3, side_vigor=0.62, twig_vigor=0.6, node_spacing=round(max(1.25 * float(own.get("node_spacing", 0.1)), 0.13), 3), budbreak=0.6, pipe_exponent=2.6, tip_radius=0.0018, girth_gain=0.045,
                   sag=min(float(own.get("sag", 1.0)), 1.2))
    else:
        # long bent stems that reach for the light, with leaves in flat layers
        node = max(float(own.get("node_spacing", 0.1)), 0.14) * (1.2 if own.get("phyllotaxis") == "opposite" else 1.0)
        out.update(reach=round(0.6 * tall, 2), clear_trunk=round(0.22 * tall, 1), shade_plagiotropy=0.8, shade_avoidance=0.6, budbreak=0.36, node_spacing=round(node, 3),
                   side_vigor=round(min(float(own.get("side_vigor", 0.8)), 0.8), 2), side_vigor_mature=round(min(float(own.get("side_vigor_mature") or 0.9), 0.9), 2), crook=0.12, lean=round(float(rng.uniform(4.0, 24.0))),
                   lean_azimuth=round(float(rng.uniform(0.0, 360.0))))
    return age, out
