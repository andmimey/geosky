"""Turn a tree skeleton into a surface mesh and a set of twig placements. Pure numpy.

Every axis (a trunk or branch followed from its base to its tip) becomes one tube. The number
of sides of a tube follows its thickness, and where that number changes the two rings are
zipped together with triangles, so the surface has no holes. A side branch starts at the
centerline of its parent, swells into a collar where it emerges, and ends in a cap.

The mesh carries what a procedural bark shader needs:

``gs_rest``    position in "straightened branch" space, in meters: x and y go around the
               girth at the true radius, z runs along the branch. Three-dimensional noise
               looked up here has no seam and keeps a constant real-world scale.
``gs_radius``  branch radius in meters at that point.
``gs_age``     age of the wood in years.
``gs_branch``  a random number per branch, 0 to 1.
``gs_order``   branching order (0 on the trunk).
``gs_light``   fraction of sky light the spot receives, 0 to 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..paramset import P as _P, ParamSet
from .topology import Topology, unit_hash

UP = np.array([0.0, 0.0, 1.0])


def P(default, lo=None, hi=None, doc: str = "", group: str = "mesh", choices=None):
    return _P(default, lo, hi, doc, group, choices)


@dataclass
class MeshParams(ParamSet):
    trunk_sides: int = P(20, 6, 96, "Sides of the trunk where it is thickest. 12 is enough for a tree in the distance; 48 and more for a close-up of the bole.")
    twig_sides: int = P(4, 3, 12, "Sides of the thinnest twigs. 3 for forests seen from far off, 6 where twigs are seen against the sky up close.")
    side_falloff: float = P(0.55, 0.0, 1.0, "How the number of sides follows thickness, from trunk_sides down to twig_sides. 1 gives a branch half as thick half the sides; 0 gives every branch as many sides as the trunk.")
    bends: int = P(1, 1, 8, "Pieces that the wood between two nodes is drawn in, along a smooth curve through both. 1 draws one straight piece, and a thin twig turns a sharp corner at every node, like bent wire. That does not show in a whole tree. 4 to 6 suit a branch seen from a few meters away. The mesh grows by the same factor.")
    shed: float = P(0.0, 0.0, 6.0, "Growing tips that a thin branch must have for each meter of its bare wood; one with fewer is not drawn, and its leaves go with it. An old oak drops such twigs of its own accord. 0 draws all of them. Look up from under an old crown and long bare whips with a few leaves at the end stand against the sky. In an oak of 140 years 1 takes a fifth of the thin wood and 1.5 half of it. Nothing grows differently, so trunk and limbs stay as they are.")
    shed_wood: float = P(0.012, 0.001, 0.1, "Radius in meters up to which a branch counts as thin for shed.")
    wither: float = P(0.0, 0.0, 0.3, "Share of the year over which dead twigs and branches shrink away before the day on which they come off, for pictures that follow each other through a year. At 0 each is there in one picture and gone in the next, which is a jump up close. 0.1 is five weeks. It needs a season given as a time of year.")
    collar: float = P(0.45, 0.0, 1.5, "Swelling of a branch where it leaves its parent. 0 is a plain cylinder; 0.5 gives a visible branch collar.")
    flare: float = P(1.5, 1.0, 4.0, "How much wider the trunk is at the ground than at breast height, from root buttressing.")
    flare_height: float = P(0.5, 0.05, 4.0, "Height in meters over which the root flare fades into the trunk. As a guide use about twice the trunk radius.")
    flare_lobes: int = P(5, 0, 12, "Number of root buttress ridges around the base. 0 keeps the base round.")
    flare_lobe_depth: float = P(0.18, 0.0, 0.6, "Depth of the buttress ridges as a fraction of the trunk radius.")
    min_radius: float = P(0.0, 0.0, 0.1, "Branches thinner than this (meters) are left out of the mesh. Use for distant trees.")
    uv_tile: float = P(1.0, 0.1, 10.0, "Real-world size in meters of one bark texture tile, for image textures. The procedural bark ignores it.")
    bury: float = P(0.4, 0.0, 3.0, "How far in meters the trunk continues below ground, so that it meets uneven terrain.")


@dataclass
class MeshData:
    verts: np.ndarray            # (V, 3)
    loops: np.ndarray            # vertex index per face corner
    loop_start: np.ndarray       # first corner of each face
    loop_total: np.ndarray       # corners per face
    uv: np.ndarray               # (L, 2)
    attributes: dict             # name -> per-vertex array

    @property
    def triangle_count(self) -> int:
        return int((self.loop_total - 2).sum())


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _segmented_cumsum(values: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Cumulative sum that restarts wherever ``first`` is true."""
    total = np.cumsum(values, axis=0)
    start_idx = np.maximum.accumulate(np.where(first, np.arange(len(values)), 0))
    base = total[start_idx] - values[start_idx]
    return total - base


def _curved(center: np.ndarray, rad: np.ndarray, axis: np.ndarray, pieces: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Put ``pieces`` - 1 more rings between neighbors, on a curve that runs through all the old ones.

    ``center``, ``rad`` and ``axis`` belong to the rings, branch after branch, each from base to tip. Returns the centers, the
    radii and, for every ring, the old ring that it leads to.
    """
    n = len(axis)
    to_next = np.r_[axis[1:] == axis[:-1], False]
    from_last = np.r_[False, to_next[:-1]]
    step = np.zeros((n, 3))
    step[1:] = center[1:] - center[:-1]                                          # from the ring before to this one
    ahead = np.r_[step[1:], np.zeros((1, 3))]
    # the curve passes a ring halfway between the ways in and out; its speed there is the length of the piece it is on, so a
    # short piece beside a long one makes no loop
    way = _unit(np.where(from_last[:, None], _unit(step), 0.0) + np.where(to_next[:, None], _unit(ahead), 0.0))
    b = np.nonzero(from_last)[0]
    a, length = b - 1, np.linalg.norm(step[b], axis=1, keepdims=True)
    t = (np.arange(1, pieces) / pieces)[:, None, None]
    between = ((2 * t ** 3 - 3 * t ** 2 + 1) * center[a] + (t ** 3 - 2 * t ** 2 + t) * length * way[a]
               + (3 * t ** 2 - 2 * t ** 3) * center[b] + (t ** 3 - t ** 2) * length * way[b])
    thick = rad[a] + (rad[b] - rad[a]) * t[..., 0]
    came = np.concatenate([np.arange(n), np.tile(b, pieces - 1)])
    turn = np.concatenate([np.full(n, pieces), np.repeat(np.arange(1, pieces), len(b))])
    order = np.lexsort((turn, came))
    return (np.concatenate([center, between.reshape(-1, 3)])[order], np.concatenate([rad, thick.ravel()])[order], came[order])


def bare_twigs(sk, least: float, wood: float) -> np.ndarray:
    """True for the nodes of thin branches that are too bare to be drawn (``shed`` and ``shed_wood`` of :class:`MeshParams`).

    Oaks, poplars and willows drop weak twigs that no longer pay for their wood, and wind and snow take them from other trees.
    The simulation sheds what gets too little light for its wood; what is left can still be a run of a meter or more with one
    tuft of leaves at the end. The twigs are judged from their tips inward: a branch loses its own bare side twigs first and
    then goes as well if what is left of it has fewer than ``least`` growing tips for each meter of wood without leaves.
    The trunk always stays.
    """
    topo = Topology(sk.parent, sk.main)
    above = np.maximum(sk.parent, 0)
    leafy = ((sk.year - sk.birth) <= sk.leaf_years) & (sk.tip != 2) | (sk.tip == 1)
    bare = np.where(leafy | (sk.parent < 0), 0.0, np.linalg.norm(sk.pos - sk.pos[above], axis=1))
    may_go = (sk.radius < wood) & (topo.order > 0) & (sk.parent >= 0)
    tips, meters, goes = (sk.tip == 1).astype(np.float64), bare, np.zeros(len(sk), bool)
    outward = np.argsort(topo.depth, kind="stable")
    for level in np.split(outward, np.cumsum(np.bincount(topo.depth))[:-1])[::-1]:
        goes[level] = may_go[level] & (tips[level] < least * meters[level])
        kept = level[~goes[level] & (sk.parent[level] >= 0)]
        np.add.at(tips, above[kept], tips[kept])
        np.add.at(meters, above[kept], meters[kept])
    return topo.descendants_of(goes)


def build_mesh(sk, params: MeshParams | None = None, seed: int = 0, ground: float | None = None) -> MeshData:
    """Mesh a :class:`~geosky.trees.sim.Skeleton`."""
    mp = params or MeshParams()
    rng = np.random.default_rng(seed + 7919)
    n = len(sk)
    ground = float(sk.origin[2]) if ground is None else ground
    parent, head, index, radius = sk.parent, sk.head, sk.index, sk.radius

    # ---- which nodes are meshed
    keep = radius >= mp.min_radius
    keep[0] = True
    # an axis is kept from its head up to the last kept node; radius falls along an axis, so
    # a kept node always has a kept predecessor
    lateral_head = (parent >= 0) & ~sk.is_main
    nodes = np.nonzero(keep)[0]
    starts = np.nonzero(lateral_head & keep)[0]

    # ---- ring table: a start ring per axis, then one ring per node
    r_axis = np.concatenate([head[nodes], starts, [0]])
    r_pos = np.concatenate([index[nodes] + 1, np.zeros(len(starts) + 1, dtype=np.int64)])
    r_node = np.concatenate([nodes, starts, [0]])
    r_is_start = np.concatenate([np.zeros(len(nodes), bool), np.ones(len(starts) + 1, bool)])
    order = np.lexsort((r_pos, r_axis))
    r_axis, r_pos, r_node, r_is_start = r_axis[order], r_pos[order], r_node[order], r_is_start[order]
    R = len(r_axis)
    first = r_pos == 0
    same_next = np.r_[r_axis[1:] == r_axis[:-1], False]
    same_prev = np.r_[False, same_next[:-1]]

    center = sk.pos[r_node].copy()
    lat_start = r_is_start & (r_axis != 0)
    center[lat_start] = sk.pos[parent[r_node[lat_start]]]
    trunk_start = r_is_start & (r_axis == 0)
    center[trunk_start] = sk.pos[0] - np.array([0.0, 0.0, mp.bury])

    rad = radius[r_node].copy()
    if mp.bends > 1:
        # more rings; the new ones take after the node they lead to
        center, rad, came = _curved(center, rad, r_axis, mp.bends)
        r_axis, r_node, r_is_start, trunk_start = r_axis[came], r_node[came], r_is_start[came], trunk_start[came]
        R = len(r_axis)
        first = np.r_[True, r_axis[1:] != r_axis[:-1]]
        r_pos = _segmented_cumsum(np.ones(R, dtype=np.int64), first) - 1
        same_next, same_prev = np.r_[~first[1:], False], ~first
    nxt = np.where(same_next, np.arange(R) + 1, np.arange(R))
    prv = np.where(same_prev, np.arange(R) - 1, np.arange(R))
    tangent = _unit(center[nxt] - center[prv])
    lone = ~same_next & ~same_prev
    tangent[lone] = sk.heading[r_node[lone]]

    seg = np.linalg.norm(center - center[prv], axis=1)
    arc = _segmented_cumsum(seg, first)

    # ---- collar on side branches, flare on the trunk
    axis_first = np.maximum.accumulate(np.where(first, np.arange(R), 0))
    is_trunk = r_axis == 0
    par_of_axis = parent[r_node[axis_first]]
    r_parent = np.where(is_trunk, np.inf, radius[np.maximum(par_of_axis, 0)])
    with np.errstate(over="ignore", invalid="ignore"):
        swell = 1.0 + mp.collar * np.exp(-arc / np.maximum(r_parent, 1e-4))
        rad_eff = np.where(is_trunk, rad, np.maximum(rad, np.minimum(rad * swell, 0.92 * r_parent)))
    h_above = np.maximum(center[:, 2] - ground, 0.0)
    flare_amount = np.where(is_trunk, np.exp(-h_above / mp.flare_height), 0.0)
    below = is_trunk & (center[:, 2] < ground - 1e-6)
    rad_eff = rad_eff * (1.0 + (mp.flare - 1.0) * flare_amount) * np.where(below, 1.25, 1.0)

    # ---- sides per ring
    r_max = float(radius.max())
    sides = np.rint(mp.trunk_sides * (rad / r_max) ** mp.side_falloff).astype(np.int64)
    sides = np.clip(sides, mp.twig_sides, mp.trunk_sides)
    sides[trunk_start] = sides[np.nonzero(trunk_start)[0] + 1] if trunk_start.any() and R > 1 else sides[trunk_start]

    # ---- frames by parallel transport along each axis
    normal = np.zeros((R, 3))
    helper = np.where(np.abs(tangent[first][:, 2:3]) < 0.9, UP, np.array([1.0, 0.0, 0.0]))
    normal[first] = _unit(np.cross(helper, tangent[first]))
    by_pos = np.argsort(r_pos, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(r_pos))]
    for p in range(1, len(bounds) - 1):
        idx = by_pos[bounds[p]:bounds[p + 1]]
        nrm = normal[idx - 1]
        t = tangent[idx]
        nrm = nrm - (nrm * t).sum(axis=1, keepdims=True) * t
        bad = np.linalg.norm(nrm, axis=1) < 1e-6
        if bad.any():
            nrm[bad] = np.cross(np.where(np.abs(t[bad][:, 2:3]) < 0.9, UP, np.array([1.0, 0.0, 0.0])), t[bad])
        normal[idx] = _unit(nrm)
    binormal = np.cross(tangent, normal)

    # ---- vertices
    v_start = np.cumsum(sides) - sides
    V = int(sides.sum())
    v_ring = np.repeat(np.arange(R), sides)
    v_k = np.arange(V) - v_start[v_ring]
    theta = 2.0 * np.pi * v_k / sides[v_ring]
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    r_v = rad_eff[v_ring]
    if mp.flare_lobes > 0 and mp.flare_lobe_depth > 0:
        phases = rng.uniform(0, 2 * np.pi, 3)
        lobes = (np.cos(mp.flare_lobes * theta + phases[0])
                 + 0.5 * np.cos((mp.flare_lobes + 2) * theta + phases[1])
                 + 0.35 * np.cos(max(mp.flare_lobes - 2, 1) * theta + phases[2])) / 1.85
        r_v = r_v * (1.0 + mp.flare_lobe_depth * flare_amount[v_ring] * (0.4 + lobes))
    verts = center[v_ring] + r_v[:, None] * (cos_t[:, None] * normal[v_ring] + sin_t[:, None] * binormal[v_ring])

    # ---- faces between consecutive rings
    a = np.nonzero(same_next)[0]
    b = a + 1
    ka, kb = sides[a], sides[b]
    quads, quad_uv, tris, tri_uv = [], [], [], []
    turns = np.maximum(1, np.rint(2 * np.pi * rad[axis_first] / mp.uv_tile)).astype(np.float64)
    v_arc = arc / mp.uv_tile
    for (na, nb) in {(int(x), int(y)) for x, y in zip(ka, kb)}:
        sel = (ka == na) & (kb == nb)
        ra, rb = a[sel], b[sel]
        sa, sb = v_start[ra][:, None], v_start[rb][:, None]
        ua, ub = turns[ra][:, None], turns[rb][:, None]
        va, vb = v_arc[ra][:, None], v_arc[rb][:, None]
        if na == nb:
            k = np.arange(na)[None, :]
            k1 = (k + 1) % na
            quads.append(np.stack([sa + k, sa + k1, sb + k1, sb + k], axis=-1).reshape(-1, 4))
            u0, u1 = k / na, (k + 1) / na
            uvq = np.stack([
                np.stack([u0 * ua, np.broadcast_to(va, (len(ra), na))], -1),
                np.stack([u1 * ua, np.broadcast_to(va, (len(ra), na))], -1),
                np.stack([u1 * ub, np.broadcast_to(vb, (len(ra), na))], -1),
                np.stack([u0 * ub, np.broadcast_to(vb, (len(ra), na))], -1)], axis=-2)
            quad_uv.append(uvq.reshape(-1, 4, 2))
        else:
            i = np.arange(na)[None, :]
            j = np.ceil((i + 1) * nb / na).astype(np.int64) - 1
            tris.append(np.stack([sa + i, sa + (i + 1) % na, sb + j % nb], axis=-1).reshape(-1, 3))
            uvt = np.stack([
                np.stack([i / na * ua, np.broadcast_to(va, (len(ra), na))], -1),
                np.stack([(i + 1) / na * ua, np.broadcast_to(va, (len(ra), na))], -1),
                np.stack([j / nb * ub, np.broadcast_to(vb, (len(ra), na))], -1)], axis=-2)
            tri_uv.append(uvt.reshape(-1, 3, 2))
            jj = np.arange(nb)[None, :]
            ii = np.floor((jj + 1) * na / nb).astype(np.int64)
            tris.append(np.stack([sa + ii % na, sb + (jj + 1) % nb, sb + jj], axis=-1).reshape(-1, 3))
            uvt = np.stack([
                np.stack([ii / na * ua, np.broadcast_to(va, (len(ra), nb))], -1),
                np.stack([(jj + 1) / nb * ub, np.broadcast_to(vb, (len(ra), nb))], -1),
                np.stack([jj / nb * ub, np.broadcast_to(vb, (len(ra), nb))], -1)], axis=-2)
            tri_uv.append(uvt.reshape(-1, 3, 2))

    quads = np.concatenate(quads) if quads else np.zeros((0, 4), np.int64)
    quad_uv = np.concatenate(quad_uv) if quad_uv else np.zeros((0, 4, 2))
    tris = np.concatenate(tris) if tris else np.zeros((0, 3), np.int64)
    tri_uv = np.concatenate(tri_uv) if tri_uv else np.zeros((0, 3, 2))

    # ---- end caps
    ends = np.nonzero(~same_next & ~(r_is_start))[0]
    cap_sides = sides[ends]
    cap_total = int(cap_sides.sum())
    cap_ring = np.repeat(ends, cap_sides)
    cap_k = np.arange(cap_total) - np.repeat(np.cumsum(cap_sides) - cap_sides, cap_sides)
    cap_loops = v_start[cap_ring] + cap_k
    cap_angle = 2 * np.pi * cap_k / sides[cap_ring]
    cap_uv = np.stack([0.5 + 0.5 * np.cos(cap_angle), 0.5 + 0.5 * np.sin(cap_angle)], axis=-1)

    loops = np.concatenate([quads.ravel(), tris.ravel(), cap_loops])
    loop_total = np.concatenate([np.full(len(quads), 4), np.full(len(tris), 3), cap_sides]).astype(np.int64)
    loop_start = np.cumsum(loop_total) - loop_total
    uv = np.concatenate([quad_uv.reshape(-1, 2), tri_uv.reshape(-1, 2), cap_uv])

    # ---- attributes
    # keyed to the node itself, so a branch keeps its bark when the arrays are reordered from year to year
    axis_rand = rng.random(n) if sk.uid is None else unit_hash(sk.uid, seed + 7919)
    offset = axis_rand[r_axis] * 97.0
    year = sk.year
    age = np.maximum(year - sk.birth[r_node], 0).astype(np.float64)
    rest = np.stack([r_v * cos_t, r_v * sin_t, (arc + offset)[v_ring]], axis=-1)
    attributes = {
        "gs_rest": rest.astype(np.float32),
        "gs_radius": rad_eff[v_ring].astype(np.float32),
        "gs_age": age[v_ring].astype(np.float32),
        "gs_branch": axis_rand[r_axis][v_ring].astype(np.float32),
        "gs_order": sk.order[r_node][v_ring].astype(np.float32),
        "gs_light": sk.light[r_node][v_ring].astype(np.float32),
    }
    return MeshData(verts=verts, loops=loops, loop_start=loop_start, loop_total=loop_total, uv=uv,
                    attributes=attributes)


@dataclass
class TwigPoints:
    """Where foliage goes. Each row is one twig instance."""

    position: np.ndarray   # (M, 3) base of the twig
    forward: np.ndarray    # (M, 3) unit vector the twig grows along (twig local +Z)
    up: np.ndarray         # (M, 3) unit vector for the twig's upper side (twig local +X), square to forward
    scale: np.ndarray      # (M,)
    kind: np.ndarray       # (M,) 0: end twig at a shoot tip, 1: side twig along a shoot, 2: sleeve along a segment
    light: np.ndarray      # (M,) sky exposure 0 to 1
    rand: np.ndarray       # (M,) random number 0 to 1
    length: np.ndarray     # (M,) for sleeves, the length of the shoot segment they cover (meters)
    node: np.ndarray       # (M,) index of the skeleton node the twig sits on

    def __len__(self) -> int:
        return len(self.position)

    def part(self, keep: np.ndarray) -> "TwigPoints":
        """The chosen twigs, with their directions, sizes and light."""
        return TwigPoints(**{k: getattr(self, k)[keep] for k in self.__dataclass_fields__})

    def matrices(self) -> np.ndarray:
        """Rotation matrices (M, 3, 3) with columns x=up, y=forward x up, z=forward."""
        y = np.cross(self.forward, self.up)
        return np.stack([self.up, y, self.forward], axis=-1)


def carries_short_shoot(sk, chance: np.ndarray, share: float, wood: float) -> np.ndarray:
    """True for the nodes of older wood that carry a short leafy shoot. ``chance`` is a lasting random number for each node.

    Some buds of a shoot do not grow out into a branch. They grow by millimeters a year, or a few centimeters, with a tuft of
    leaves on them, and live on like that for years, which is why the older twigs of oak, beech, birch and fruit trees are not
    bare. They die as the wood thickens: ``share`` is what the thinnest wood carries, and on wood of the radius ``wood`` (meters) none are left.
    """
    if share <= 0.0:
        return np.zeros(len(sk), bool)
    old = ((sk.year - sk.birth) > sk.leaf_years) & (sk.tip == 0) & (sk.parent >= 0)
    return old & (chance < share * np.clip(1.0 - (sk.radius / wood) ** 2, 0.0, 1.0))


def twig_points(sk, side_density: float = 0.5, sleeves: bool = False, seed: int = 0,
                side_angle: float = 50.0, level: float = 0.5, roll_jitter: float = 0.35,
                phyllotaxis: str = "spiral", short_shoots: float = 0.0, short_shoot_wood: float = 0.012) -> TwigPoints:
    """Decide where twigs sit on a skeleton.

    End twigs go on every living shoot tip. Side twigs go on a share ``side_density`` of the
    young nodes behind the tips, pointing out to the side. With ``sleeves`` (conifers), every
    young shoot segment instead gets a sleeve that follows the segment, to carry needles.
    ``level`` (0 to 1) turns the upper side of each twig toward the sky.

    ``phyllotaxis`` is the tree's own (see TreeParams) and sets how side twigs stand around a shoot, as
    its buds do. ``spiral`` and ``whorled``: one at a node, each 137.5 degrees on from the last.
    ``distichous``: one at a node, left and right in turn, in a level plane. ``opposite``: two at a node,
    facing away from each other, each pair square to the last. ``side_density`` stays the share of nodes
    that carry side twigs, so an opposite species gets twice as many of them for the same number.

    ``short_shoots`` and ``short_shoot_wood`` put side twigs on older wood as well, see :func:`carries_short_shoot`.
    """
    # Every random choice is keyed to the node it belongs to, so a twig keeps its place, size and turn
    # when the same tree is built at another moment and its arrays are in another order.
    ids = sk.uid if getattr(sk, "uid", None) is not None else np.arange(len(sk))
    salt = seed * 1009 + 104729

    def normal(keys, k):
        return np.sqrt(-2.0 * np.log(np.maximum(unit_hash(keys, salt + 2 * k), 1e-7))) * np.cos(2 * np.pi * unit_hash(keys, salt + 2 * k + 1))

    young = ((sk.year - sk.birth) <= sk.leaf_years) & (sk.tip != 2) & (sk.parent >= 0)
    tips = np.nonzero(sk.tip == 1)[0]
    pos, fwd, kind, length, src = [sk.pos[tips]], [sk.heading[tips]], [np.zeros(len(tips), np.int8)], [np.zeros(len(tips))], [tips]
    slot = [np.zeros(len(tips), np.int64)]     # tells the twigs of one node apart: 0 end, 1 side, 2 sleeve, 3 the other of a pair

    def around(nodes, phi):
        """Unit vectors square to each node's shoot, turned by ``phi`` from the level of the ground."""
        h = sk.heading[nodes]
        steep = np.abs(h[:, 2:3]) >= 0.9
        axis = np.where(steep, np.array([1.0, 0.0, 0.0]), UP)
        if phyllotaxis in ("distichous", "opposite"):
            # a steep shoot has no level of its own: it keeps the one its branch set out with
            foot = sk.heading[sk.head[nodes]]
            kept = np.cross(h, np.cross(UP, foot))
            axis = np.where(steep & (np.abs(foot[:, 2:3]) < 0.9) & (np.linalg.norm(kept, axis=1, keepdims=True) > 0.1), kept, axis)
        ref = _unit(np.cross(axis, h))
        return np.cos(phi)[:, None] * ref + np.sin(phi)[:, None] * np.cross(h, ref)

    behind = np.nonzero(young & (sk.tip != 1))[0]
    if sleeves:
        seg_nodes = np.nonzero(young)[0]
        a = sk.pos[sk.parent[seg_nodes]]
        d = sk.pos[seg_nodes] - a
        ln = np.linalg.norm(d, axis=1)
        ok = ln > 1e-4
        pos.append(a[ok])
        fwd.append(d[ok] / ln[ok][:, None])
        kind.append(np.full(int(ok.sum()), 2, np.int8))
        length.append(ln[ok])
        src.append(seg_nodes[ok])
        slot.append(np.full(int(ok.sum()), 2))
    elif side_density > 0 and len(behind) or short_shoots > 0:
        paired = phyllotaxis == "opposite"
        chance = unit_hash(ids, salt)
        chosen = np.nonzero(young & (sk.tip != 1) & (chance < side_density)
                            | carries_short_shoot(sk, chance, short_shoots, short_shoot_wood))[0]
        h = sk.heading[chosen]
        # depth counts nodes from the root and never changes, so a twig stays on its side of the shoot
        phi = (sk.depth[chosen] * np.pi if phyllotaxis == "distichous" else sk.depth[chosen] * np.pi / 2 if paired
               else sk.index[chosen] * np.radians(137.5) + sk.head[chosen] * 2.399)
        for twin in range(2 if paired else 1):
            side = around(chosen, phi + twin * np.pi)
            ang = np.radians(side_angle) + 0.15 * normal(ids[chosen], 1 + 6 * twin)
            pos.append(sk.pos[chosen])
            fwd.append(_unit(np.cos(ang)[:, None] * h + np.sin(ang)[:, None] * side))
            kind.append(np.ones(len(chosen), np.int8))
            length.append(np.zeros(len(chosen)))
            src.append(chosen)
            slot.append(np.full(len(chosen), 1 + 2 * twin))

    position = np.concatenate(pos)
    forward = _unit(np.concatenate(fwd))
    kind = np.concatenate(kind)
    length = np.concatenate(length)
    src = np.concatenate(src)
    m = len(position)
    # upper side: toward the sky where possible, otherwise random; then a random roll
    sky = UP - (forward @ UP)[:, None] * forward
    sky_len = np.linalg.norm(sky, axis=1, keepdims=True)
    key = ids[src] * 4 + np.concatenate(slot)
    rand_perp = _unit(np.cross(forward, np.stack([normal(key, 2), normal(key, 3), normal(key, 4)], axis=1)))
    up = np.where(sky_len > 0.15, sky / np.maximum(sky_len, 1e-9), rand_perp)
    up = _unit(level * up + (1 - level) * rand_perp)
    roll = roll_jitter * normal(key, 5)
    side_v = np.cross(forward, up)
    up = _unit(np.cos(roll)[:, None] * up + np.sin(roll)[:, None] * side_v)
    up = _unit(up - (up * forward).sum(axis=1, keepdims=True) * forward)
    light = sk.light[src]
    scale = np.clip(0.8 + 0.25 * normal(key, 6), 0.55, 1.35)
    return TwigPoints(position=position, forward=forward, up=up, scale=scale, kind=kind,
                      light=light, rand=unit_hash(key, salt + 99), length=length, node=src)
