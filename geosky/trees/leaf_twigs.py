"""Assembly of twigs from stems, leaves, needles, flowers and fruit (numpy only).

A twig grows from the origin along +Z; +X is its upper side. The functions take a
``FoliageParams`` object (see foliage.py) and a :class:`Stage`, which says what the season does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .leaf_outline import FlatLeaf, palmate_leaf, simple_leaf
from .leaf_parts import (FLOWER, FRUIT, PART, SIDE_BUD, WOOD, X, Y, Z, Path, TwigMesh, all_square_to, ball, blade, branchlets, cone, curved_path, needles, petal,
                         ribbon, spindle, square_to, tube, turn, unit)

GOLDEN = np.radians(137.508)
SIDES = {"low": 3, "medium": 4, "high": 8}


@dataclass
class Stage:
    """What the season does to a twig."""

    leaf_scale: float = 1.0     # size of the leaves compared with full summer size
    leaf_share: float = 1.0     # share of leaves still on (0 in winter)
    limp: float = 0.0           # extra droop and curl of dying or unfolding leaves
    flowers: str = "none"
    fruit: str = "none"
    buds: bool = False
    whole_year: bool = False    # model leaves, the buds under them, flowers and fruit together, for later selection


def outlines(p, rng, count: int = 4) -> list[FlatLeaf]:
    """A few slightly different blades (or leaflets) for one species."""
    out = []
    for _ in range(count):
        jig = 1 + rng.normal(0, 0.05)
        if p.leaf_type == "palmate":
            out.append(palmate_leaf(p.lobes, p.lobe_spread, p.basal_length, p.sinus, p.lobe_width * jig, p.lobe_teeth,
                                    p.lobe_tooth_depth, p.tip_point, p.teeth, p.tooth_depth, p.detail, rng))
        else:
            out.append(simple_leaf(p.leaf_width * jig, p.widest, p.base_point, p.tip_point, p.fullness, p.heart,
                                   p.asymmetry, p.teeth, p.tooth_depth, p.double_teeth, p.wavy, p.lobes, p.lobe_depth,
                                   p.lobe_forward, p.detail, rng))
    return out


class TwigBuilder:
    """Builds the twigs of one species, season and seed."""

    def __init__(self, p, stage: Stage, rng, decorate: bool = False, bud_rng=None):
        self.p, self.stage, self.rng, self.decorate = p, stage, rng, decorate
        self.shapes = outlines(p, rng) if p.leaf_type in ("simple", "palmate", "pinnate", "fan") else []
        self.down = unit((1 - p.hang) * -X + p.hang * Z - 0.15 * (1 - p.hang) * Z)
        self.sides = SIDES[p.detail]
        self.shoots: list[Path] = []
        # with random numbers of their own, buds can be added without changing the leaves
        self.bud_rng = bud_rng or rng

    # ------------------------------------------------------------------ leaves

    def _relief(self, amount: float = 1.0) -> dict:
        p, rng, limp = self.p, self.rng, self.stage.limp
        return {"fold": p.fold * (0.6 + 0.8 * rng.random()) * amount + 0.25 * limp * rng.random(),
                "curl": p.curl * (1 + rng.normal(0, 0.6)) + 1.2 * limp * rng.normal(0.3, 0.8),
                "roll": p.roll * (1 + rng.normal(0, 0.6)), "twist": rng.normal(0, 0.28 + 0.4 * limp),
                "wave": p.ruffle * (0.6 + 0.8 * rng.random()) * (1 + 2 * limp), "wave_phase": rng.random() * 6.28}

    def _stalk(self, m: TwigMesh, start, first, last, length: float, rand: float) -> tuple[np.ndarray, np.ndarray]:
        """A leaf stalk that leaves along ``first`` and ends pointing along ``last``."""
        first, last = unit(first), unit(last)
        a = start + first * length * 0.5
        end = a + last * length * 0.5
        t = np.linspace(0, 1, 6)[:, None]
        path = Path((1 - t) ** 2 * start + 2 * t * (1 - t) * a + t ** 2 * end)
        w = self.p.stalk_width
        if self.p.detail == "high":
            tube(m, path, w * 0.62, w * 0.42, 6, mat=0, rand=rand, segments=5, uv_zero=True)
        else:
            ribbon(m, path, w * 1.15, X, rand, segments=1 if self.p.detail == "low" else 2)
        return end, path.tangents[-1]

    def leaf(self, m: TwigMesh, node, axis, up, azimuth: float, size: float, lift: float = 0.0) -> None:
        """One leaf at ``node`` of a shoot growing along ``axis``, on the side given by ``azimuth`` from ``up``."""
        p, rng = self.p, self.rng
        if rng.random() > self.stage.leaf_share:
            return
        size *= self.stage.leaf_scale * np.clip(1 + rng.normal(0, p.size_variation), 0.55, 1.5)
        L = p.leaf_length * size
        rand = rng.random()
        side = np.cross(axis, up)
        radial = np.cos(azimuth) * (1 - p.flatten) * up + np.sin(azimuth) * side
        radial = square_to(radial + rng.normal(0, 0.10, 3), axis, side)
        a = np.radians(p.leaf_angle) * (1 - 0.6 * lift) + rng.normal(0, 0.13)
        first = unit(np.cos(a) * axis + np.sin(a) * radial)
        droop = np.clip(p.droop * (1 + rng.normal(0, 0.35)) + 0.8 * self.stage.limp, 0, 1.6)
        last = unit(first + self.down * droop)
        adaxial = square_to(axis, last, up)
        normal = unit((1 - p.face_sky) * adaxial + p.face_sky * X + rng.normal(0, p.disorder * 0.45, 3))
        m.begin_leaf(node, last, rand)
        end, tangent = self._stalk(m, node, first, last, p.stalk * L, rand)
        tangent = unit(tangent + rng.normal(0, 0.12 * p.disorder, 3))
        if p.leaf_type == "pinnate":
            self._pinnate(m, end, tangent, normal, L, rand)
        elif p.leaf_type == "fan":
            self._fan(m, end, tangent, normal, L, rand)
        else:
            shape = self.shapes[rng.integers(len(self.shapes))]
            blade(m, shape, end, tangent, normal, L, rand, **self._relief())
        m.end_leaf()
        m.leaf_count += 1

    def _pinnate(self, m: TwigMesh, start, direction, normal, L: float, rand: float) -> None:
        """Leaflets in pairs along a drooping rachis, with one at the end (ash, rowan)."""
        p, rng = self.p, self.rng
        path = curved_path(start, direction, L * 0.80, rng, bend=0.12, toward=self.down,
                           pull=0.45 * p.droop + 0.1, steps=6)
        w = p.stalk_width
        if p.detail == "high":
            tube(m, path, w * 0.45, w * 0.25, 5, mat=0, rand=rand, segments=6, uv_zero=True)
        else:
            ribbon(m, path, w * 0.8, normal, rand, segments=2)
        size = p.leaflet_length * L
        for i in range(p.leaflets):
            f = 0.10 + 0.80 * i / max(p.leaflets - 1, 1)
            pos, t = path.at(f)
            n = square_to(normal, t)
            s = np.cross(t, n)
            grow = 0.80 + 0.28 * np.sin(np.pi * (0.2 + 0.7 * f))
            for sign in (-1, 1):
                a = np.radians(62 - 14 * f) + rng.normal(0, 0.08)
                d = unit(np.cos(a) * t + np.sin(a) * sign * s + self.down * 0.18 * p.droop + rng.normal(0, 0.05, 3))
                shape = self.shapes[rng.integers(len(self.shapes))]
                facing = n + rng.normal(0, 0.10, 3) + 0.12 * sign * s
                blade(m, shape, pos, d, facing, size * grow * (1 + rng.normal(0, 0.05)),
                      (rand + 0.08 * rng.random()) % 1.0, **self._relief())
        pos, t = path.at(1.0)
        blade(m, self.shapes[0], pos, t, normal, size * 1.05, rand, **self._relief())

    def _fan(self, m: TwigMesh, start, direction, normal, L: float, rand: float) -> None:
        """Leaflets that spread from one point like a hand (horse chestnut)."""
        p, rng = self.p, self.rng
        t = unit(direction)
        n = square_to(normal, t)
        s = np.cross(t, n)
        half = np.radians(118)
        for i in range(p.leaflets):
            q = -1 + 2 * i / max(p.leaflets - 1, 1)
            a = q * half + rng.normal(0, 0.05)
            size = L * p.leaflet_length * (1 - 0.48 * abs(q) ** 1.4) * (1 + rng.normal(0, 0.05))
            d = unit(np.cos(a) * t + np.sin(a) * s - 0.22 * n + self.down * 0.25 * p.droop)
            blade(m, self.shapes[rng.integers(len(self.shapes))], start, d, n + 0.25 * d, size,
                  (rand + 0.06 * rng.random()) % 1.0, **self._relief())

    # ------------------------------------------------------------------ shoots

    def _bud(self, m: TwigMesh, pos, direction, scale: float = 1.0) -> None:
        p = self.p
        spindle(m, pos, direction, p.bud_length * scale, p.bud_length * p.bud_width * scale, hex_rgb(p.bud_color),
                p.detail, blunt=0.1, rand=self.bud_rng.random(), gloss=0.35)

    def shoot(self, m: TwigMesh, origin, direction, up, length: float, r0: float, r1: float, leaf_nodes: int,
              skip: float, size: float) -> Path:
        """One leafy shoot. ``skip`` is the bare share at its base."""
        p, rng = self.p, self.rng
        pull = p.twig_droop * length / max(p.twig_length, 1e-3)
        path = curved_path(origin, direction, length, rng, bend=p.twig_bend, toward=-X, pull=pull,
                           zigzag=p.zigzag, steps={"low": 3, "medium": 5, "high": 14}[p.detail])
        tube(m, path, r0, r1, self.sides, rand=rng.random())
        self.shoots.append(path)
        phase = rng.random() * 6.28 if p.arrangement == "spiral" else rng.normal(0, 0.2)
        bare = self.stage.leaf_share <= 0
        for i in range(leaf_nodes):
            q = (i + 0.6 * rng.random() + 0.2) / leaf_nodes
            f = skip + (1 - skip) * (1 - (1 - q) ** (1 + p.tip_cluster))
            f = min(f, 0.985)
            node, t = path.at(f)
            u = square_to(up, t)
            grow = size * (0.72 + 0.38 * np.sin(np.pi * min(1.0, 0.15 + 0.72 * q)))
            lift = max(0.0, (f - 0.75) / 0.25)
            if p.arrangement == "spiral":
                angles = [phase + i * GOLDEN]
            elif p.arrangement == "two_ranked":
                angles = [np.pi / 2 * (1 if i % 2 else -1) + rng.normal(0, 0.18)]
            else:
                base = phase + (np.pi / 2 if i % 2 else 0.0) + (np.pi / 4 if p.flatten > 0.5 else 0.0)
                angles = [base, base + np.pi]
            for a in angles:
                # of an opposite pair, the leaf on the lower side is the larger one
                pair = 1 - 0.12 * np.cos(a) if p.arrangement == "opposite" else 1.0
                if bare:
                    out = np.cos(a) * u + np.sin(a) * np.cross(t, u)
                    self._bud(m, node + out * (r0 + (r1 - r0) * f) * 0.7, unit(t + 0.6 * out), 0.62)
                else:
                    count = len(m.leaves)
                    self.leaf(m, node, t, u, a, grow * pair, lift)
                    if self.stage.whole_year and len(m.leaves) > count:
                        out = np.cos(a) * u + np.sin(a) * np.cross(t, u)
                        m.role, m.leaf = SIDE_BUD, count
                        self._bud(m, node + out * (r0 + (r1 - r0) * f) * 0.7, unit(t + 0.6 * out), 0.62)
                        m.end_leaf()
        end, t = path.at(1.0)
        if self.stage.buds or bare:
            self._bud(m, end, t)
        elif self.stage.leaf_share > 0 and rng.random() < 0.8:
            # the last leaf points on along the shoot
            self.leaf(m, end, t, square_to(up, t), rng.random() * 6.28, size * 0.78, 1.0)
        if self.stage.whole_year and not self.stage.buds:
            self._bud(m, end, t)
        return path

    def _branching(self, count: int, start: float, stop: float) -> list[tuple[float, float]]:
        """Fractions along the main shoot and azimuths (from the upper side) of its side shoots."""
        p, rng = self.p, self.rng
        out = []
        for i in range(count):
            f = start + (stop - start) * (i + rng.uniform(0.2, 0.8)) / max(count, 1)
            az = (np.pi / 2 * (1 if i % 2 else -1)) + rng.normal(0, 0.25 + 0.7 * (1 - p.level))
            out.append((f, az))
        return out

    def end_twig(self, index: int) -> TwigMesh:
        """The twig that continues a branch at its tip."""
        p, rng = self.p, self.rng
        if p.leaf_type in ("needle", "bundle", "tuft", "scale"):
            return self._conifer_end(index)
        m = TwigMesh()
        L = p.twig_length * (1 + rng.normal(0, 0.10))
        k = max(0, p.side_shoots + int(rng.integers(-1, 2))) if p.side_shoots else 0
        subs = [L * p.side_shoot_length * rng.uniform(0.7, 1.25) for _ in range(k)]
        per_node = 2 if p.arrangement == "opposite" else 1
        nodes = max(2.0, p.leaves / per_node)
        total = L * 0.8 + sum(subs)
        # +0.8 leaf per shoot is added at each tip by shoot()
        share = [L * 0.8 / total] + [s / total for s in subs]
        counts = [max(1, int(round(nodes * s - 0.4))) for s in share]
        skip = 0.10 if k == 0 else 0.28
        main = self.shoot(m, np.zeros(3), unit(Z + rng.normal(0, 0.05, 3)), X, L, p.twig_radius, p.twig_tip_radius,
                          counts[0], skip, 1.0)
        for (f, az), ls, c in zip(self._branching(k, 0.10, 0.78), subs, counts[1:]):
            node, t = main.at(f)
            u = square_to(X, t)
            out = np.cos(az) * u + np.sin(az) * np.cross(t, u)
            a = np.radians(p.side_angle) + rng.normal(0, 0.12)
            d = np.cos(a) * t + np.sin(a) * out
            r = p.twig_radius * (0.62 - 0.2 * f)
            self.shoot(m, node, d, X, ls * (1.1 - 0.4 * f), max(r, p.twig_tip_radius), p.twig_tip_radius, c,
                       skip=0.16, size=0.92)
        self._ornaments(m, main, index, end=True)
        return m

    def side_twig(self, index: int) -> TwigMesh:
        """A short spur with a few leaves, for the young wood behind the tips."""
        p, rng = self.p, self.rng
        m = TwigMesh()
        per_node = 2 if p.arrangement == "opposite" else 1
        L = p.side_length * rng.uniform(0.6, 1.35)
        nodes = max(1, int(round(p.side_leaves / per_node + rng.normal(0, 0.6))))
        path = self.shoot(m, np.zeros(3), Z + rng.normal(0, 0.08, 3), X, L, p.twig_radius * 0.6, p.twig_tip_radius,
                          nodes, 0.15, 0.95)
        self._ornaments(m, path, index, end=False)
        return m

    # ------------------------------------------------------------- flowers, fruit

    def _ornaments(self, m: TwigMesh, path: Path, index: int, end: bool) -> None:
        """Flowers and fruit, if this variant is one that carries them."""
        if not self.decorate:
            return
        for kind, role in ((self.stage.flowers, FLOWER), (self.stage.fruit, FRUIT)):
            maker = getattr(self, "_add_" + kind, None)
            if maker is not None:
                m.role = role
                maker(m, path, index, end)
                m.role = WOOD

    def _pedicel(self, m: TwigMesh, start, first, last, length: float, color, width=0.0006) -> tuple:
        a = start + unit(first) * length * 0.45
        end = a + unit(last) * length * 0.55
        t = np.linspace(0, 1, 5)[:, None]
        path = Path((1 - t) ** 2 * start + 2 * t * (1 - t) * a + t ** 2 * end)
        tube(m, path, width, width, 3, mat=PART, color=(*color, 0.2),
             segments={"low": 1, "medium": 2, "high": 5}[self.p.detail])
        return path.points[-1], path.tangents[-1]

    def _flowers(self, count: int, make) -> list[dict]:
        """A few prototypes of one flower, to be copied many times. They face +Z."""
        out = []
        for _ in range(count):
            piece = TwigMesh()
            make(piece)
            out.append(piece.arrays())
        return out

    def _add_cherry(self, m, path, index, end) -> None:
        """Hanging clusters of double pink flowers along all shoots."""
        p, rng = self.p, self.rng
        rings = {"low": [(5, 1.25, 1.0), (4, 0.7, 0.8)],
                 "medium": [(6, 1.38, 1.0), (5, 0.95, 0.9), (4, 0.45, 0.66)],
                 "high": [(7, 1.45, 1.0), (7, 1.15, 0.95), (6, 0.8, 0.84), (5, 0.45, 0.66), (3, 0.2, 0.5)]}[p.detail]

        def flower(piece):
            for count, opening, size in rings:
                spin = rng.random() * 6.28
                for i in range(count):
                    d = turn(X, Z, spin + i * 2 * np.pi / count + rng.normal(0, 0.12))
                    petal(piece, np.zeros(3), d, Z, 0.0255 * size * rng.uniform(0.9, 1.1), 0.021 * size, rng,
                          p.detail, 0.0, open_angle=opening, cup=0.75, notch=0.16, ruffle=0.07)

        kinds = self._flowers(4, flower)
        for shoot in self.shoots:
            clusters = max(1, int(round(p.ornament * shoot.length / 0.032)))
            for c in range(clusters):
                f = np.clip(0.10 + 0.90 * (c + rng.random()) / clusters, 0, 1)
                node, t = shoot.at(f)
                u = square_to(X, t)
                az = c * GOLDEN + rng.random()
                out = np.cos(az) * u + np.sin(az) * np.cross(t, u)
                for _ in range(int(rng.integers(3, 6))):
                    first = unit(out + 0.5 * t + rng.normal(0, 0.45, 3))
                    face = unit(first * 0.5 + self.down * 0.9 + rng.normal(0, 0.35, 3))
                    pos, axis = self._pedicel(m, node, first, face, rng.uniform(0.022, 0.042), (0.10, 0.13, 0.04))
                    m.stamp(kinds[rng.integers(4)], pos, axis, rng.random() * 6.28, rng.random(),
                            rng.uniform(0.85, 1.12))

    def _add_magnolia(self, m, path, index, end) -> None:
        """Tulip-shaped flowers at the shoot tips."""
        p, rng = self.p, self.rng
        for k, shoot in enumerate(self.shoots):
            if k and rng.random() > 0.6:
                continue
            pos, t = shoot.at(1.0)
            axis = unit(t * 0.5 + X * 0.85 + rng.normal(0, 0.15, 3))
            opening = rng.uniform(0.15, 1.0)
            ref = square_to(rng.normal(size=3), axis)
            rand = rng.random()
            spindle(m, pos - axis * 0.004, axis, 0.016, 0.005, (0.16, 0.15, 0.09), p.detail, rand=rand)
            for ring, (count, angle, size) in enumerate(((3, 0.95, 1.0), (3, 0.62, 1.0), (3, 0.30, 0.92))):
                for i in range(count):
                    spin = ring * 0.35 + (ring % 2) * np.pi / 3 + i * 2 * np.pi / count + rng.normal(0, 0.10)
                    d = turn(ref, axis, spin)
                    petal(m, pos, d, axis, 0.095 * size * rng.uniform(0.92, 1.08), 0.058 * size, rng, p.detail, rand,
                          open_angle=0.42 + angle * opening, cup=1.0 - 0.35 * opening, ruffle=0.012, round_tip=0.2)

    def _add_candle(self, m, path, index, end) -> None:
        """An upright spike of small white flowers (horse chestnut)."""
        p, rng = self.p, self.rng
        if not end:
            return
        pos, t = path.at(1.0)
        axis = unit(t * 0.35 + X)
        height = rng.uniform(0.21, 0.30)
        spike = curved_path(pos, axis, height, rng, bend=0.06, steps=5)
        tube(m, spike, 0.003, 0.0012, 4, mat=PART, color=(0.13, 0.17, 0.05, 0.2))
        count = {"low": 3, "medium": 4, "high": 5}[p.detail]

        # fewer petals are drawn larger, so the spike stays full
        petal_length, petal_width = (0.0155, 0.0120) if count == 5 else (0.0195, 0.0150)

        def flower(piece):
            for k in range(count):
                d = turn(X, Z, k * 2 * np.pi / count + rng.normal(0, 0.15))
                petal(piece, np.zeros(3), d, Z, petal_length, petal_width, rng, "low", 0.0, open_angle=1.1, cup=0.3)

        kinds = self._flowers(4, flower)
        n = {"low": 40, "medium": 80, "high": 130}[p.detail]
        for i in range(n):
            f = 0.12 + 0.88 * (i + 0.5) / n
            at, t = spike.at(f)
            out = turn(square_to(Y, t), t, i * GOLDEN)
            reach = 0.056 * (1 - f) ** 0.7 * rng.uniform(0.6, 1.1) + 0.006
            m.stamp(kinds[rng.integers(4)], at + unit(out + 0.35 * t) * reach, out + 0.3 * t + rng.normal(0, 0.25, 3),
                    rng.random() * 6.28, rng.random(), rng.uniform(0.85, 1.1))

    def _umbel(self, m, path, spread: float, count: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """End points of a flat-topped, branched flower or fruit head at the tip of a shoot."""
        rng = self.rng
        pos, t = path.at(1.0)
        axis = unit(t * 0.6 + X * 0.45 + self.down * 0.25)
        ref = square_to(Y, axis)
        out = []
        for i in range(count):
            r = np.sqrt((i + 0.5) / count)
            d = turn(ref, axis, i * GOLDEN + rng.normal(0, 0.2))
            p1 = pos + axis * (spread * 0.75 - spread * 0.32 * r ** 2 + rng.normal(0, 0.003)) + d * r * spread
            out.append((p1, unit(axis + 0.4 * d * r)))
        for i in range(0, count, max(1, count // 9)):
            p1 = out[i][0]
            tube(m, Path(np.array([pos, (pos + p1) / 2 + axis * 0.006, p1])), 0.0011, 0.0006, 3, mat=PART,
                 color=(0.10, 0.09, 0.04, 0.2))
        return out

    def _add_rowan(self, m, path, index, end) -> None:
        """A heavy head of orange-red berries."""
        p, rng = self.p, self.rng
        kinds = []
        for shade in (0.8, 0.95, 1.1):
            piece = TwigMesh()
            ball(piece, np.zeros(3), 0.0049, (0.66 * shade, 0.085 * shade, 0.012), p.detail)
            kinds.append(piece.arrays())
        for pos, axis in self._umbel(m, path, 0.052, {"low": 28, "medium": 52, "high": 90}[p.detail]):
            hanging = pos + self.down * 0.012 + rng.normal(0, 0.006, 3)
            m.stamp(kinds[rng.integers(3)], hanging, axis, 0.0, rng.random(), rng.uniform(0.85, 1.12))

    def _add_umbel(self, m, path, index, end) -> None:
        """A flat head of small cream flowers (rowan in spring)."""
        p, rng = self.p, self.rng

        def flower(piece):
            for k in range(4):
                petal(piece, np.zeros(3), turn(X, Z, k * np.pi / 2), Z, 0.0058, 0.0055, rng, "low", 0.0,
                      open_angle=1.3, cup=0.2)

        kinds = self._flowers(2, flower)
        for pos, axis in self._umbel(m, path, 0.050, {"low": 26, "medium": 50, "high": 110}[p.detail]):
            m.stamp(kinds[rng.integers(2)], pos, axis, rng.random() * 6.28, rng.random())

    def _add_catkins(self, m, path, index, end) -> None:
        """Hanging catkins at the tips."""
        p, rng = self.p, self.rng
        pos, t = path.at(1.0)
        for _ in range(int(rng.integers(2, 4))):
            d = unit(t * 0.35 + self.down + rng.normal(0, 0.22, 3))
            spindle(m, pos, d, rng.uniform(0.028, 0.05), 0.0032, hex_rgb(p.fruit_color), p.detail, blunt=0.6,
                    rand=rng.random(), gloss=0.1)

    def _add_alder(self, m, path, index, end) -> None:
        """Small woody cones in a loose bunch."""
        p, rng = self.p, self.rng
        node, t = path.at(0.7)
        for _ in range(int(rng.integers(3, 5))):
            d = unit(t * 0.4 + self.down * 0.8 + rng.normal(0, 0.6, 3))
            pos, axis = self._pedicel(m, node, d, d, 0.014, (0.05, 0.035, 0.02), 0.0008)
            cone(m, pos, axis, rng.uniform(0.013, 0.018), 0.006, hex_rgb(p.fruit_color), p.detail, rng, scales=26)

    def _add_balls(self, m, path, index, end) -> None:
        """Round fruit on long hanging stalks (plane)."""
        p, rng = self.p, self.rng
        node, t = path.at(0.5)
        pos, axis = self._pedicel(m, node, t + self.down, self.down, 0.08, (0.12, 0.12, 0.05), 0.0011)
        ball(m, pos + axis * 0.012, 0.0135, hex_rgb(p.fruit_color), p.detail, rng.random(), gloss=0.05)
        ball(m, pos + axis * -0.022, 0.0125, hex_rgb(p.fruit_color), p.detail, rng.random(), gloss=0.05)

    def _add_olives(self, m, path, index, end) -> None:
        """A few olives among the leaves."""
        p, rng = self.p, self.rng
        for _ in range(int(round(p.ornament * (5 if end else 2)))):
            node, t = path.at(rng.uniform(0.25, 0.85))
            d = unit(self.down + rng.normal(0, 0.5, 3))
            pos, axis = self._pedicel(m, node, d, self.down, 0.014, (0.12, 0.13, 0.05))
            spindle(m, pos, axis, 0.019, 0.0065, hex_rgb(p.fruit_color), p.detail, blunt=0.5, rand=rng.random(),
                    gloss=0.6)

    def _add_cones(self, m, path, index, end) -> None:
        """Seed cones: hanging on spruce, squat and sideways on pine, small and upright on larch."""
        p, rng = self.p, self.rng
        if not end:
            return
        color = hex_rgb(p.fruit_color)
        node, t = path.at(0.2 if p.leaf_type != "needle" else 0.9)
        u = square_to(X, t)
        side = np.cross(t, u) * (1 if index % 2 else -1)
        if p.leaf_type == "needle":
            cone(m, node, unit(self.down + 0.25 * t), rng.uniform(0.09, 0.12), 0.017, color, p.detail, rng, scales=70)
        elif p.leaf_type == "bundle":
            d = unit(side + 0.4 * self.down - 0.3 * t)
            cone(m, node + side * 0.004, d, rng.uniform(0.045, 0.058), 0.019, color, p.detail, rng, scales=52)
        else:
            d = unit(u + 0.3 * t)
            cone(m, node + u * 0.004, d, rng.uniform(0.024, 0.032), 0.011, color, p.detail, rng, scales=34)

    # ---------------------------------------------------------------- conifers

    def _needle_shoot(self, m: TwigMesh, path: Path, density: float = 1.0, start: float = 0.0, open_tip=False,
                      size: float = 1.0) -> None:
        """Needles (or bundles, or tufts) all along ``path``."""
        p, rng = self.p, self.rng
        if self.stage.leaf_share <= 0:
            return
        per_m = p.needles_per_cm * 100 * density * {"low": 0.26, "medium": 0.5, "high": 1.4}[p.detail]
        width = p.needle_width * {"low": 3.6, "medium": 2.3, "high": 1.0}[p.detail]
        bundle = {"needle": 1, "bundle": p.bundle, "tuft": p.bundle}[p.leaf_type]
        n = int(round(per_m * path.length * (1 - start) / bundle))
        if p.leaf_type == "tuft":
            n = max(1, int(round(path.length * (1 - start) / p.tuft_spacing)))
        if n < 1:
            return
        f = start + (1 - start) * (np.arange(n) + rng.random(n)) / n
        az = np.arange(n) * GOLDEN + rng.normal(0, 0.25, n) + rng.random() * 6.28
        base, tang = path.at(f)
        up = all_square_to(X, tang)
        # combing: needles below and above are turned out to the two sides
        radial = unit((np.cos(az) * (1 - 0.92 * p.comb))[:, None] * up + np.sin(az)[:, None] * np.cross(tang, up) + 0.25 * p.comb * up)
        length = p.needle_length * size * self.stage.leaf_scale
        if p.leaf_type == "tuft":
            self._tufts(m, base, tang, radial, length, width)
            return
        ang = np.radians(p.needle_angle) * (1 + rng.normal(0, 0.10, n))
        if open_tip:
            ang = ang * (1 - 0.65 * np.clip((f - 0.72) / 0.28, 0, 1) ** 1.5)
        d = unit(np.cos(ang)[:, None] * tang + np.sin(ang)[:, None] * radial + p.needle_lift * up)
        d = unit(d + rng.normal(0, 0.06, d.shape))
        ln = length * np.clip(1 + rng.normal(0, 0.09, n), 0.6, 1.3)
        ln = ln * (1 - 0.18 * p.comb * np.abs((radial * up).sum(1)))   # needles on the upper side are shorter
        flat_up = unit((1 - p.comb) * np.cross(d, rng.normal(size=d.shape)) + p.comb * 2 * up)
        if bundle == 1:
            needles(m, base, d, flat_up, ln, width, rng, p.detail, curve=0.08, flat=p.comb > 0.6)
            return
        k = p.bundle if p.detail != "low" else max(1, p.bundle // 2)
        for j in range(k):
            a = j * 2 * np.pi / k + 0.6
            across = np.cross(d, radial)
            spread = unit(np.cos(a) * unit(np.cross(d, across)) + np.sin(a) * across)
            leaning = unit(d + 0.11 * spread + rng.normal(0, 0.03, d.shape))
            needles(m, base, leaning, spread, ln, width, rng, p.detail, curve=0.14)

    def _tufts(self, m: TwigMesh, base, tang, radial, length: float, width: float) -> None:
        """Rosettes of soft needles on short spurs (larch)."""
        p, rng = self.p, self.rng
        for q, t, r in zip(base, tang, radial):
            if rng.random() > 0.25 + 0.75 * self.stage.leaf_share:
                continue
            axis = unit(r + 0.25 * t)
            tip = q + axis * 0.006
            spindle(m, q, axis, 0.007, 0.0028, (0.075, 0.05, 0.03), "low", blunt=0.6)
            k = int(p.bundle * {"low": 0.5, "medium": 1, "high": 1.6}[p.detail] * self.stage.leaf_share ** 0.5)
            ref = square_to(Y, axis)
            other = np.cross(axis, ref)
            a = np.arange(k) * GOLDEN
            th = np.radians(82) * np.sqrt((np.arange(k) + 0.5) / max(k, 1))
            out = np.cos(a)[:, None] * ref + np.sin(a)[:, None] * other
            d = unit(np.cos(th)[:, None] * axis + np.sin(th)[:, None] * out + rng.normal(0, 0.08, (k, 3)))
            m.begin_leaf(tip, axis, 0.0)
            needles(m, np.repeat(tip[None], k, 0), d, np.repeat(axis[None], k, 0) + 0.01,
                    length * rng.uniform(0.75, 1.1, k), width, rng, p.detail, curve=0.12)
            m.end_leaf()

    def _spray(self, m: TwigMesh, origin, direction, normal, length: float) -> None:
        """A flat, repeatedly forked spray of scale-covered shoots (cypress, thuja)."""
        p, rng = self.p, self.rng
        pieces = []
        spacing = {"low": 2.0, "medium": 1.35, "high": 0.8}[p.detail]

        def grow(q, d, n, ln, order):
            # each shoot curves a little toward the tip of the spray
            mid = q + d * ln * 0.5 + rng.normal(0, 0.03, 3) * ln
            end = mid + unit(d + 0.22 * lead + rng.normal(0, 0.08, 3)) * ln * 0.5
            pieces.append((q, mid, end, order))
            step = p.spray_spacing * spacing * (1.0 if order == 0 else 0.75)
            if order >= 2 or ln < 1.7 * step:
                return
            count = int(ln / step)
            for i in range(count):
                f = (i + 0.8) / (count + 0.5)
                at = (1 - f) ** 2 * q + 2 * f * (1 - f) * mid + f ** 2 * end
                u = square_to(n + rng.normal(0, 0.18, 3), d)
                s = np.cross(d, u) * (1 if i % 2 else -1)
                a = np.radians(p.needle_angle) * (1.05 - 0.35 * f) + rng.normal(0, 0.10)
                size = ln * (0.50 if order == 0 else 0.42) * (1.0 - 0.75 * f ** 1.5) * rng.uniform(0.7, 1.2)
                grow(at, unit(np.cos(a) * d + np.sin(a) * s), u, max(size, step * 1.1), order + 1)

        lead = unit(direction)
        grow(np.asarray(origin, float), lead, square_to(np.asarray(normal, float), lead), length, 0)
        a, b, c, order = (np.array(x) for x in zip(*pieces))
        r = p.needle_width / 2 * np.where(order == 0, 1.15, 1.0) * {"low": 1.9, "medium": 1.4, "high": 1.0}[p.detail]
        fine = p.detail == "high"
        branchlets(m, a, b, c, r, 6 if fine else 3, 4 if fine else 1, rng, cap=fine)

    def _conifer_end(self, index: int) -> TwigMesh:
        """The growing tip of a conifer branch: a leading shoot with side shoots and buds."""
        p, rng = self.p, self.rng
        m = TwigMesh()
        L = p.twig_length * rng.uniform(0.85, 1.2)
        if p.leaf_type == "scale":
            self._spray(m, np.zeros(3), Z, X, L)
            for _ in range(p.side_shoots):
                d = unit(Z + 0.55 * rng.normal(size=3))
                self._spray(m, Z * L * rng.uniform(0.02, 0.3), d, rng.normal(size=3), L * rng.uniform(0.5, 0.85))
            return m
        path = curved_path(np.zeros(3), Z, L, rng, bend=p.twig_bend, toward=X, pull=p.tip_rise, steps=5)
        tube(m, path, p.twig_radius, p.twig_tip_radius, self.sides, rand=rng.random())
        self._needle_shoot(m, path, open_tip=True)
        self._shoots_beside(m, path, p.side_shoots, 0.05, 0.75, L * p.side_shoot_length, p.side_forks)
        end, t = path.at(1.0)
        if p.bud_length > 0:
            self._bud(m, end, t)
            for s in (-1, 1):
                self._bud(m, end - t * 0.002, unit(t + 0.8 * s * np.cross(t, square_to(X, t))), 0.7)
        self._ornaments(m, path, index, end=True)
        return m

    def _shoots_beside(self, m: TwigMesh, path: Path, count: int, start: float, stop: float, length: float,
                       forks: int) -> None:
        """Needle-bearing side shoots on a conifer axis, mostly to the two sides, each with ``forks`` of its own."""
        p, rng = self.p, self.rng
        for f, az in self._branching(count, start, stop):
            q, t = path.at(f)
            u = square_to(X, t)
            out = np.cos(az) * u + np.sin(az) * np.cross(t, u)
            a = np.radians(p.side_angle) + rng.normal(0, 0.14)
            ls = length * rng.uniform(0.6, 1.25)
            d = unit(np.cos(a) * t + np.sin(a) * out + self.down * p.droop * rng.uniform(0.3, 1.3))
            sub = curved_path(q, d, ls, rng, bend=p.twig_bend, toward=self.down if p.hang else t, pull=0.35, steps=4)
            tube(m, sub, p.twig_tip_radius * 1.15, p.twig_tip_radius * 0.8, self.sides, rand=rng.random(), segments=2)
            self._needle_shoot(m, sub, open_tip=True, size=0.88)
            if forks:
                self._shoots_beside(m, sub, forks, 0.10, 0.80, ls * 0.42, forks=0)
            if p.bud_length > 0 and p.detail != "low":
                end, te = sub.at(1.0)
                self._bud(m, end, te, 0.8)

    def sleeve(self, index: int) -> TwigMesh:
        """Foliage around one unit length of young shoot, with a few side shoots to fill the spray."""
        p, rng = self.p, self.rng
        m = TwigMesh()
        U = p.sleeve_unit
        path = Path(np.array([[0, 0, 0], [0, 0, U * 0.5], [0, 0, U]]))
        if p.leaf_type == "scale":
            n = p.sleeve_shoots
            for i in range(n):
                az = i * GOLDEN + rng.normal(0, 0.4)
                a = np.radians(rng.uniform(28, 60))
                out = np.cos(az) * X + np.sin(az) * Y
                self._spray(m, Z * U * (i + rng.random()) / n, np.cos(a) * Z + np.sin(a) * out, rng.normal(size=3),
                            U * p.sleeve_shoot_length * rng.uniform(0.7, 1.25))
            return m
        self._needle_shoot(m, path, density=p.sleeve_density)
        count = p.sleeve_shoots + (int(rng.integers(-1, 2)) if p.sleeve_shoots > 1 else 0)
        self._shoots_beside(m, path, count, 0.0, 1.0, U * p.sleeve_shoot_length, p.side_forks)
        return m

    def spray(self, index: int) -> TwigMesh:
        """A side shoot of older wood: flat, with shorter shoots left and right in turn, its outer end hanging by ``droop``."""
        p, rng = self.p, self.rng
        m = TwigMesh()
        L = p.spray_length * rng.uniform(0.85, 1.15)
        if p.leaf_type == "scale":
            self._spray(m, np.zeros(3), Z, X, L)
            return m
        path = curved_path(np.zeros(3), Z, L, rng, bend=p.twig_bend, toward=-X, pull=0.9 * p.droop, steps=5)
        thick = p.twig_tip_radius * 1.2
        tube(m, path, thick, p.twig_tip_radius * 0.7, self.sides, rand=rng.random(), segments=3)
        self._needle_shoot(m, path, open_tip=True)
        hand = 1 if rng.random() < 0.5 else -1
        for i in range(p.spray_shoots):
            f = (i + rng.uniform(0.45, 0.95)) / (p.spray_shoots + 0.6)
            q, t = path.at(f)
            u = square_to(X + rng.normal(0, 0.12, 3), t)
            a = np.radians(p.side_angle) + rng.normal(0, 0.14)
            d = unit(np.cos(a) * t + np.sin(a) * hand * (1 if i % 2 else -1) * np.cross(t, u))
            length = L * rng.uniform(0.42, 0.68) * (1.05 - 0.55 * f)
            sub = curved_path(q, d, length, rng, bend=p.twig_bend, toward=unit(0.6 * t - 0.4 * X), pull=0.25 + 0.5 * p.droop, steps=4)
            tube(m, sub, p.twig_tip_radius * 0.9, p.twig_tip_radius * 0.6, self.sides, rand=rng.random(), segments=2)
            self._needle_shoot(m, sub, open_tip=True, size=0.9)
        return m


def hex_rgb(text: str) -> tuple[float, float, float]:
    """Linear RGB from a color such as '#4a6b2f'."""
    h = text.lstrip("#")
    c = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(lin[0]), float(lin[1]), float(lin[2])
