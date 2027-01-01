"""Swing the free ends of locks in the frame of the head. Dimensions in meters."""

import numpy as np

from .hair import TAIL_STEPS
from .surface import step, vertex_normals


class Locks:
    """Keep the bend and the nearby skin of each hair once, from the still pose."""

    def __init__(self, figure, points, style, cloth=None):
        long = style in ("long", "layers", "ponytail")
        # A low root needs room to bend before it meets the neck.
        fraction = .15 if long else .25 if style == "curls" else .50
        self.bend = k = points.shape[1] - TAIL_STEPS - 1 if style == "ponytail" else int(points.shape[1] * fraction)
        self.curls = style in ("curls", "coily", "curly top")
        ear = figure.vertices[figure["ears"]].mean(0)
        x, y, _ = (points[:, -1] - ear).T
        arm = np.linalg.norm(points[:, -1] - points[:, k], axis=1)
        self.slow = step(arm, .075, .22)
        # Nearby ends share a little more or less spring. Tight little coils sway less.
        self.give = step(arm, .005, .075) * (1 + .10 * np.sin(90 * x + 55 * y) + .06 * np.sin(110 * y))
        self.x, self.y = x, y
        self.contacts = []
        self.cloth = []
        if style in ("buzz", "crop", "edged", "slick", "bun"):
            self.give *= 0
            return
        v = figure.vertices
        normal = vertex_normals(v, figure.quads[figure.faces("skin")])
        skin = np.flatnonzero(figure["skin"] & (v[:, 2] > points[..., 2].min() - .06))
        cloud = v[skin] - ear
        square = (cloud**2).sum(1)
        # One lookup per 5 mm cell. Keep the tightest tangent plane in each stretch.
        for part in np.array_split(points[:, k+1:], 12 if long or style == "curls" else 4, axis=1):
            q = part.reshape(-1, 3)
            cell = np.floor((q - ear) / .005).astype(np.int32)
            key = cell @ np.array([1, 512, 512**2], np.int32)
            _, i, back = np.unique(key, return_index=True, return_inverse=True)
            centers = .005 * (cell[i] + .5)
            j = np.concatenate([(square - 2 * block @ cloud.T).argmin(1) for block in np.array_split(centers, 1 + len(i) // 256)])
            at = skin[j][back.ravel()].reshape(part.shape[:2])
            gap = np.einsum("ijk,ijk->ij", part - v[at], normal[at])
            lever = part - points[:, k:k+1]
            size = np.linalg.norm(lever, axis=2)
            col = ((gap - .004) / np.maximum(size, .01)).argmin(1)
            rows = np.arange(len(points))
            h = np.flatnonzero(gap[rows, col] < .015 + .15 * arm)
            pick = h, col[h]
            j = at[pick]
            axis = np.cross(lever[pick], normal[j])[:, :2]
            self.contacts.append((h, j, axis, np.maximum(gap[pick] - .004, 0)))
            if cloth is not None:
                # The cloth rides with the nearby skin but has its own tangent planes.
                r, c = np.nonzero(part[..., 2] < cloth.top + .025)
                if len(r):
                    room, out = cloth(part[r, c])
                    distance = np.full(part.shape[:2], .1)
                    distance[r, c] = room
                    take = (c == distance.argmin(1)[r]) & (room < .012)
                    pick = r[take], c[take]
                    axis = np.cross(lever[pick], out[take])[:, :2]
                    self.cloth.append((pick[0], at[pick], out[take], axis, np.maximum(room[take] - .001, 0)))
        self.normal = normal

    def move(self, points, swing, amount, skin):
        """Bend a fresh copy in place. Skin is the moving body seen from the head, less its rest position."""
        if not self.cloth and (not amount or not any(swing) or not self.give.any()):
            return points
        fast, slow = np.asarray(swing).reshape(2, 6)
        pitch, roll, yaw, lean, up, side = fast[:, None] + (slow - fast)[:, None] * self.slow
        # A lean carries the neck forward by about 30 cm per radian. A turn
        # carries the two sides opposite ways. Gravity pulls the ends downhill.
        gravity = .38 + .27 * self.slow
        x = gravity * up - pitch + (yaw * self.x - .30 * lean) / .10
        y = roll - gravity * side + yaw * self.y / .10
        if self.curls:
            x -= .65 * pitch
            y += .65 * roll
        angle = np.stack([x, y], 1) * (amount * self.give[:, None])
        # Leave some room for skin that slides across the plane at a shoulder.
        push = np.einsum("ij,ij->i", skin, self.normal) + .25 * np.linalg.norm(skin, axis=1)
        # For a small turn, the dot product with lever cross normal is the
        # distance gained. Remove only the part that would cross the plane.
        for h, j, axis, gap in self.contacts:
            need = push[j] - gap - np.einsum("ij,ij->i", angle[h], axis)
            along = np.maximum(need, 0) / np.maximum(np.einsum("ij,ij->i", axis, axis), .0001)
            angle[h] += along[:, None] * axis
        for h, j, out, axis, gap in self.cloth:
            shift = skin[j]
            need = np.einsum("ij,ij->i", shift, out) + .20 * np.linalg.norm(shift, axis=1)
            need -= gap + np.einsum("ij,ij->i", angle[h], axis)
            angle[h] += axis * (np.maximum(need, 0) / np.maximum(np.einsum("ij,ij->i", axis, axis), .0001))[:, None]
        # Rotate about two axes through the bend. Even a curled end keeps its full length.
        a, b = np.clip(angle.T, -.17, .17)
        c, d, s, t = np.cos(a), np.cos(b), np.sin(a), np.sin(b)
        turn = np.stack([d, np.zeros_like(a), -t, s * t, c, s * d, c * t, -s, c * d], 1).reshape(-1, 3, 3)

        k = self.bend
        pivot = points[:, k:k+1]
        ends = points[:, k+1:]
        np.matmul(ends, turn, out=ends)
        ends += pivot - pivot @ turn
        return points
