"""Shoes as the cloth feels them: a closed shell around each foot that is part of the body for the solver only.

    shell = Shells(person, ShoeParams(model="sneaker"))
    more, tri = shell.frames(body_frames, grown)       # grown 0: hidden in the foot, 1: the outside of the shoe

While the pieces are sewn the shells are as narrow as the feet, so that flat cloth closes around the legs as it does barefoot; they
grow when the feet are through the trousers and nearly flat. The bow counts with the shoe: cloth lies on it.
"""
import numpy as np

from geosky.people.shoes import height


def worn_with(params):
    """The shoes as far as they matter to the cloth, in words: another model or sole is another garment. Barefoot is ""."""
    return f"{params.model} {1000 * height(params):.1f} mm" if params else ""


class Shells:
    def __init__(self, person, params):
        from geosky.people import shoes
        self.person, self.feet = person, []
        self.rest, self.joints = (np.asarray(x, float) for x in person.m.shape(person.identity)[:2])
        for side in ("left", "right"):
            foot = shoes.Foot(self.rest, self.rest, self.joints, person.dominant, person.J, side)
            hull, tri = shoes.outside(foot, params)
            s = np.clip(hull[:, 1] / foot.length, 0.10, 0.85)                # small, it lies around a line through the middle of the foot
            line = np.c_[np.zeros(len(s)), s * foot.length, np.interp(s, (0.1, 0.5, 0.85), (0.030, 0.026, 0.011))]
            # its sole is where it will be from the start: a sole that grows down drags the hem along and catches it
            small = np.c_[np.full((len(s), 2), 0.25), np.where(hull[:, 2] < line[:, 2], 1.0, 0.4)]
            self.feet.append((side, hull, line + small * (hull - line), tri))

    def frames(self, body, grown):
        """The shells for every frame of the body (frames, vertices, 3), and their triangles."""
        from geosky.people import shoes
        out, tris, n = [], [], 0
        for side, hull, small, tri in self.feet:
            moved = []
            for v, g in zip(body, grown):
                foot = shoes.Foot(self.rest, v, self.joints, self.person.dominant, self.person.J, side)
                moved.append(foot.place(small + g * (hull - small)))
            out.append(np.array(moved, np.float32))
            tris.append(tri + n)
            n += len(hull)
        return np.concatenate(out, axis=1), np.concatenate(tris)
