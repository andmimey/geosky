"""From standing into one step. Keep the same cloth, with its folds and its speed."""
import numpy as np

from .. import hand_pose
from .body import Person, after

# Both stops fall on whole frames. If the first try fails, give the sleeves more room.
DRAPE = dict(fps=20, rooms=((0.023, 0), (0.023, 4)))


def turns(model, identity, seed, shoes=None, moment=None):
    """The same walk as in a scene, on level ground."""
    from .. import poses
    from ..shoes import chosen, height
    body = poses.Body(model, identity)
    feet = chosen(shoes)
    return poses.solve(body, "walk", seed=seed, moment=moment, fingers=body.hands(),
                       soles_high=height(feet) if feet else 0.0)[0]


class Walker(Person):
    def __init__(self, identity, rotations):
        super().__init__(identity=identity)
        self.poses["given"] = self.hang()
        self.poses["walk"] = self.clear_hips(rotations)

    def clear_hips(self, rotations):
        """A swinging thumb can hook the trousers halfway through the step. Open just that arm."""
        start = self.poses["given"]
        end = np.array(rotations, float)
        for _ in range(5):
            gap = np.min([hand_pose._rooms(self.m, self.at(start + t * (end - start))[0])
                          for t in (0.25, 0.5, 0.75, 1.0)], axis=0)
            if min(gap) >= 0.014:
                break
            for side, sign, room in zip(("left_arm", "right_arm"), (-1, 1), gap):
                if room < 0.014:
                    k = self.J[side]
                    turn = self.m.orient[k].T @ np.radians([0, sign * 2, 0])
                    end[k] = after(turn, end[k])
        return end

    def path(self, names, steps=40):
        """Take about half a second for the step, after the slow lowering of the arms."""
        if names[-1] == "walk":
            steps = max(1, round(steps * 0.55 / 1.5))
        return super().path(names, steps)
