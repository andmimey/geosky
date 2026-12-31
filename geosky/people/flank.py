"""The line from the ribs over the waist to the thigh, as one long curve.

GNM's bodies vary in how the hip sets in below the waist, and a narrow waist and a narrow jaw asked for together (``traits``) push that far
out: the outline goes in at the waist and steps out again like a shelf. ``smooth`` moves the sides of the trunk, and nothing else, until the
outline turns no more sharply than ``LIMIT``. Breadth of waist and hip stay as they are, and so does every vertex of head, neck and arms.
``Model.shape`` calls it for everyone; who is within the limit is left alone."""
import numpy as np

#: how sharply the outline may turn outward over the hip and inward at the waist, in 1/m. The average body has 4.5 and 7.3 on this mesh.
LIMIT = {"hip": 5.0, "waist": 9.0}
STEP, BLUR = 0.006, 0.010                                                       # meters: between two heights, and of the smoothing
FROM, TO = 0.47, 0.69                                                           # shares of the height in which it may move
FADE = 0.03                                                                     # and over which it sets in
#: shares of the height where ``tape`` measures waist and hip: there the breadth stays, and at the points of ``traits`` it stays exactly
PINS = (0.603, 0.525, 0.505)
#: what counts how much against a turn of 1/m over the limit: a millimeter moved, one at a pin, and a bend of 1/m in the move itself
FAR, PIN, WAVE = 0.003, 1.0, 0.02


class _Flank:
    def __init__(self, model):
        names = np.array(model.joint_names)[np.asarray(model.control)[np.asarray(model.w_idx)[:, 0]]]
        skin = np.asarray(model.group("skin_exterior")) > 0
        self.skin = np.flatnonzero(skin)
        body = skin & np.isin(names, ["hips", "spine_1", "spine_2", "spine_3", "left_leg", "right_leg"])
        q = np.asarray(model.quads)
        q = q[body[q].all(1)]
        e = np.unique(np.sort(np.stack([q, np.roll(q, -1, 1)], 2).reshape(-1, 2), 1), axis=0)
        v = np.asarray(model.template, float)
        low, top = v[skin, 2].min(), v[skin, 2].max()
        mid = v[e].mean(1)
        height = (mid[:, 2] - low) / (top - low)
        reach = (height > FROM - 0.08) & (height < TO + 0.08)
        from .traits import landmarks
        marks = landmarks(model)
        self.marks = {s: np.array([int(np.ravel(p)[0]) for n in ("waist_width", "hip_width") for p, _, sign in marks[n] if sign == s]) for s in (1, -1)}
        self.edges = {s: e[(s * mid[:, 0] > 0.05) & reach] for s in (1, -1)}
        own = (np.asarray(model.template)[:, 2] - low) / (top - low)
        self.body = np.flatnonzero(body & (own > FROM - 0.08) & (own < TO + 0.08))
        n = int(np.ceil(3 * BLUR / STEP))
        g = np.exp(-0.5 * (np.arange(-n, n + 1) * STEP / BLUR) ** 2)
        self.turn = np.convolve(g / g.sum(), [1.0, -2.0, 1.0]) / STEP ** 2       # smoothing and second derivative in one

    def outline(self, v, side):
        """Heights as shares of the figure, how far out the body reaches there, and how sharply that turns (positive inward)."""
        low, top = v[self.skin, 2].min(), v[self.skin, 2].max()
        pad = len(self.turn) // 2
        z = np.arange(low + FROM * (top - low) - pad * STEP, low + TO * (top - low) + (pad + 0.5) * STEP, STEP)
        e = self.edges[side]
        a, b = v[e[:, 0]], v[e[:, 1]]
        rise = b[:, 2] - a[:, 2]
        t = (z[:, None] - a[:, 2]) / np.where(np.abs(rise) < 1e-9, 1e-9, rise)
        x = np.where((t >= 0) & (t <= 1), side * (a[:, 0] + t * (b[:, 0] - a[:, 0])), -np.inf).max(1)
        return z, (z - low) / (top - low), x, np.convolve(x, self.turn, "valid")


def smooth(model, v, passes: int = 3) -> np.ndarray:
    """``v`` with its flanks within ``LIMIT``; the same array if they are already."""
    for _ in range(passes):                                                      # what lies furthest out may be another vertex afterwards
        before, v = v, _once(model, v)
        if v is before:
            break
    return v


def _once(model, v, rounds=12):
    if getattr(model, "_flank", None) is None:
        model._flank = _Flank(model)
    f, start = model._flank, np.asarray(v, float)
    out = None
    for side in (1, -1):
        z, share, x, turn = f.outline(start, side)
        if not np.isfinite(x).all() or (turn.max() <= LIMIT["waist"] and turn.min() >= -LIMIT["hip"]):
            continue
        n, pad = len(z), len(f.turn) // 2
        D = np.zeros((len(turn), n))
        for k in range(len(turn)):
            D[k, k:k + len(f.turn)] = f.turn
        # all in millimeters: how far it moves, that the move is smooth itself, and that waist and hip keep their breadth
        free = np.clip(np.minimum(share - FROM, TO - share) / FADE, 0.0, 1.0)
        D, bend = D * 0.001, np.diff(np.eye(n), 2, axis=0) * 0.001 / STEP ** 2
        still = sum(np.exp(-0.5 * ((share - p) / 0.004) ** 2) for p in PINS)
        hold = np.diag(FAR + PIN * still + 10.0 * (1 - free) ** 2 + 1e4 * (free <= 0)) + WAVE * bend.T @ bend
        at = (start[f.marks[side], 2] - z[0]) / STEP                             # between which two heights the points lie
        k = np.arange(len(at))
        point = np.zeros((len(at), n))
        point[k, at.astype(int)], point[k, at.astype(int) + 1] = 1 - at % 1, at % 1
        hold += 1e3 * point.T @ point
        move, near = np.zeros(n), np.zeros(len(turn), bool)
        for _ in range(rounds):
            now = turn + D @ move
            near |= (now > LIMIT["waist"]) | (now < -LIMIT["hip"])
            goal = np.clip(now, -LIMIT["hip"], LIMIT["waist"]) - turn
            A = D[near]
            move = np.linalg.solve(hold + A.T @ A, A.T @ goal[near])
        move *= 0.001
        if out is None:
            out = start.copy()
        p = start[f.body]
        far = np.interp(p[:, 2], z, x)
        lateral = np.clip(side * p[:, 0] / far, 0.0, 1.0)
        out[f.body, 0] += side * np.interp(p[:, 2], z, move, left=0.0, right=0.0) * lateral ** 2
    return v if out is None else out.astype(np.asarray(v).dtype)
