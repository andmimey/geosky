"""Trims picked up from the neck and the sleeves of the sewn raglan."""
import numpy as np

from .finish import _sheet, _thread, _unit


def sweatshirt(f, fine):
    """Lay the pocket over the folds. Stand the two sloping openings free."""
    k = f.names.index("tee front")
    neck = f._seam("neck front")
    x, top = neck[len(neck) // 2]
    low = f.flat[f.piece == k, 1].min() + .058
    t = np.linspace(0, 1, 49)[:, None]
    u = np.linspace(-1, 1, 91)
    width = np.interp(t, [0, .24, .83, 1], [.168, .168, .096, .093])
    grid = np.stack(np.broadcast_arrays(x + u * width, low + t * min(.191, .46 * (top - low))), -1)
    arch = np.sin(np.pi * t) * (.008 + .004 * np.cos(6 * u + 3 * t))
    yield f._patch("pouch", k, grid, .003 + arch)
    for side in (0, -1):
        line = grid[12:41, side]
        lip = line + (.012 if side == 0 else -.012, 0)
        lift = .005 + arch[12:41, side, None]
        yield f._patch("pocket facing", k, np.linspace(line, lip, 5, axis=1), lift)
        if fine:
            yield f._sewn(k, grid[1:-1, side], .004)
    if fine:
        for row in (0, -1):
            yield f._sewn(k, grid[row], .0048)
    rim = yield from hood(f)
    for sign in (-1, 1):
        t = np.linspace(0, 1, 61)
        line = np.c_[x + sign * (.033 + .012 * np.sin(4 * t) + .008 * t), top - .003 - (.188 + sign * .012) * t]
        cord, ok = f.onto(k, line, .005 + .003 * (1 - t)**4)
        cord = cord[ok]
        if len(cord) < 6:
            continue
        eye = rim[60 + 6 * sign]
        angle = np.linspace(0, 2 * np.pi, 21)
        loop = eye + .005 * np.c_[np.cos(angle), sign * .25 * np.cos(angle), np.sin(angle)]
        yield _thread("tip", loop[None], .0014)
        cord = np.vstack([eye + [0, .003, 0], eye - [0, .005, .003], cord])
        for _ in range(12):
            cord[2:-1] = .25 * cord[1:-2] + .5 * cord[2:-1] + .25 * cord[3:]
        yield _thread("drawstring", cord[None], .0031)
        yield _thread("tip", cord[None, -5:], .0037)


def neckline(f):
    """Read the sewn neck from centre back round to centre back."""
    ring = []
    for side in ("front", "back"):
        uv = f._seam("neck " + side)
        ring.append(f.onto(f.names.index("tee " + side), uv, 0.)[0])
    p = np.vstack(ring)
    centre = p.mean(0)
    way = _unit(p[:, :2] - centre[:2])
    angles = np.arctan2(way[:, 0], -way[:, 1])
    a = np.linspace(-np.pi, np.pi, 121)
    rim = np.stack([np.interp(a, angles, row, period=2 * np.pi) for row in p.T], 1)
    out = np.c_[np.sin(a), -np.cos(a), np.zeros(len(a))]
    return rim, out


def hood(f):
    """The turned edge stands up over the shoulder. The crown drops against the back,
    with a narrow valley down the seam and the two sides rolled in over the lining."""
    rim, out = neckline(f)
    a = np.linspace(-np.pi, np.pi, len(rim))
    h = .022 + .048 * np.sin(a / 2)**2
    t = np.linspace(0, 1, 15)[:, None]
    roll = np.sin(np.pi * t)
    rise = rim + (.004 + .012 * roll - .010 * t)[:, :, None] * out
    rise[:, :, 2] += t * h
    flap = rise[-1] - .012 * out - [0, 0, .006]
    yield _sheet("cowl", np.concatenate([rise, flap[None], (rim - .009 * out)[None]]))

    back = f._seam("neck back")
    x, high = back[len(back) // 2]
    u = np.linspace(-1, 1, 69)[None]
    t = np.linspace(0, 1, 65)[:, None]
    width = .084 + .061 * np.sin(np.pi * t)**.72 - .025 * t**6
    uv = np.stack([x - width * u, high - .004 - (.258 - .037 * u**2) * t], -1)
    k = f.names.index("tee back")
    base, ok = f.onto(k, uv.reshape(-1, 2), .006)
    base, ok = base.reshape(*uv.shape[:2], 3), ok.reshape(uv.shape[:2])
    for row, valid in zip(base, ok):
        if valid.sum() >= 2 and not valid.all():
            ids = np.flatnonzero(valid)
            for i, j in ((ids[0], ids[1]), (ids[-1], ids[-2])):
                missing = np.flatnonzero((np.arange(len(row)) - i) * (i - j) > 0)
                row[missing] = row[i] + (missing - i)[:, None] * (row[i] - row[j]) / (i - j)
    # Two leaves joined at the crown. The near one rolls over, then returns into the neck.
    full = np.sin(np.pi * t)**.6
    lip = np.exp(-((abs(u) - .80 + .20 * t + .11 * np.sin(7 * t + u)) / .22)**2)
    cover = base.copy()
    cover[:, :, 1] += .005 + full * (.018 + .026 * lip + .009 * np.cos(8 * u + 8 * t))
    cover[:, :, 2] += .010 * full * np.sin(5 * u + t) - .020 * full * (1 - u**2)
    cover[:, :, 0] += .011 * full * np.sin(6 * t)
    # Pick up the back of the roll with both layers and ease into the crown.
    join = np.linspace(92, 148, u.size) % 120
    for surface, line in ((base, rim), (cover, rise[-1])):
        edge = np.stack([np.interp(join, np.arange(len(a)), row) for row in line.T], 1)
        surface += (1 - t[:, :, None])**4 * (edge - surface[0])
    yield _sheet("hood", cover)
    yield _sheet("lining", base[:, ::-1])
    for side in (0, -1):
        phi = np.linspace(0, np.pi, 11)[:, None, None]
        roll = .5 - .5 * np.cos(phi)
        edge = (1 - roll) * base[:, side] + roll * cover[:, side]
        edge[:, :, 0] += (.016 if side == 0 else -.016) * np.sin(phi[:, :, 0]) * full.T
        yield _sheet("hood edge", edge)
    yield _sheet("crown", np.linspace(base[-1], cover[-1], 4))
    yield _thread("hood seam", cover[None, :, cover.shape[1] // 2], .0018)
    return rise[6]


def track(f, fine):
    """A cuff at the ankle, a single piping along the sleeve and a zip to the chin."""
    from .pattern import length, resample
    if f.style == "track_pants":
        for k, name in enumerate(f.names):
            if name.startswith(("front", "back")):
                at = np.flatnonzero(f.piece == k)
                hem = f.flat[at[:2 + np.argmax(f.seam_flat[at[1:]] == 0)]]
                ribs = round(length(hem) / .004)
                edge = resample(hem, ribs * (5 if fine else 1))
                grid = np.linspace(edge, edge + (0, .044), 13)
                phase = np.linspace(0, 2 * np.pi * ribs, len(edge))
                yield f._patch("rib", k, grid, .002 - .00037 * np.cos(phase))
                yield f._welt(k, grid[-1], .0025)
        return
    for tag in "LR":
        k = f.names.index("sleeve " + tag)
        sleeve = f.flat[f.piece == k]
        centre, high = sleeve[sleeve[:, 1].argmax()]
        low = sleeve[:, 1].min()
        grid = np.stack(np.meshgrid(centre + np.linspace(-.004, .004, 7), np.linspace(low + .06, high, 191)), -1)
        yield f._patch("binding", k, grid, .0018 + .001 * np.sin(np.linspace(0, np.pi, 7)))
    rim, out = neckline(f)
    t = np.linspace(0, 1, 14)[:, None, None]
    # Cut deeper in front so the two ends of the band close at the same height.
    stand = rim + (.002 + .004 * np.sin(np.pi * t) - .009 * t) * out
    stand[:, :, 2] += t[:, :, 0] * np.clip(rim[:, 2].mean() + .042 - rim[:, 2], .026, .071)
    yield _sheet("stand", np.concatenate([stand, stand[::-1] - .004 * out]))
    k = f.names.index("tee front")
    neck = f._seam("neck front")
    x, high = neck[len(neck) // 2]
    low = f.flat[f.piece == k, 1].min()
    grid = np.stack(np.meshgrid(x + np.linspace(-.010, .010, 11), np.linspace(low, high, 201)), -1)
    yield f._patch("zip tape", k, grid, .0019)
    teeth, ok = f.onto(k, grid[:, 5], .0031)
    line = np.vstack([teeth[ok], stand[:, 60] - [0, .0015, 0]])
    for _ in range(10):
        line[1:-1] = .25 * (line[:-2] + line[2:]) + .5 * line[1:-1]
    # The tape turns down into the front seam under both rows of teeth.
    yield _sheet("zip tape", line[:, None] + [[-.003, .008, 0], [-.002, 0, 0],
                                              [.002, 0, 0], [.003, .008, 0]])
    yield _thread("zipper", line[None], .0027)
    if fine:
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        chain = np.stack([np.interp(np.arange(0, along[-1], .0032), along, row) for row in line.T], 1)
        yield _thread("zipper", chain[:, None] + [[-.003, -.001, 0], [.003, -.001, 0]], .001)

    pull = line[-2] + np.array([[0, 0, 0], [0, -.007, -.005], [.005, -.010, -.024],
                                 [-.004, -.010, -.024], [-.002, -.007, -.005], [0, 0, 0]])
    yield _thread("tip", pull[None], .002)
