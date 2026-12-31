"""Dressing a person: flat pieces of cloth are sewn together around the body, fall, and come to rest on it.

    from geosky.people import cloth
    worn, report = cloth.drape(arrays, job)          # what a dressing job holds, see below
    worn["tee"]                                      # where each vertex of the tee ends up, meters

It runs on the processor, in the compiled core (``geosky native``), and needs nothing else. The same input gives the
same output to the last bit, whatever the number of threads.

``arrays`` holds the body as key frames, ``body`` (frames, vertices, 3) with ``times`` in seconds and ``body_tri``, and
for each garment, by its name: ``tee_uv`` the flat pattern in meters, ``tee_start`` where its vertices begin, clear of
the body and of each other, ``tee_tri``, ``tee_ties`` the pairs of vertices that are sewn together, and ``tee_firm``, 1
where the cloth is doubled (bands and hems). A seat may be given as ``seat_v`` and ``seat_tri``.

``job`` lists the garments from the inside out and says what they are made of and what happens when: the seams close and
are joined, the cloth gets its weight and slides into place, the body moves to its pose, friction comes on, everything
comes to rest. Stiffness against
stretch is divided by the weight of the cloth, m2/s2. How stiffly it bends is best said by a fabric in :data:`FABRICS`,
``"param": {"fabric": "suiting", ...}``, or by ``"bending"`` in N m and ``"weight"`` in kg/m2.

``report["version"]`` is the number of the solver. It goes up with every change after which the same job comes out
differently, so finished garments can be kept by it.

``report["finished"]`` is the verdict: True only if the seams are closed, the cloth is outside the body and not through
itself, nowhere stretched past its limit, and at rest. If not, ``report["why"]`` says what is wrong, in words.

How it works, and where the method was published, is told in native/src/cloth.rs.
"""

from __future__ import annotations

import time

import numpy as np

from .. import native

#: What the solver is told besides the job. Lengths in meters, times in seconds.
RULES = {
    "step": 0.00025,          # the longest time step
    "sewing_step": 0.0005,    # the same while the seams close
    "fastest": 2.5,           # no cloth moves faster than this, m/s
    "push_out": 0.5,          # how fast cloth that is too close is pushed away, m/s
    "untangle": 0.3,          # how fast cloth that has got through cloth is drawn back, m/s
    "ahead": 0.4,             # share of the sewing time by which corners of several seams are closed before the rest,
    "corner": 12,             # and over how many rows of vertices this fades
    "closed": 0.0005,         # so far apart, in meters, seams may be when they are joined, unless the job's time is up
    "inner": 0.25,            # share of it by which the first garment of a job, which lies underneath, is closed before the last
    "carry": 0.99,            # share of the pull in the cloth that is carried from one step to the next
    "stiffest": 5.0,          # vertices for which stiffness * step^2 / mass is above this get more inertia
    "calm_stretch": 0.0015,   # inner friction of the cloth when stretched and when bent, as a time
    "calm_bend": 0.02,
    "air": 3.0,               # share of its speed that cloth loses in a second, while it falls
    "sewing": 40.0,           # the same while the seams close: slow and without swing
    "rest": 0.35,             # the last seconds, in which the cloth is brought to rest
    "resting": 25.0,
    "last": 0.002,            # share of the fastest speed that is still allowed in the end
    "bend": 1e-5,             # bending stiffness over weight, m4/s2, for each unit of "bend", where a job does not name its fabric
    "watch": 0.25,            # so long the cloth goes on without the brake afterwards, only to see whether it stays
    "stays": 2.0,             # mm that it may move meanwhile; one vertex in a thousand, pinched somewhere, may move
    "trembles": 5.0,          # up to this
    "limit": 0.28,            # the most that cloth stretches along warp and weft, where the job says nothing
    "longest": 1.5,           # an edge longer than this, over its length in the pattern, counts as failed
    "crossings": 5,           # so many edges may pass through cloth or skin before the result counts as failed
    "patience": 3,            # how often it may settle once more if it moved further
    "clearance": 0.0030,      # between the skin and the middle of the cloth
    "thick": 0.0010,          # between the middles of two layers
    "threads": 0,             # 0: as many as is useful here
}


#: Fabrics by their weight, kg/m2, and bending stiffness, N m (that is N m2 for each meter of width), as measured on the
#: Kawabata instruments by Ramaiah, Radhalakshmi and Nachane, "Comparative analysis of low-stress mechanical properties of
#: woven and knitted apparel fabrics", table 3 (0.0066, 0.0162, 0.0270 and 0.1249 gf cm2/cm; 1 gf cm2/cm = 9.807e-5 N m).
FABRICS = {
    "jersey": {"weight": 0.1255, "bending": 0.65e-6},              # single jersey, cotton, as for underwear
    "firm jersey": {"weight": 0.1586, "bending": 1.59e-6},         # single jersey, cotton with 5% elastane, as for outerwear
    "shirting": {"weight": 0.1252, "bending": 2.65e-6},            # plain weave, cotton
    "suiting": {"weight": 0.2460, "bending": 12.25e-6},            # plain weave, cotton
}


def _core():
    if native.core is None:
        raise RuntimeError(f"Clothes need the compiled core of geosky, which is {native.state}.")
    return native.core


def timeline(job: dict) -> dict:
    """When the seams close, the weight comes, and how friction and bending change; as the job says, or made from its times."""
    if "timeline" in job:
        return job["timeline"]
    sew, fall, tug = job["sew"], job["fall"], job.get("tug", 1.0)
    done, slide = sew + job["hold"], job.get("slides", 0.5)
    free = job.get("free", done + fall + 0.10)
    at = [0.0, done, done + slide * fall, done + fall, done + fall + 0.05, free, free + 0.08, 1e3]
    weight = [[0.0, 0.0], [done, 0.0], [done + 0.45 * fall, -9.8 * tug], [done + 0.7 * fall, -9.8 * tug], [done + fall, -9.8]]
    if "free" in job:
        pull = -9.8 * job.get("pull", tug)
        weight += [[free - 0.55, -9.8], [free - 0.45, pull], [free - 0.12, pull], [free, -9.8]]
    garments = {}
    for g in job["garments"]:
        rub, soft = g["param"]["friction"], g["param"]["bend"]
        grip, slip = g.get("grip", 0.0), g.get("slide", 0.0)
        garments[g["name"]] = {"friction": [list(p) for p in zip(at, [0.0, 0.0, grip, grip, slip, slip, rub, rub])],
                               "bend": [list(p) for p in zip(at, [soft * g["press"]] * 3 + [soft] * 5)]}
    return {"stitch-closing": [[0.0, 1.0], [sew, 0.0]], "stitch-join-time": done, "gravity": weight, "garments": garments}


def join(n: int, ties: np.ndarray) -> np.ndarray:
    """Numbers 0, 1, 2... for ``n`` vertices, the same for those that ``ties`` sew together."""
    root = np.arange(n)
    while len(ties):
        before = root.copy()
        low = np.minimum(root[ties[:, 0]], root[ties[:, 1]])
        for k in (0, 1):
            np.minimum.at(root, ties[:, k], low)
        root = root[root]
        if np.array_equal(root, before):
            break
    return np.unique(root, return_inverse=True)[1].reshape(-1)


def rows_from_corners(group: np.ndarray, tri: np.ndarray, most: int) -> np.ndarray:
    """How many rows of vertices each vertex is away from the nearest corner where several seams meet, up to ``most``."""
    away = np.where(np.bincount(group) > 2, 0, most)
    t = group[tri]
    side = np.unique(np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0)
    for _ in range(most):
        new = away.copy()
        for a, b in (side.T, side.T[::-1]):
            np.minimum.at(new, b, away[a] + 1)
        away = new
    return away[group]


def _mean(x: np.ndarray, group: np.ndarray) -> np.ndarray:
    count = np.bincount(group)
    return np.stack([np.bincount(group, x[:, k]) / count for k in range(x.shape[1])], axis=1)


class _Garments:
    """All garments of a job as one mesh."""

    def __init__(self, arrays, job, rules):
        self.names = [g["name"] for g in job["garments"]]
        self.size = [len(arrays[f"{k}_uv"]) for k in self.names]
        self.first = np.r_[0, np.cumsum(self.size)]
        self.x = np.vstack([arrays[f"{k}_start"] for k in self.names]).astype(float)
        uv = np.vstack([arrays[f"{k}_uv"] for k in self.names]).astype(float)
        self.tri = np.vstack([arrays[f"{k}_tri"].astype(np.int64) + f for k, f in zip(self.names, self.first)])
        self.ties = np.vstack([arrays[f"{k}_ties"].astype(np.int64).reshape(-1, 2) + f for k, f in zip(self.names, self.first)])
        self.rest = uv[self.tri].reshape(-1, 6)
        vertex, fabric = [], []
        for number, (g, k) in enumerate(zip(job["garments"], self.names)):
            n, p = self.size[number], g["param"]
            firm = np.asarray(arrays.get(f"{k}_firm", np.zeros(n)), float)
            of = firm[arrays[f"{k}_tri"]].mean(axis=1)
            times = lambda key, w: 1.0 + (g.get("firm", {}).get(key, 1.0) - 1.0) * w
            young = p["young-mod"] * times("young-mod", of)
            shear = young * p.get("shear-scale", 1.0) / (2.0 * (1.0 + p.get("poiss-rat", 0.35)))
            limit = p.get("strain-limit", 0.0) or rules["limit"]
            # A named fabric, or "bending" (N m) and "weight" (kg/m2), says how stiff the cloth is; "bend" then only counts relatively
            of_kind = {**FABRICS[p["fabric"]], **p} if "fabric" in p else p
            unit = of_kind["bending"] / of_kind["weight"] / p["bend"] if "bending" in of_kind else rules["bend"]
            fabric.append(np.c_[np.ones(len(of)), young, young, shear, times("bend", of) * unit, np.full(len(of), limit)])
            pinned = np.asarray(arrays.get(f"{k}_pinned", np.zeros(n)), float)
            vertex.append(np.c_[pinned, np.full(n, number), times("friction", firm), np.full(n, 0.5 * rules["thick"]), np.full(n, rules["clearance"])])
        self.vertex, self.fabric = np.vstack(vertex), np.vstack(fabric)

    def split(self, x):
        return {k: x[a:b] for k, a, b in zip(self.names, self.first, self.first[1:])}


class _Skin:
    """The body, and the seat if there is one, as one moving surface."""

    def __init__(self, arrays, job):
        body = np.asarray(arrays.get("body", np.zeros((len(arrays["times"]), 0, 3))), np.float32)
        tri = np.asarray(arrays.get("body_tri", np.zeros((0, 3))), np.int64)
        rub = np.full(len(tri), job.get("body", {}).get("friction", 0.4), float)
        self.fold = np.asarray(arrays["body_fold"], bool)[tri].any(axis=1) if "body_fold" in arrays else np.zeros(len(tri), bool)
        if "seat_v" in arrays:
            seat = np.broadcast_to(np.asarray(arrays["seat_v"], np.float32), (len(body), *arrays["seat_v"].shape))
            tri = np.vstack([tri, np.asarray(arrays["seat_tri"], np.int64) + body.shape[1]])
            rub = np.r_[rub, np.full(len(tri) - len(rub), 0.3)]
            self.fold = np.r_[self.fold, np.zeros(len(tri) - len(self.fold), bool)]
            body = np.concatenate([body, seat], axis=1)
        self.v, self.tri, self.rub, self.times = np.ascontiguousarray(body), tri, rub, np.asarray(arrays["times"], float)


def _table(job, line, rules, end):
    """The rows over time that the compiled solver goes by."""
    names, joined = [g["name"] for g in job["garments"]], line["stitch-join-time"]
    slow = [(0.0, rules["sewing"]), (joined, rules["sewing"]), (joined + 0.05, rules["air"]), (end - rules["rest"], rules["air"]), (end - 0.4 * rules["rest"], rules["resting"])]
    still = [(end - rules["rest"], 1.0), (end - 0.2 * rules["rest"], rules["last"])]      # and what trembles comes to a stand
    columns = [line["gravity"], line["stitch-closing"], slow, still] + [line["garments"][k]["friction"] for k in names] + [line["garments"][k]["bend"] for k in names]
    columns += [line["garments"][k].get("shrink-x", [[0.0, 1.0]]) for k in names]
    when = np.unique(np.concatenate([[t for t, _ in c] for c in columns]))
    return when, np.stack([np.interp(when, *zip(*c)) for c in columns], axis=1)


def problems(arrays, job: dict) -> list[str]:
    """What is wrong with a job, a sentence for each thing, before any time is spent on it. Empty if nothing is."""
    arrays = {k: arrays[k] for k in (arrays.files if hasattr(arrays, "files") else arrays)}
    core, found = _core(), []
    names = [g["name"] for g in job["garments"]]
    need = ["times"] + [f"{k}_{part}" for k in names for part in ("uv", "tri", "start", "ties")]
    if any(k in arrays for k in ("body", "body_tri")):
        need += ["body", "body_tri"]
    missing = [k for k in need if k not in arrays]
    if missing:
        return [f"The job lacks {', '.join(missing)}."]

    def some(which):
        """The first few numbers of a list, to look at."""
        which = np.flatnonzero(which)
        return f"{len(which)} ({', '.join(map(str, which[:5]))}{', ...' if len(which) > 5 else ''})"

    for k, v in arrays.items():
        if np.issubdtype(np.asarray(v).dtype, np.floating) and not np.isfinite(v).all():
            found.append(f"{k} holds numbers that are not finite.")
    for k in names:
        uv, start, tri, ties = np.asarray(arrays[f"{k}_uv"], float), np.asarray(arrays[f"{k}_start"], float), np.asarray(arrays[f"{k}_tri"]), np.asarray(arrays[f"{k}_ties"]).reshape(-1, 2)
        n = len(uv)
        if len(start) != n:
            found.append(f"{k}: the pattern has {n} vertices and the start position {len(start)}.")
            continue
        if ((tri < 0) | (tri >= n)).any():
            found.append(f"{k}: triangles name vertices that are not there: {some(((tri < 0) | (tri >= n)).any(axis=1))}.")
            continue
        if ((ties < 0) | (ties >= n)).any():
            found.append(f"{k}: ties name vertices that are not there: {some(((ties < 0) | (ties >= n)).any(axis=1))}.")
        alone = np.bincount(tri.ravel(), minlength=n) == 0
        if alone.any():
            found.append(f"{k}: vertices that belong to no triangle: {some(alone)}.")
        area = 0.5 * np.abs(np.linalg.det(uv[tri[:, 1:]] - uv[tri[:, :1]]))
        if (area < 1e-9).any():                                            # a thousandth of a square millimeter
            found.append(f"{k}: triangles without area in the pattern: {some(area < 1e-9)}.")
    if found:
        return found
    first = np.r_[0, np.cumsum([len(arrays[f"{k}_uv"]) for k in names])]
    x = np.vstack([arrays[f"{k}_start"] for k in names]).astype(float)
    tri = np.vstack([np.asarray(arrays[f"{k}_tri"], np.int64) + f for k, f in zip(names, first)])
    where = lambda i: f"{names[np.searchsorted(first, i, side='right') - 1]}, near {np.round(x[i], 2).tolist()}"
    crossed = core.cloth_crossings(x, tri, x, tri, True)
    if len(crossed):
        found.append(f"The cloth starts crossed: {len(crossed)} edges pass through cloth, the first of {where(crossed[0, 0])}.")
    skin = _Skin(arrays, job)
    if len(skin.tri):
        body = skin.v[0].astype(float)
        inside = np.flatnonzero(core.cloth_outside(x, body, skin.tri) < 0)
        pierced = core.cloth_crossings(x, tri, body, skin.tri, False)
        if len(inside) or len(pierced):
            i = inside[0] if len(inside) else pierced[0, 0]
            found.append(f"The cloth starts inside the body: {len(inside)} vertices, and {len(pierced)} edges pass through the skin, the first of {where(i)}.")
    return found


def drape(arrays, job: dict, params: dict | None = None, keep=()) -> tuple[dict, dict]:
    """Sews and drapes the garments of a job. Returns the positions of each garment's vertices at the end, by name, and
    a report (see :func:`examine`, with the time taken). ``params`` changes :data:`RULES`; for the moments in ``keep``
    the positions come back as ``report["kept"]``. A job that cannot work (see :func:`problems`) is refused with a ValueError.
    To look into a job, ``params`` may also hold ``until``, a time at which to stop, and ``speeds``, to have the speed of
    every vertex and how far it still moved in the report.
    """
    core, began, worked = _core(), time.time(), time.process_time()
    rules = {**RULES, **(params or {})}
    arrays = {k: arrays[k] for k in (arrays.files if hasattr(arrays, "files") else arrays)}
    wrong = problems(arrays, job)
    if wrong:
        raise ValueError("This job cannot be solved. " + " ".join(wrong))
    cloth, skin, line = _Garments(arrays, job, rules), _Skin(arrays, job), timeline(job)
    end = min(float(skin.times[-1]), rules.get("until", 1e9))
    done = min(line["stitch-join-time"], end)
    # The seams are joined as soon as they are closed, and at the latest when the job says; what is left of its time is passed over
    joined = min(line["stitch-closing"][-1][0] + 0.05, done)
    when, table = _table(job, line, rules, end)
    keep = np.asarray(sorted(keep), float)
    numbers = [rules["fastest"], rules["calm_stretch"], rules["calm_bend"], 1.0 if rules["thick"] > 0 else 0.0, rules["push_out"], rules["carry"], rules["stiffest"], rules["untangle"]]
    threads = int(rules["threads"]) or min(12, core.threads())
    group = join(len(cloth.x), cloth.ties)
    # Where seams meet, a corner of cloth easily gets tucked under the next piece while they close, and then holds the seam
    # open. So the corners are pinned together first, and the seams close from there on.
    near = 1.0 - rows_from_corners(group, cloth.tri, int(rules["corner"]))[cloth.ties[:, 0]] / rules["corner"]
    # And what is worn underneath is sewn first, or its open edges get caught in the seams above.
    under = 1.0 - (np.searchsorted(cloth.first, cloth.ties[:, 0], side="right") - 1) / max(len(cloth.names) - 1, 1)
    first = rules["inner"] * under * (len(cloth.names) > 1)
    ties = np.c_[cloth.ties, np.round(1000 * (first + (1.0 - first) * rules["ahead"] * near)).astype(np.int64)]
    kept, counts = [], []

    def go(x, v, vertex, kin, tri, rest, fabric, ties, start, stop, skin_tri, table=table, when=when):
        if not np.isfinite(x).all():                                     # broken down already; the verdict will say so
            return x, v, [x for t in keep if start + 1e-6 < t <= stop + 1e-6]
        x, v, some, count = core.cloth_run(x, v, vertex, kin, tri, rest, fabric, ties, skin.v, skin.tri[skin_tri], skin.times, skin.rub[skin_tri],
                                           np.asarray(when, float), table, [start, stop, rules["sewing_step"] if len(ties) else rules["step"]], keep[(keep > start + 1e-6) & (keep <= stop + 1e-6)], numbers, threads)
        counts.append(dict(zip(("steps", "searches", "pairs", "touching", "held", "nearest_mm", "fastest", "crossed"), count.tolist()), spent_s=np.round(count[8:], 2).tolist()))
        counts[-1]["nearest_mm"] *= 1000
        return x, v, some

    # sewing: the pieces are apart, and their seams close. A triangle with two corners sewn to one place will vanish
    tri = group[cloth.tri]
    whole = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    yielding = np.where(whole[:, None], cloth.fabric, cloth.fabric * [1, 1e-4, 1e-4, 1e-4, 1, 1] + [0, 0, 0, 0, 0, 1e3])
    solid = np.ones(len(skin.tri), bool)
    x, v, some = go(cloth.x, np.zeros_like(cloth.x), cloth.vertex, group, cloth.tri, cloth.rest, yielding, ties, 0.0, joined, solid)
    kept += some
    open_by = lambda x: np.linalg.norm(x[cloth.ties[:, 0]] - x[cloth.ties[:, 1]], axis=1).max(initial=0.0)
    while (gap := open_by(x)) > rules["closed"] and joined < done - 1e-6:  # a stitch is not there yet, and the job gives it time
        began_at, joined = joined, min(joined + 0.05, done)
        x, v, some = go(x, v, cloth.vertex, group, cloth.tri, cloth.rest, yielding, ties, began_at, joined, solid)
        kept += some
    # wearing: vertices that are sewn together are one from here on
    x, v, vertex, tri = _mean(x, group), _mean(v, group), _mean(cloth.vertex, group), tri[whole]
    kept += [x[group] for t in keep if joined + 1e-6 < t <= done + 1e-6]
    switch = job.get("switch", end) if skin.fold.any() else end          # from here on cloth may pass the bottom of the body's folds
    stops = sorted({done, max(switch, done), end})
    for a, b in zip(stops, stops[1:]):
        x, v, some = go(x, v, vertex, np.arange(len(x)), tri, cloth.rest[whole], cloth.fabric[whole], np.zeros((0, 3), np.int64), a, b, ~skin.fold if a >= switch else solid)
        kept += [s[group] for s in some]
    # Is it at rest? It goes on for a moment without the brake; if it still moves then, it gets more time to settle.
    mesh = (vertex, np.arange(len(x)), tri, cloth.rest[whole], cloth.fabric[whole], np.zeros((0, 3), np.int64))
    loose = np.repeat(table[-1:], 3, axis=0)
    loose[:, 2], loose[:, 3] = rules["air"], 1.0
    slowing = loose.copy()
    slowing[1:, 2], slowing[2, 3] = rules["resting"], rules["last"]
    moved, now, more = np.zeros(len(x)), end, 0
    while rules["watch"] > 0:
        then = now + rules["watch"]
        y, w, _ = go(x, v, *mesh, now, then, ~skin.fold, loose, [now, now, then])
        moved = 1000 * np.linalg.norm(y - x, axis=1)
        if _rests(moved, rules) or more == rules["patience"]:
            break
        now, more = then + rules["rest"], more + 1
        x, v, _ = go(y, w, *mesh, then, now, ~skin.fold, slowing, [then, then + 0.6 * rules["rest"], then + 0.8 * rules["rest"]])
    speed = np.linalg.norm(v, axis=1)
    braked = speed > 0.98 * rules["fastest"] * rules["last"]
    took = time.time() - began
    worn = cloth.split(x[group])
    report = {"version": core.CLOTH, "seconds": round(took, 1), "threads": threads, "gap_before_joining_mm": round(1000 * float(gap), 3), "solver": counts,
              "cpu_seconds": round(time.process_time() - worked, 1),
              "speed_mm_s_most": round(1000 * float(speed.max(initial=0.0)), 2), "speed_mm_s_p95": round(1000 * float(np.percentile(speed, 95)), 2),
              "settled_again": more, "at_the_brake": int(braked.sum()), "moves_on_mm_most": round(float(moved.max(initial=0.0)), 2), "moves_on_mm": round(float(np.percentile(moved, 99.9)), 2)}
    if np.isfinite(x).all():
        report.update(examine(arrays, job, worn, skin.v[-1], skin.tri, {k: table[-1, 4 + 2 * len(cloth.names) + i] for i, k in enumerate(cloth.names)}))
    report["finished"], report["why"] = verdict(report, rules)
    if rules.get("speeds"):
        report["speeds"], report["moved"] = cloth.split(speed[group]), cloth.split(moved[group])
    if len(keep):
        report["kept"] = [cloth.split(s) for s in kept]
    return worn, report


def _rests(moved, rules):
    return np.percentile(moved, 99.9) <= rules["stays"] and moved.max() <= rules["trembles"]


def verdict(report: dict, rules: dict = RULES) -> tuple[bool, str]:
    """Whether a dressing can be used, and if not, what is wrong with it, in words."""
    if "seam_gap_mm" not in report:
        return False, "The solve broke down: some positions are not numbers."
    r, wrong = report, []
    if max(r["seam_gap_mm"], r["gap_before_joining_mm"]) > 1.0:
        wrong.append(f"a seam was still {max(r['seam_gap_mm'], r['gap_before_joining_mm']):.1f} mm open when it was joined")
    if r["inside_body"]:
        wrong.append(f"{r['inside_body']} vertices are inside the body, up to {r['deepest_mm']} mm")
    if r["cloth_through_skin"] > rules["crossings"]:
        wrong.append(f"cloth passes through the skin in {r['cloth_through_skin']} places")
    if r["cloth_through_cloth"] > rules["crossings"]:
        wrong.append(f"cloth passes through cloth in {r['cloth_through_cloth']} places")
    if r["stretch_most"] > rules["longest"]:
        wrong.append(f"an edge is stretched to {r['stretch_most']} times its length")
    if r["past_limit"] > 0.02:
        wrong.append(f"cloth is stretched past its limit, by {100 * r['past_limit']:.0f}% of its length")
    if r["moves_on_mm"] > rules["stays"] or r["moves_on_mm_most"] > rules["trembles"]:
        wrong.append(f"the cloth is not at rest: left alone it moves on by {r['moves_on_mm']} mm, in places {r['moves_on_mm_most']} mm, in {rules['watch']} s")
    return not wrong, "; ".join(wrong)


def examine(arrays, job: dict, worn: dict, body=None, body_tri=None, wide: dict | None = None) -> dict:
    """What can be counted about dressed garments: the widest seam gap, vertices inside the body and how deep, edges that
    pass through cloth or skin, and how far the cloth is stretched: its edges, and along warp and weft past the limit of the
    fabric. What lies in a pinched fold of the body (``body_fold``) does not count as inside. ``wide``: for each garment the
    width of its pattern as a factor."""
    core = _core()
    skin = _Skin(arrays, job)
    if body is None:
        body, body_tri = skin.v[-1], skin.tri
    body = np.asarray(body, float)
    names = [g["name"] for g in job["garments"]]
    first = np.r_[0, np.cumsum([len(worn[k]) for k in names])]
    x = np.vstack([worn[k] for k in names]).astype(float)
    tri = np.vstack([np.asarray(arrays[f"{k}_tri"], np.int64) + f for k, f in zip(names, first)])
    ties = np.vstack([np.asarray(arrays[f"{k}_ties"], np.int64).reshape(-1, 2) + f for k, f in zip(names, first)])
    uv = np.vstack([arrays[f"{k}_uv"] for k in names]).astype(float)
    group = join(len(x), ties)
    whole = group[tri]
    ok = (whole[:, 0] != whole[:, 1]) & (whole[:, 1] != whole[:, 2]) & (whole[:, 0] != whole[:, 2])
    y = _mean(x, group)
    outside = core.cloth_outside(x, body, body_tri) if len(body_tri) else np.ones(len(x))
    edge = np.unique(np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
    long = np.linalg.norm(x[edge[:, 0]] - x[edge[:, 1]], axis=1) / np.linalg.norm(uv[edge[:, 0]] - uv[edge[:, 1]], axis=1)
    inside = outside < 0
    if inside.any() and skin.fold.any():                                 # inside only because of a fold?
        inside[inside] = core.cloth_outside(x[inside], body, body_tri[~skin.fold]) < 0
    pierced = core.cloth_crossings(y, whole[ok], body, body_tri, False) if len(body_tri) else np.zeros((0, 3), np.int64)
    pierced = pierced[~skin.fold[pierced[:, 2]]]
    past = [0.0]
    for g, k, a, b in zip(job["garments"], names, first, first[1:]):
        t = tri[(tri[:, 0] >= a) & (tri[:, 0] < b) & ok]
        flat = np.stack([uv[t[:, 1]] - uv[t[:, 0]], uv[t[:, 2]] - uv[t[:, 0]]], axis=2)
        along = np.linalg.norm(np.stack([x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]], axis=2) @ np.linalg.inv(flat), axis=1)
        limit = g["param"].get("strain-limit", 0.0) or np.inf
        past.append(float((along - [(wide or {}).get(k, 1.0), 1.0]).max(initial=0.0)) - limit)
    return {"seam_gap_mm": round(1000 * float(np.linalg.norm(x[ties[:, 0]] - x[ties[:, 1]], axis=1).max(initial=0.0)), 3),
            "inside_body": int(inside.sum()), "deepest_mm": round(1000 * float(max(0.0, -outside[inside].min(initial=0.0))), 2),
            "cloth_through_cloth": len(core.cloth_crossings(y, whole[ok], y, whole[ok], True)),
            "cloth_through_skin": len(pierced),
            "stretch_most": round(float(long.max()), 3), "stretch_99": round(float(np.percentile(long, 99)), 3), "past_limit": round(max(0.0, *past), 3)}
