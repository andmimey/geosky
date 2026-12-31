"""Runs one dressing job in ZOZO's contact solver. Started by dress.py with the Python inside the solver's folder:

    <solver>\\python\\python.exe simulate.py <solver> <job.npz> <job.json> <name>

The packaged solver may write only inside its own folder, so results go to <solver>\\local\\out\\<name>.npz.
"""
import json
import os
import sys
import time
import traceback

SOLVER = sys.argv[1]
sys.path.insert(0, SOLVER)
os.chdir(SOLVER)
os.environ["PATH"] = ";".join([SOLVER + r"\python", SOLVER + r"\bin", os.environ["PATH"]])

import numpy as np                                                    # noqa: E402
from frontend import App, get_backend                                 # noqa: E402


def main():
    d, job, name = np.load(sys.argv[2]), json.load(open(sys.argv[3])), sys.argv[4]
    t0 = time.time()
    app = App.create(name)
    scene = app.scene.create()
    if job["sew"]:
        line = job["timeline"]
        scene.set_param_anim_times([t for t, _ in line["garments"][job["garments"][0]["name"]]["friction"]])
    for g in job["garments"]:
        k = g["name"]
        uv, start, tri = d[k + "_uv"], d[k + "_start"], d[k + "_tri"].astype(np.int64)
        app.asset.add.tri(k, start.astype(np.float64), tri)
        obj = scene.add(k)
        ties = d[k + "_ties"].astype(np.int64)
        ind = np.c_[ties[:, 0], ties[:, 1], ties[:, 1], ties[:, 1]]
        w = np.tile([1.0, 1.0, 0.0, 0.0], (len(ties), 1))
        app.asset.add.stitch(k + "_seams", (ind, w))
        obj.stitch(k + "_seams")
        obj.set_rest_vert(np.c_[uv, np.zeros(len(uv))])
        obj.set_uv([uv[t].astype(np.float32) for t in tri])
        obj.param.set("stitch-join", 1.0).set("ease-rest-shape", float(job.get("ease-rest-shape", 1.0)))
        for key, value in g["param"].items():
            if key == "fabric":                                      # a name that only geosky's own solver knows
                continue
            obj.param.set(key, value)
        if job["sew"]:                                                # seams close without friction, which comes with the weight
            for key in line["garments"][k]:                          # and it is stiff while it is sewn, so that no small creases set in
                obj.set_param_anim(key, [x for _, x in line["garments"][k][key]])
        for key, times_ in g.get("firm", {}).items():                 # interlined or doubled cloth: bands, hems, ribs
            obj.set_param_scale(key, 1.0 + (times_ - 1.0) * d[k + "_firm"].astype(np.float64))
    frames, times = d["body"], d["times"]
    app.asset.add.tri("body", frames[0].astype(np.float64), d["body_tri"].astype(np.int64))
    still = np.abs(np.diff(frames, axis=0)).max(axis=(1, 2)) < 1e-7
    fold, switch = d["body_fold"], float(job["switch"])
    # Two bodies in one place. The first is solid all over and there while the seams close; the second takes over during
    # the first move, and at the bottom of its folds cloth may pass through the skin. (With that from the start the seams
    # pull the cloth through the arm; without it the closing armpit stops the solver.)
    for name_, window, parts in (("body", (0.0, switch), ((np.ones(len(fold), bool), False),)),
                                 ("body_folds", (switch, 1e3), ((~fold, False), (fold, True)))):
        if name_ != "body":
            if not fold.any():
                continue
            app.asset.add.tri(name_, frames[0].astype(np.float64), d["body_tri"].astype(np.int64))
        body = scene.add(name_)
        for key, value in job["body"].items():
            body.param.set(key, value)
        if fold.any():
            body.collision_windows([window])
        for rows, through in parts:
            pin = body.pin(np.flatnonzero(rows).tolist(), allow_intersection=through)
            for k in range(1, len(frames)):
                if not still[k - 1]:
                    pin.move_to(frames[k][rows].astype(np.float64), float(times[k - 1]), float(times[k]), transition="linear")
    if "seat_v" in d.files:                                           # what the person sits down on: it stands still
        app.asset.add.tri("seat", d["seat_v"].astype(np.float64), d["seat_tri"].astype(np.int64))
        seat = scene.add("seat")
        for key, value in dict(job["body"], friction=0.3).items():
            seat.param.set(key, value)
        seat.pin()
    scene = scene.build()
    if "--check" in sys.argv:
        return print("CHECK the job can be built")
    t1 = time.time()
    session = app.session.create(scene)
    p = session.param
    for key, value in job["session"].items():
        p.set(key, value)
    # The seams close by ``sew``; then nothing moves for ``hold`` seconds before they become one vertex. The solver looks
    # for crossings only in the present positions of a join, but starts again from the previous ones as well: joined on
    # the move, those can cross, and the run ends there.
    p.set("gravity", [0.0, 0.0, job["timeline"]["gravity"][0][1]])
    for t, z in job["timeline"]["gravity"][1:]:
        p.dyn("gravity").time(t).change([0.0, 0.0, z])
    p.set("inactive-momentum", True)
    p.dyn("inactive-momentum").time(job["timeline"]["inactive-momentum"][1][0]).hold().change(False)
    p.set("stitch-closing", 1.0)
    p.dyn("stitch-closing").time(job["timeline"]["stitch-closing"][1][0]).change(0.0)
    p.set("stitch-join-time", job["timeline"]["stitch-join-time"])
    session = session.build()
    err = ""
    try:
        session.start(blocking=True, force=True)
    except Exception:
        err = traceback.format_exc()
    t2 = time.time()
    out = {}
    n = -1
    at = {g["name"]: np.asarray(scene._map_by_name[g["name"]]) for g in job["garments"]}
    got = {g: [] for g in at}
    index = []
    last = session.get.latest_frame()
    for f in range(0, last + 1, job.get("keep_every", 1)):
        r = session.get.vertex(f)
        if r is None:
            continue
        index.append(f)
        for g, rows in at.items():
            got[g].append(r[0][rows].astype(np.float32))
    for g in got:
        out[g] = np.array(got[g])
    log = session.get.log
    stats = {}
    for key in ("time-per-frame", "stitch-gap", "num-contact", "newton-steps", "max-sigma", "pcg-iter", "max-velocity"):
        try:
            x = log.numbers(key)
            stats[key] = np.array(x, float) if x is not None else np.zeros((0, 2))
        except Exception:
            pass
    stuck = []
    if err:                                                           # where the solver could not go on: the places it named last
        import collections
        import re
        last_v = session.get.vertex(last)[0]
        lines = [x for x in log.stdout(200000) if x.startswith("step limited")][-300:]
        for (what, _), n in collections.Counter((x.split(" by ")[-1].split(", distance")[0], 0) for x in lines).most_common(8):
            ids = [int(i) for run in re.findall(r"(?:edge|vertex|face) ([\d-]+)", what) for i in run.split("-")]
            if ids and max(ids) < len(last_v):
                stuck.append([n, what, np.round(last_v[ids].mean(axis=0), 3).tolist()])
    join = os.path.join(session.output.path, "stitch_join.json")
    folder = os.path.join(SOLVER, "local", "out")
    os.makedirs(folder, exist_ok=True)
    info = dict(backend=get_backend(), finished=bool(session.finished()) and last >= job["session"]["frames"] - 1, frames=int(last), build_s=round(t1 - t0, 1), solve_s=round(t2 - t1, 1),
                error=err[-600:], stuck=stuck, join=json.load(open(join)) if os.path.exists(join) else None)
    np.savez(os.path.join(folder, name + ".npz"), index=np.array(index), info=json.dumps(info),
             **{"v_" + k: x for k, x in out.items()}, **{"log_" + k: x for k, x in stats.items()})
    print("RESULT", json.dumps({k: v for k, v in info.items() if k != "join"}))
    if not info["finished"]:
        for text in (log.stdout(30), log.stderr(30)):
            print("\n".join(text or []))


if __name__ == "__main__":
    main()
