"""When what happens in a dressing job. It is written into the job json as "timeline", so that the job alone describes a run.

Each track is a list of [seconds, value], linear in between and constant after the last one. A track with "step" in
"changes" jumps instead. Tracks: "gravity" (z, m/s2), "stitch-closing" (1 while seams are being drawn together, falling to 0),
"inactive-momentum" (step), and per garment "friction" (before "firm") "bend" (an absolute value, before "firm")
and, for a shirt sewn wide, "shrink-x": the rest shape's scale along the pattern's x.
"stitch-join-time": from here each pair of seam vertices is one vertex.
"""
import json
import sys

G = -9.8


def timeline(job, window=0.55):
    """From the durations in ``job``. ``window``: seconds the second pull lasts, up to "free" (0.36 in runs before h5)."""
    sew, fall, tug = job["sew"], job["fall"], job.get("tug", 1.0)
    done = sew + job["hold"]
    free = job.get("free", done + fall + 0.10)
    gravity = [[0.0, 0.0], [done, 0.0], [done + 0.45 * fall, G * tug], [done + 0.7 * fall, G * tug], [done + fall, G]]
    if "free" in job:
        a = free - window
        gravity += [[a, G], [a + 0.1, G * job.get("pull", tug)], [free - 0.12, G * job.get("pull", tug)], [free, G]]
    knots = [0.0, done, done + job.get("slides", 0.5) * fall, done + fall, done + fall + 0.05, free, free + 0.08, 1e3]
    if any("wide" in g for g in job["garments"]):
        knots.insert(5, free - 0.30)
    cloth = {}
    for g in job["garments"]:
        full, soft, sewn, grip, slide = g["param"]["friction"], g["param"]["bend"], g.get("sewn", 0.0), g.get("grip", 0.0), g.get("slide", 0.0)
        extra = [slide] * (len(knots) - 8)
        cloth[g["name"]] = {"friction": [[t, x] for t, x in zip(knots, [sewn, sewn, grip, grip, slide, *extra, slide, full, full])],
                            "bend": [[t, x] for t, x in zip(knots, [soft * g["press"]] * 3 + [soft] * (len(knots) - 3))]}
        if "wide" in g:
            cloth[g["name"]]["shrink-x"] = [[t, g["wide"] if t < free - 1e-6 else 1.0] for t in knots]
    return {"stitch-closing": [[0.0, 1.0], [sew, 0.0]], "stitch-join-time": done, "gravity": gravity,
            "inactive-momentum": [[0.0, True], [done, False]], "changes": {"inactive-momentum": "step"}, "garments": cloth}


if __name__ == "__main__":                                          # timeline.py <window> <job.json>...: add it to jobs written before
    for path in sys.argv[2:]:
        job = json.load(open(path))
        if "timeline" not in job and job["sew"]:
            job["timeline"] = timeline(job, float(sys.argv[1]))
            json.dump(job, open(path, "w"), indent=1)
            print(path)
