"""Finished clothes, kept. A person is dressed once; the same body in the same pose and clothes gets the same file again.

    path = wear(identity, rotations, ("trousers", "tee"))              # an npz: cloth, seams, and the body as the cloth pressed it

geosky's own solver gives the same folds every time; ZOZO's does not (runs differ by up to 2 cm in places), and there a picture
is only repeatable from a kept file. Raises ``solver.MissingSolver`` if the file is not there and nothing can make it.
"""
import hashlib
import os
import zipfile
import zlib
import numpy as np

SOURCES = ("body.py", "geometry.py", "measure.py", "pattern.py", "timeline.py", "dress.py", "simulate.py")     # what shapes a result
HERE = os.path.dirname(os.path.abspath(__file__))


def version():
    """Changes with any change to the code that shapes a garment, geosky's own body and cloth solver included."""
    from geosky import native
    from geosky.people import deform, model
    beside = [os.path.join(os.path.dirname(model.__file__), n) for n in ("flank.py", "cloth.py")]      # shapes the body; the solver
    h = hashlib.sha256()
    for path in [os.path.join(HERE, n) for n in SOURCES] + [deform.__file__, model.__file__] + [p for p in beside if os.path.exists(p)]:
        with open(path, "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n"))
    if native.core is not None and hasattr(native.core, "cloth_run"):   # the solver itself: another build, other folds
        with open(native.FILE, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def key(identity, rotations, what=("trousers", "tee"), h=0.014, code=None, **more):
    """Name of the garment file: body, pose, clothes, mesh size and code. Numbers count to 1e-5."""
    d = hashlib.sha256()
    for a in (identity, rotations):
        a = np.round(np.asarray(a, np.float64), 5) + 0.0                # no minus zero
        d.update(repr(a.shape).encode() + a.astype("<f8").tobytes())
    d.update(repr((tuple(what), round(float(h), 6), sorted(more.items()), code or version())).encode())
    return d.hexdigest()[:20]


def folder(cache=None):
    """The same place as geosky.people.skin.cache_dir, which only Blender can import."""
    return os.path.join(cache or os.environ.get("GEOSKY_CACHE") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "geosky"), "wardrobe")


def find(identity, rotations, what=("trousers", "tee"), h=0.014, cache=None, **more):
    """The kept file, or None. One that cannot be read to its end counts as not there, and ``wear`` makes it anew."""
    path = os.path.join(folder(cache), key(identity, rotations, what, h, **more) + ".npz")
    try:
        with np.load(path) as z:
            return path if all(len(z[name]) for name in ("body_v", "push", "identity", "rotations")) and z.zip.testzip() is None else None
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):
        return None


class NotWorn(RuntimeError):
    """The solver ran, and its result is not fit to be seen. The message says why."""


def why(log):
    """What is wrong with a dressing, in words."""
    if log.get("error"):
        return str(log["error"]).rstrip(".")
    for pose, garments in log["poses"].items():
        if not isinstance(garments, dict):
            return f"{pose}: {garments}"
        for name, r in garments.items():
            if r["seam_gap_mm_max"] > 1.0:
                return f"a seam of the {name} is {r['seam_gap_mm_max']} mm open"
            if name == "trousers" and "band_slid_mm" not in r:
                return "nobody measured where the waistband sits"
            if r.get("band_slid_mm", 0.0) > 35.0:
                return f"the {name} slid {r['band_slid_mm']:.0f} mm down"
            if r.get("folded_over_cm2", 0.0) > 5.0:
                return f"a fold got stuck across the back of the {name}"
    return "cloth passes through cloth or skin" if log["finished"] else "the solver could not go on"


def wear(identity, rotations, what=("trousers", "tee"), h=0.014, cache=None, seated=False):
    """The garment file for this person, from the wardrobe or newly made (some minutes)."""
    from . import solver
    more = {"seated": True} if seated else {}
    path = find(identity, rotations, what, h, cache, **more)
    if path:
        return path
    if not solver.available():
        raise solver.MissingSolver()
    from .body import Person
    from .dress import dress
    person, name = Person(identity=identity), "sit" if seated else "given"
    person.poses[name] = np.asarray(rotations, float)
    path = os.path.join(folder(cache), key(identity, rotations, what, h, **more) + ".npz")
    work = os.path.join(folder(cache), "work", os.path.basename(path)[:-4])
    log = dress(person, (name,), work, what, h=h)[0]
    if not log["tries"][-1]["worn"]:                                    # never kept as if it were good
        raise NotWorn(f"the clothes did not go on in {len(log['tries'])} tries, each with the arms a little further out: {why(log)}. "
                      f"The same person will end the same way again; another --seed or other traits may not. What came of it is in {work}_{name}.npz")
    os.replace(f"{work}_{name}.npz", path)
    return path
