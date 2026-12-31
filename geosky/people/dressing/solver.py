"""The step between drafting and wearing: ``solve(data, job) -> positions, report``.

``data`` and ``job`` are what a job file holds (arrays, and a dict with everything else, its "timeline" included).
``positions``: {"index": frame numbers (F,), garment name: vertices (F, N, 3)}, meters, at ``job["session"]["fps"]``.
``report``: at least {"finished": bool, "frames": last frame, "error": text}.

geosky's own solver (geosky.people.cloth, in the compiled core) is used where it is there; ``use(function)`` puts another in
its place. Failing both, ZOZO's contact solver is run, if the environment variable GEOSKY_CLOTH_SOLVER names the folder it
was unpacked to. That one needs Windows (or WSL) and an NVIDIA card.
"""
import json
import os
import shutil
import subprocess
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VARIABLE = "GEOSKY_CLOTH_SOLVER"
MISSING = (f"Clothes are sewn and draped by a cloth solver, and none was found. geosky's own is part of its compiled core: "
           f"'geosky native' builds it. Or unpack the Windows release of ZOZO's contact solver "
           f"(github.com/st-tech/ppf-contact-solver, Apache-2.0; needs an NVIDIA card) and set {VARIABLE} to its folder. "
           f"Until then people wear the plain suit.")
_own = None


class MissingSolver(RuntimeError):
    def __init__(self, text=MISSING):
        super().__init__(text)


def use(function):
    """Solve with ``function(data, job, **more) -> positions, report`` from now on; None goes back to the default."""
    global _own
    _own = function


def folder():
    """Where ZOZO's solver is, or None."""
    path = os.environ.get(VARIABLE)
    return path if path and os.path.exists(os.path.join(path, "python", "python.exe")) else None


def core():
    """geosky's own solver, or None where the compiled core is missing or older than it."""
    try:
        from geosky.people import cloth
        cloth._core().cloth_run
    except (ImportError, AttributeError, RuntimeError):
        return None
    return cloth


def available():
    return _own is not None or core() is not None or folder() is not None


def ours(data, job, out="dressing", limit=None):
    """Run the job in geosky's own solver, on the processor. Writes the job files as well, so that a run can be repeated."""
    write(data, job, out)
    fps, end = job["session"]["fps"], float(data["times"][-1])
    frames = np.arange(1, int(end * fps + 1e-6) + 1)
    try:
        worn, report = core().drape(data, job, {}, keep=frames / fps)
    except ValueError as err:                                       # refused before it began: a failed try, not the end of the program
        names = [g["name"] for g in job["garments"]]
        return {"index": np.array([0]), **{g: np.asarray(data[g + "_start"], np.float32)[None] for g in names}}, \
            {"backend": "geosky", "finished": False, "frames": 0, "solve_s": 0.0, "error": str(err), "stuck": []}
    kept, last = report.pop("kept"), int(np.ceil(end * fps - 1e-6))
    index = np.r_[0, frames]
    if last > index[-1]:
        index, kept = np.r_[index, last], kept + [worn]
    kept[-1] = worn                                                 # it may have settled a little longer than the job says
    info = {"backend": "geosky", "finished": bool(report.get("finished", True)), "frames": last, "solve_s": report["seconds"], "error": report.get("why", ""), "stuck": [], "report": report}
    return {"index": index, **{g: np.array([data[g + "_start"], *[k[g] for k in kept]], np.float32) for g in worn}}, info


def solve(data, job, **more):
    if _own is not None:
        return _own(data, job, **more)
    if core() is not None:
        return ours(data, job, **more)
    if folder() is None:
        raise MissingSolver()
    return zozo(data, job, **more)


def write(data, job, out):
    """The job file: <out>_job.npz and <out>_job.json."""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out + "_job.npz", **data)
    with open(out + "_job.json", "w") as f:
        json.dump(job, f, indent=1)


def program(path):
    """A solver that is a program of its own, for ``use``: python <path> <job.npz> <job.json> <result.npz>."""
    def run(data, job, out="dressing", limit=420.0):
        import sys
        write(data, job, out)
        with open(out + "_solver.log", "w") as f:
            code = subprocess.run([sys.executable, path, out + "_job.npz", out + "_job.json", out + "_result.npz"], stdout=f, stderr=subprocess.STDOUT).returncode
        if code:
            raise RuntimeError(f"the solver stopped (code {code}); see {out}_solver.log")
        r = np.load(out + "_result.npz")
        return {"index": r["index"], **{g["name"]: r["v_" + g["name"]] for g in job["garments"]}}, json.loads(str(r["info"]))
    return run


def windows(path):
    path = os.path.abspath(path)
    return path if os.name == "nt" else subprocess.check_output(["wslpath", "-w", path], text=True).strip()


def zozo(data, job, out="dressing", limit=420.0):
    """Run the job in ZOZO's solver. Writes <out>_job.npz, <out>_job.json and <out>_solver.log; after ``limit`` seconds of
    solving it is asked to save and stop. With GPU_LOCK set to a file, the run waits for that lock (flock) first."""
    solver, name = folder(), os.path.basename(out)
    write(data, job, out)
    s, t0, lock = windows(solver), time.time(), os.environ.get("GPU_LOCK")
    cmd = [s + r"\python\python.exe", windows(os.path.join(HERE, "simulate.py")), s, windows(out + "_job.npz"), windows(out + "_job.json"), name]
    if os.name != "nt":
        cmd = ["cmd.exe", "/c", *cmd]
    if lock and shutil.which("flock"):
        cmd = ["flock", lock, *cmd]
    with open(out + "_solver.log", "w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
        stop = os.path.join(solver, "local", "share", "ppf-cts", "git-unknown", name, "session", "output", "save_and_quit")
        peak, waited = watch(p, out + "_solver.log", stop, limit)
    path = os.path.join(solver, "local", "out", name + ".npz")
    if p.returncode or not os.path.exists(path) or os.path.getmtime(path) < t0:
        raise RuntimeError(f"the solver stopped (code {p.returncode}); see {out}_solver.log")
    r = np.load(path)
    report = {**json.loads(str(r["info"])), "vram_peak_mib_whole_card": peak, "waited_for_gpu_s": waited}
    return {"index": r["index"], **{g["name"]: r["v_" + g["name"]] for g in job["garments"]}}, report


def watch(process, log, quit_file=None, limit=1e9):
    """While the solver runs (from its first line of output, not while it waits for the GPU): the highest GPU memory in
    use on the whole card, MiB (0 if unknown), and the seconds spent waiting."""
    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    peak, t0, waited = 0, time.time(), None
    while process.poll() is None:
        if os.path.getsize(log) == 0:
            time.sleep(0.2)
            continue
        waited = waited if waited is not None else time.time() - t0
        try:
            peak = max(peak, int(subprocess.check_output([smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).split()[0]))
        except Exception:
            pass
        if time.time() - t0 - waited > limit and quit_file and os.path.isdir(os.path.dirname(quit_file)):
            open(quit_file, "a").close()
        time.sleep(0.5)
    return peak, round(waited or 0.0, 1)
