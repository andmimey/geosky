"""A mountain valley and its history: high, smooth land that a river and its side streams cut up.

The other landforms are made in one go. This one is a single run of the erosion model from a
gentle upland to steep mountains, and every stage of the run is a believable landscape, so a
sequence of stages shows a valley being cut. Three things keep the history continuous:

* The main river is traced once, on the land as it was at the start, and keeps its course. This
  is what real rivers do when land rises slowly under them. It acts as the base level of
  everything else: side streams grade to it, and its valley floor widens with age.
* Land rises steadily (in the frame of the river), and rivers, creep and rockfall cut into it,
  so ridges sharpen where they stand.
* The random choices of the model are drawn once and kept for the whole run.

Two nested grids run side by side. The wide one makes the far ranges, tells the detailed one how
high the land stands along its rim, and hands over the streams that cross it.
"""

from __future__ import annotations

import hashlib
import inspect
import os
from dataclasses import dataclass, replace

import numpy as np

from . import terrain_erosion as erosion
from . import terrain_river as rivers
from .terrain_noise import fbm2, noise2, ridged2, warp2
from .terrain_shape import MESH_REACH, Grid, match_parent, rim_rise, sample_points, smoothstep

START = 0.32          # height of the young upland as a share of the final relief
RISE = 0.70           # rock uplift over the whole run as a share of the final relief
CHECKPOINTS = 48
# The parameters that the erosion run depends on. The others only change how the land is dressed.
RUN_PARAMETERS = ("size", "relief", "feature_size", "roughness", "ridge_sharpness", "view_direction", "shore_distance",
                  "peaks", "peaks_distance", "erosion", "softness", "talus_angle", "river_width", "river_floor",
                  "stage_x", "stage_y", "resolution")


def river_size(age: float) -> float:
    """Width of the river as a share of its final width: it gains streams as its side valleys grow."""
    return 0.30 + 0.70 * age ** 0.7


@dataclass
class Stage:
    """The land at one moment: heights of the wide and the detailed grid, and the river's setting."""

    age: float
    heights: list[np.ndarray]
    drains: list[np.ndarray]   # logarithm of the drained area
    level: np.ndarray       # ordinary water level along the course
    floor: np.ndarray       # half width of the valley floor, left and right


class ValleyRun:
    """The erosion history of one valley. ``stage(age)`` gives the land at any age from 0 to 1.

    With ``cache``, a folder, a finished run is kept there and read back the next time.
    """

    def __init__(self, p, seed: int, steps: int = 96, until: float = 1.0, relief: float | None = None,
                 cache: str | None = None):
        self.p, self.seed, self.steps = p, seed, steps
        kept = self._cache_file(cache, until) if cache else None
        saved = np.load(kept) if kept and os.path.exists(kept) else None
        if saved is not None:
            relief = float(saved["relief"])
        self.relief = self._lift_needed() if relief is None else relief
        az = np.radians(p.view_direction)
        self._up, self._right = (np.sin(az), np.cos(az)), (np.cos(az), -np.sin(az))
        wide_extent = float(np.clip(3.4 * p.size, 6.0 * p.feature_size, 60000.0))
        self.grids = []
        for extent, n in ((wide_extent, min(p.resolution, 449)), (p.size, p.resolution)):
            self.grids.append(Grid(-extent / 2, -extent / 2, extent / (n - 1), np.zeros((n, n), np.float32)))
        self._bend0 = 0.0
        at_stage = float(self._trough(np.full(1, p.stage_x), np.full(1, p.stage_y))[0][0])
        self._bend0 = p.shore_distance / p.feature_size - at_stage
        for grid in self.grids:
            grid.z = self._young_land(*grid.mesh_axes(), 2.5 * grid.cell)
        wide = self.grids[0]
        near = (p.stage_x, p.stage_y)
        self.course = rivers.trace(wide.z, wide.x0, wide.y0, wide.cell, near, 1.2 * p.feature_size, 0.16 * p.feature_size,
                                   max(0.35 * p.river_width, 5.0))
        self._profiles()
        self.stages: list[Stage] = []
        if saved is not None:
            self.stages = [Stage(float(age), [], [], *self._river_at(float(age))) for age in saved["ages"]]
            for g in range(len(self.grids)):
                heights, drains = saved[f"heights{g}"], saved[f"drains{g}"]
                for k, stage in enumerate(self.stages):
                    stage.heights.append(heights[k])
                    stage.drains.append(drains[k].astype(np.float32))
            return
        self._run(until)
        if kept:
            os.makedirs(cache, exist_ok=True)
            layers = {f"{name}{g}": np.stack([getattr(s, name)[g] for s in self.stages]).astype(kind)
                      for name, kind in (("heights", np.float32), ("drains", np.float16)) for g in range(len(self.grids))}
            np.savez(kept, ages=np.array([s.age for s in self.stages]), relief=self.relief, **layers)

    def _cache_file(self, folder: str, until: float) -> str:
        """Name made from everything the run depends on, the code of the model included."""
        key = hashlib.sha256(repr([getattr(self.p, k) for k in RUN_PARAMETERS] + [self.seed, self.steps, until]).encode())
        for part in (inspect.getmodule(ValleyRun), erosion, rivers.trace, rivers.smooth_course, rivers.profile):
            key.update(inspect.getsource(part).encode())
        return os.path.join(folder, f"valley_{key.hexdigest()[:16]}.npz")

    def _lift_needed(self) -> float:
        """Rise to give the run so that the finished valley has the relief that was asked for.

        Found by quick runs on a coarse grid. How much of the rise is worn away again depends on
        the seed, on the hardness of the rock and on how steep the slopes may stand. Crests come out
        sharper and higher on a finer grid; the factor for that was measured from 129 to 513 points.
        """
        lift, sharper = self.p.relief, 1.0 + 0.55 * (1.0 - 129.0 / self.p.resolution)
        for _ in range(2):
            trial = ValleyRun(replace(self.p, resolution=129), self.seed, 48, relief=lift)
            lift *= float(np.clip(self.p.relief / max(sharper * trial.measured_relief(), 1e-6), 0.4, 2.5))
        return lift

    def measured_relief(self) -> float:
        """Height of the highest ground of the detailed area above the river at the stage."""
        here = np.argmin(np.hypot(self.course.x - self.p.stage_x, self.course.y - self.p.stage_y))
        return float(np.percentile(self.stages[-1].heights[1], 99.5) - self.stages[-1].level[here])

    # ------------------------------------------------------------------------ the young land

    def _along(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Distance up the valley and to its right, in units of the feature size."""
        fs = self.p.feature_size
        return ((x * self._up[0] + y * self._up[1]) / fs, (x * self._right[0] + y * self._right[1]) / fs)

    def _trough(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance across the valley from its winding middle line, and distance along it."""
        along, across = self._along(x, y)
        bend = 0.62 * noise2(along * 0.62, np.full_like(along, 3.3), self.seed + 71)
        bend = bend + 0.26 * noise2(along * 1.5, np.full_like(along, 5.1), self.seed + 72)
        if self.p.peaks > 0.0:
            # The river comes around the foot of the high peaks, on the side it already flows on.
            bend = bend - 1.15 * smoothstep(-1.9, -0.2, along - self._peaks_at())
        return across - bend + self._bend0, along

    def _peaks_at(self) -> float:
        """Distance up the valley to the high peaks, measured from the origin in feature sizes."""
        stage, _ = self._along(self.p.stage_x, self.p.stage_y)
        return stage + self.p.peaks_distance / self.p.feature_size

    def _massif(self, x, y) -> np.ndarray:
        """0..1: the rise of the high peaks at the head of the view, a broad block with a few summits."""
        if self.p.peaks <= 0.0:
            return np.zeros_like(x)
        along, across = self._along(x, y)
        _, middle = self._along(self.p.stage_x, self.p.stage_y)
        u, v = along - self._peaks_at(), across - middle
        r = np.hypot(u / 1.05, v / 0.95)
        block = np.exp(-(r / 0.80) ** 2)
        return block * (0.70 + 0.55 * np.clip(ridged2(u * 0.9 + 3.0, v * 0.9, self.seed + 35, 3, gain=0.45), 0.0, 1.3))

    def _headland(self, along) -> np.ndarray:
        """0 at the lower end of the detailed area, 1 at its upper end."""
        span = self.p.size / self.p.feature_size
        return smoothstep(-0.10, 0.45, along / span)

    def _swell(self, x, y) -> np.ndarray:
        fs = self.p.feature_size
        return np.clip(0.85 + 0.75 * fbm2(x / fs * 0.55, y / fs * 0.55, self.seed + 21, 3, gain=0.45), 0.25, None)

    def _young_land(self, x, y, narrowest: float) -> np.ndarray:
        """Rolling upland with a broad shallow valley: what the rivers start from."""
        p = self.p
        across, along = self._trough(x, y)
        bowl = 1.0 - np.exp(-(np.abs(across) / 0.95) ** 1.6)
        height = self.relief * START * bowl * self._swell(x, y) * (0.75 + 0.6 * self._headland(along))
        height = height + self.relief * START * 1.5 * p.peaks * self._massif(x, y)
        # Shallow creases between broad swells. The first side streams gather in them, and because a
        # stream deepens its own bed they are still the main side valleys at the end.
        u, v = warp2(x / p.feature_size, y / p.feature_size, self.seed + 11, amount=0.30)
        creases = 0.0
        for k, (scale, share) in enumerate(((0.95, 1.0), (2.1, 0.42))):
            n = noise2(u * scale + 11.0 * k, v * scale, self.seed + 41 + k)
            creases = creases + share * np.sqrt(n * n + 0.02)
        height = height + self.relief * START * 0.62 * creases * smoothstep(0.05, 0.6, np.abs(across))
        height = height + 0.018 * p.feature_size * along
        wavelength, k = 0.5 * p.feature_size, 0
        while wavelength > narrowest:
            c, s = np.cos(1.1 * k), np.sin(1.1 * k)
            size = 0.16 * (0.3 + p.roughness) * START * self.relief * (wavelength / p.feature_size) ** 0.95
            height = height + size * noise2((c * x - s * y) / wavelength + 3.1 * k, (s * x + c * y) / wavelength, self.seed + 300 + k)
            wavelength *= 0.52
            k += 1
        return height.astype(np.float32)

    def _uplift(self, x, y) -> np.ndarray:
        """Rise of the rock over the whole run. Uneven, so that some summits stand above others."""
        p, fs = self.p, self.p.feature_size
        across, along = self._trough(x, y)
        crest = np.clip(ridged2(x / fs * 0.5, y / fs * 0.5, self.seed + 31, 3, gain=0.45), 0.0, 1.3)
        even = 1.0 - p.ridge_sharpness
        pattern = (0.55 + 0.5 * even + (1.3 - even) * crest) * (0.8 + 0.6 * self._headland(along))
        pattern = pattern * (0.4 + 0.6 * smoothstep(0.0, 0.5, np.abs(across)))
        pattern = pattern + 1.3 * p.peaks * self._massif(x, y)
        return (RISE * self.relief * pattern).astype(np.float32)

    def _weakness(self, x, y) -> np.ndarray:
        """How easily rivers cut the rock, around 1. Uneven rock is what makes side valleys differ in size.

        The rock under the stage is hard, so a shoulder of the valley side is left standing there.
        """
        p, fs = self.p, self.p.feature_size
        uneven = np.exp(0.9 * fbm2(x / fs * 0.9 + 6.0, y / fs * 0.9, self.seed + 45, 3, gain=0.5))
        r = np.hypot(x - p.stage_x, y - p.stage_y) / (0.16 * fs)
        return (np.clip(uneven, 0.3, 3.0) * (1.0 - 0.8 * np.exp(-r * r))).astype(np.float32)

    # ------------------------------------------------------------------------- the main river

    def _profiles(self) -> None:
        """Water level along the course on the young land and at the end."""
        p, course = self.p, self.course
        wide = self.grids[0]
        ground = sample_points(wide, course.x, course.y)
        ground = np.where(self._inside(course, self.grids[1], 0.0), sample_points(self.grids[1], course.x, course.y), ground)
        young = rivers.profile(ground, course.step, 0.10 * p.feature_size)
        # A river that has reached its balance falls more gently the more water it carries.
        here = int(np.argmin(np.hypot(course.x - p.stage_x, course.y - p.stage_y)))
        grade = 0.006 * np.clip(course.area / course.area[here], 1e-3, None) ** -0.45
        old = np.cumsum(np.minimum(grade, 0.16)) * course.step
        old = old - old[here] + young[here]
        self._young, self._old = young, np.minimum(old, young + 0.04 * self.relief)
        s = course.s / p.feature_size
        rows = [0.80 + 0.75 * noise2(s * 1.15, np.full_like(s, row), self.seed + 90) for row in (2.2, 8.8)]
        size = np.clip(course.area / course.area[here], 0.02, 1.6) ** 0.35
        self._floor = 0.5 * p.river_floor * np.clip(np.array(rows), 0.35, 1.5) * size

    @staticmethod
    def _inside(course, grid: Grid, margin: float) -> np.ndarray:
        x, y, extent = course.x - grid.x0, course.y - grid.y0, grid.extent
        return (x > margin) & (y > margin) & (x < extent - margin) & (y < extent - margin)

    def _river_at(self, age: float) -> tuple[np.ndarray, np.ndarray]:
        settle = age * (2.0 - age)
        level = self._young + (self._old - self._young) * settle
        first = np.maximum(0.9 * self.p.river_width * river_size(age), 0.42 * self._floor)
        return level, first + np.maximum(self._floor - first, 0.0) * age ** 1.25

    # ------------------------------------------------------------------------------- the run

    def _run(self, until: float) -> None:
        p, course = self.p, self.course
        rate = RISE * self.relief / self.steps
        reference_area = (p.feature_size / 3.0) ** 2
        reference_slope = 0.55 * self.relief / p.feature_size
        strength = 5.5 * p.erosion ** 1.5 * rate / (reference_slope * reference_area ** 0.45)
        creep = p.softness * 0.022 * p.feature_size * np.sqrt(78.0 / self.steps)
        works = [_Works(self, grid, n) for n, grid in enumerate(self.grids)]
        every = max(1, int(round(self.steps / CHECKPOINTS)))
        last = int(np.ceil(until * self.steps - 1e-9))
        for w in works:
            w.drain()
        self.stages.append(Stage(0.0, [w.h.copy() for w in works], [w.log_area() for w in works], *self._river_at(0.0)))
        for step in range(1, last + 1):
            age = step / self.steps
            level, floor = self._river_at(age)
            wide, fine = works
            # Soil lies deep on young land and creeps, so only the larger side valleys can form at
            # first. As slopes steepen the soil is stripped, and gullies cut the bare rock between them.
            soil = creep * (0.45 + 2.7 * (1.0 - age) ** 3)
            wide.step(strength, soil, level, floor)
            fine.follow(wide)
            fine.step(strength, soil, level, floor)
            if step % every == 0 or step == last:
                self.stages.append(Stage(age, [w.h.copy() for w in works], [w.log_area() for w in works], level, floor))

    def stage(self, age: float) -> Stage:
        """The land at ``age``, blended from the two nearest stages that were kept."""
        ages = [s.age for s in self.stages]
        age = float(np.clip(age, 0.0, ages[-1]))
        k = min(int(np.searchsorted(ages, age, side="right")), len(ages) - 1)
        if k == 0:
            return self.stages[0]
        a, b = self.stages[k - 1], self.stages[k]
        t = np.float32((age - a.age) / (b.age - a.age))
        blend = [[u + (v - u) * t for u, v in zip(*pair)] for pair in ((a.heights, b.heights), (a.drains, b.drains))]
        return Stage(age, *blend, *self._river_at(age))

    def land(self, age: float) -> tuple[list[Grid], np.ndarray, np.ndarray]:
        """Grids at ``age``, widest first, each running into the next; and the river's level and floor.

        Every grid carries a layer ``flow``: 0 near divides, 1 along the main streams.
        """
        stage = self.stage(age)
        grids = [self._far_land()]
        for grid, z, drain in zip(self.grids, stage.heights, stage.drains):
            made = Grid(grid.x0, grid.y0, grid.cell, z.copy())
            flow = np.clip((drain - 2.0 * np.log10(self.p.feature_size) + 3.2) / 3.2, 0.0, 1.0)
            made.layers["flow"] = erosion.blur(flow.astype(np.float32), 0.8)
            match_parent(made, grids[-1])
            grids.append(made)
        return grids, stage.level, stage.floor

    def _far_land(self) -> Grid:
        """Ranges beyond the wide grid, out to the edge of the mesh. Seen only as distant outlines."""
        extent, n = 2.1 * MESH_REACH, 321
        grid = Grid(-extent / 2, -extent / 2, extent / (n - 1), np.zeros((n, n), np.float32))
        x, y = grid.mesh_axes()
        across, along = self._trough(x, y)
        fs = self.p.feature_size
        z = self.relief * START * self._swell(x, y) * (1.0 - np.exp(-(np.abs(across) / 0.95) ** 1.6)) * 1.35
        z = z + 0.018 * fs * np.clip(along, None, 12.0) + rim_rise(x, y, 0.012)
        grid.z = z.astype(np.float32)
        grid.layers["flow"] = np.zeros_like(grid.z)
        return grid


class _Works:
    """One grid of the run with everything about it that does not change."""

    def __init__(self, run: ValleyRun, grid: Grid, index: int):
        p = run.p
        self.grid, self.cell, self.h = grid, grid.cell, grid.z.copy()
        x, y = grid.mesh_axes()
        shape = self.h.shape
        self.lift = run._uplift(x, y) / run.steps
        self.weakness = run._weakness(x, y).ravel()
        rng = np.random.default_rng([run.seed & 0xFFFFFFFF, 60 + index])
        self.bias = 1.0 - 0.5 * rng.random((8, *shape), np.float32)
        hard = fbm2(x / (0.12 * p.feature_size), y / (0.12 * p.feature_size), 4021, 3, gain=0.6)
        self.tangent = np.tan(np.radians(p.talus_angle)) * np.clip(1.0 + 0.5 * hard, 0.7, 1.4).astype(np.float32)
        self.course, self.slope_length = run.course, 0.35 * p.feature_size
        reach = float(run._floor.max()) + 2.0 * p.river_width + 2.0 * grid.cell
        s, n = run.course.locate(x, y, reach)
        self.near = np.nonzero(np.isfinite(n).ravel())[0]
        self.s, self.n = s.ravel()[self.near], n.ravel()[self.near]
        self.edge = erosion.edge_mask(shape).ravel()
        self.rim = self.h.ravel().copy()
        self.rain = np.full(self.h.size, grid.cell ** 2)
        self.rill = p.feature_size / 110.0
        self.inside = self.rim_cells = None      # which cells of the wide grid lie inside this one, and the cells of its rim

    def cutting_area(self) -> np.ndarray:
        """Drained area as the rivers feel it, the same on coarse and fine grids.

        On an open slope water runs in sheets and rills, and a cell twice as wide only collects it from
        twice the width, so there the area counts per ``rill`` meters of width and not per cell (after
        Pelletier, "Minimizing the grid-resolution dependence of flow-routing algorithms for
        geomorphic applications", Geomorphology, 2010). In a channel the whole area counts.
        """
        first, full = 25.0 * self.rill ** 2, 900.0 * self.rill ** 2
        share = np.where(self.area < full, self.rill / self.cell, 1.0)
        # Only between the two, with a little to spare for rounding, does the share need working out.
        between = np.flatnonzero((self.area > 0.99 * first) & (self.area < 1.01 * full))
        channel = np.clip(np.log(self.area[between] / first) / np.log(full / first), 0.0, 1.0)
        share[between] = (self.rill / self.cell) ** (1.0 - channel)
        return self.area * share

    def follow(self, wide: "_Works") -> None:
        """Take over the height of the rim, and the streams that cross it, from the wide grid."""
        g, w = self.grid, wide.grid
        n, m = g.z.shape[0], w.z.shape[0]
        if self.inside is None:
            self.rim_cells = np.nonzero(self.edge)[0]
            cells = np.arange(wide.h.size)
            cx, cy = w.x0 + (cells % m) * w.cell, w.y0 + (cells // m) * w.cell
            self.inside = (cx > g.x0) & (cy > g.y0) & (cx < g.x0 + g.extent) & (cy < g.y0 + g.extent)
        at = self.rim_cells
        x, y = g.x0 + (at % n) * g.cell, g.y0 + (at // n) * g.cell
        self.rim[at] = sample_points(Grid(w.x0, w.y0, w.cell, wide.h), x, y)
        enters = np.nonzero(~self.inside & self.inside[wide.receiver])[0]
        self.rain[:] = g.cell ** 2
        i = np.clip(np.rint((w.x0 + (enters % m) * w.cell - g.x0) / g.cell), 0, n - 1).astype(np.int64)
        j = np.clip(np.rint((w.y0 + (enters // m) * w.cell - g.y0) / g.cell), 0, n - 1).astype(np.int64)
        np.add.at(self.rain, j * n + i, wide.area[enters])

    def drain(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where the water of every cell goes, how far, and how much ground each cell drains."""
        self.receiver, length = erosion.receivers(self.h, self.cell, bias=self.bias)
        self.area = erosion.accumulate(self.receiver, self.rain)
        return self.receiver, length, self.area

    def log_area(self) -> np.ndarray:
        return np.log10(self.area).astype(np.float32).reshape(self.h.shape)

    def step(self, strength: float, creep: float, level: np.ndarray, floor: np.ndarray) -> None:
        """One step of uplift, river incision, landslides and creep."""
        h, course = self.h, self.course
        receiver, length, _ = self.drain()
        left, right, height = (np.interp(self.s, course.s, t) for t in (floor[0], floor[1], level))
        on_floor = np.abs(self.n) < np.maximum(np.where(self.n > 0.0, right, left), 0.75 * self.cell)
        ground = height + rivers.FLOOR_FALL * np.abs(self.n)
        fixed, target = self.edge.copy(), self.rim.copy()
        fixed[self.near[on_floor]] = True
        target[self.near[on_floor]] = ground[on_floor]
        ratio = strength * self.weakness * self.cutting_area() ** 0.45 / length
        h = erosion.cut_down(h, self.lift, ratio, receiver, fixed, target)
        h = erosion.blur(erosion.settle(h, self.cell, self.tangent, 6, self.slope_length), creep / self.cell)
        h.ravel()[fixed] = target[fixed]
        self.h = h
