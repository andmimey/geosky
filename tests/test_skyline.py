"""Hills that close the view behind level ground. Plain numpy, no Blender."""

from types import SimpleNamespace

import numpy as np

from geosky.ground import terrain, terrain_shape


def test_the_hills_on_the_skyline_come_closer_when_asked():
    p = terrain.resolve({"preset": "flat", "horizon_relief": 110.0})
    r, a = np.meshgrid(np.linspace(0, 9000, 400), np.linspace(0, 2 * np.pi, 180), indexing="ij")
    rise = lambda q: terrain_shape._add_horizon(np.zeros_like(r), r * np.cos(a), r * np.sin(a), q, 4).mean(axis=1)
    usual, near = rise(p), rise(terrain.resolve({"preset": "flat", "horizon_relief": 110.0, "horizon_distance": 1200.0}))
    first = lambda z: r[np.argmax(z > 0.5 * z[-60:].mean()), 0]
    assert 400 < first(near) < 1200 < 2000 < first(usual)
    assert np.allclose(rise(terrain.resolve({"preset": "flat", "horizon_relief": 110.0, "horizon_distance": 0.9 * p.size + 3500.0}))[-1], usual[-1], rtol=0.2)
    land = SimpleNamespace(river=None, water_level=None, report={"stage_slope_deg": 0.0})
    assert any("horizon_distance does nothing" in n for n in terrain._advice(terrain.resolve({"preset": "tundra", "horizon_distance": 900.0}), land, True))
