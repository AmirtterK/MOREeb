"""Phase 1 verification: terrain sanity + vehicle physics behaves physically.

Run:  .venv\\Scripts\\python -m pytest tests/test_physics.py -s
"""
import math
import time

import numpy as np

from moreeb.physics import Vehicle
from moreeb.terrain import Terrain, SUMMIT_Z, MU_SCALE


def drive(veh, seconds, throttle=0.0, steer=0.0, brake=0.0, hz=120):
    for _ in range(int(seconds * hz)):
        veh.step(1.0 / hz, throttle, steer, brake)


def test_terrain_profile():
    t = Terrain()
    zs = np.linspace(0, 200, 400)
    h, _, dz = t.height_grad(np.zeros_like(zs), zs)
    slope_deg = np.degrees(np.arctan(dz))
    print(f"summit height {t.height(0.0, SUMMIT_Z):.1f} m, max slope {slope_deg.max():.1f} deg")
    assert 25 < t.height(0.0, SUMMIT_Z) < 60
    assert slope_deg.max() > 22
    mu = t.friction(*np.meshgrid(np.linspace(-45, 45, 60), np.linspace(0, 200, 120)))
    print(f"mu range {mu.min():.2f}..{mu.max():.2f}")
    assert mu.min() / MU_SCALE < 0.5 and mu.max() / MU_SCALE > 0.85


def test_analytic_gradient_matches_finite_difference():
    t = Terrain()
    x, z, e = 7.3, 88.1, 1e-5
    _, gx, gz = t.height_grad(x, z)
    fx = (t.height(x + e, z) - t.height(x - e, z)) / (2 * e)
    fz = (t.height(x, z + e) - t.height(x, z - e)) / (2 * e)
    assert abs(gx - fx) < 1e-4 and abs(gz - fz) < 1e-4


def test_numba_matches_numpy_terrain():
    t = Terrain()
    rng = np.random.default_rng(1)
    for _ in range(50):
        x, z = rng.uniform(-50, 50), rng.uniform(-20, 250)
        h, gx, gz = t.height_grad(x, z)
        h2, gx2, gz2 = t.hg_fast(x, z)
        assert abs(h - h2) < 1e-9 and abs(gx - gx2) < 1e-9 and abs(gz - gz2) < 1e-9
        assert abs(float(t.friction(x, z)) - t.mu_fast(x, z)) < 1e-9


def test_settles_on_suspension():
    veh = Vehicle(Terrain())
    veh.reset(0.0, 5.0, 0.0)
    drive(veh, 2.0, brake=1.0)
    print("settled comp", np.round(veh.comp, 3), "speed", np.linalg.norm(veh.v))
    assert np.all(veh.comp > 0.0) and np.all(veh.comp < 0.5)
    assert np.linalg.norm(veh.v) < 0.5


def test_throttle_accelerates_forward():
    veh = Vehicle(Terrain())
    veh.reset(0.0, 5.0, 0.0)
    drive(veh, 0.6, brake=1.0)
    z0 = veh.p[2]
    drive(veh, 4.0, throttle=0.6)
    print("moved", veh.p[2] - z0, "m, v", np.round(veh.v, 2))
    assert veh.p[2] - z0 > 5.0


def test_full_throttle_on_soft_sand_spins_more_than_moderate():
    t = Terrain()
    out = {}
    for thr in (0.25, 1.0):
        veh = Vehicle(t)
        veh.reset(0.0, 40.0, 0.0)
        drive(veh, 0.6, brake=1.0)
        slips = []
        for _ in range(480):
            veh.step(1 / 120, thr, 0.0, 0.0)
            slips.append(np.mean(np.abs(np.clip(veh.kappa, -3, 3))))
        out[thr] = (np.mean(slips), veh.sink.mean())
    print("mean slip / sink", out)
    assert out[1.0][0] > out[0.25][0]


def test_rolls_back_downhill_when_idle():
    veh = Vehicle(Terrain())
    veh.reset(0.0, 40.0, 0.0)   # mid-ramp
    drive(veh, 0.6, brake=1.0)
    z0 = veh.p[2]
    drive(veh, 3.0)
    print("roll-back", veh.p[2] - z0)
    assert veh.p[2] < z0 - 1.0


def test_stable_over_long_random_driving():
    veh = Vehicle(Terrain())
    veh.reset(0.0, 5.0, 0.0)
    rng = np.random.default_rng(0)
    for _ in range(60):
        drive(veh, 0.5, rng.uniform(0, 1), rng.uniform(-1, 1) * 0.5, rng.uniform(0, 0.3))
        assert np.all(np.isfinite(veh.p)) and np.all(np.isfinite(veh.v))
        assert np.linalg.norm(veh.q) > 0.99
        if veh.p[2] > 148 or abs(veh.p[0]) > 55:
            break


def test_physics_speed():
    veh = Vehicle(Terrain())
    veh.reset(0.0, 5.0, 0.0)
    t0 = time.perf_counter()
    n = 1200
    for _ in range(n):
        veh.step(1 / 120, 0.5, 0.0, 0.0)
    dt = time.perf_counter() - t0
    print(f"{n / dt:.0f} physics substeps/s  ({n / dt / 120:.1f}x realtime)")
    assert n / dt > 20000
