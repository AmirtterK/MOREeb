"""Moreeb-inspired dune: analytic heightfield + friction field.

Single source of truth. The physics engine queries it directly and the frontend renders the
arrays produced by `Terrain.grid()`, so what you see is what the truck drives on.

Coordinates (right-handed, Y up):  x = lateral,  z = climbing direction,  y = elevation.
"""
from __future__ import annotations

import numpy as np

X_MIN, X_MAX = -60.0, 60.0
Z_MIN, Z_MAX = -30.0, 260.0

HEIGHT = 60.0          # nominal dune height (m)
Z0, S = 105.0, 28.5    # logistic S-curve centre / scale -> steepest section ~28 deg
BOWL = 0.0015          # gentle lateral bowl that funnels the truck back in
SUMMIT_Z = 192.0

# Friction design: plain sand is deliberately marginal on the steep stretch, the firm corridor (the "green" line) is the fast way up.
# kernel.py mirrors these two numbers as literals (numba) - change both files together.
BASE_MU = 0.52
CORRIDOR_MU = 0.32


def corridor_x(z):
    """Centre line of the firm corridor (the green line) at distance z. kernel.py mirrors this formula."""
    return 15.0 * np.sin(np.asarray(z, dtype=np.float64) / 36.0 + 0.6)

_SG0 = 1.0 / (1.0 + np.exp(Z0 / S))


class Terrain:
    def __init__(self, seed: int = 7):
        r = np.random.default_rng(seed)
        # wind-shaped ridges: oblique sine waves
        ang = np.deg2rad([28.0, -52.0, 71.0])
        lam = np.array([24.0, 14.0, 8.5])
        k = 2 * np.pi / lam
        self.rk = np.stack([k * np.sin(ang), k * np.cos(ang)], axis=1)  # (kx, kz)
        self.ra = np.array([0.6, 0.3, 0.12])
        self.rp = r.uniform(0, 2 * np.pi, 3)
        # smooth terrain steps (diagonal shelves)
        self.sz = np.array([36.0, 68.0, 96.0, 124.0, 150.0, 172.0])
        self.sa = np.array([0.30, 0.38, 0.40, 0.40, 0.34, 0.28])
        self.sc = r.uniform(-0.35, 0.35, 6)
        self.sw = 2.4
        # soft-sand patches (x, z, wx, wz)
        self.patch = np.stack([
            r.uniform(-35, 35, 8), r.uniform(25, 185, 8),
            r.uniform(8, 14, 8), r.uniform(12, 22, 8)], axis=1)

    # ------------------------------------------------------- numba interface
    def numba_args(self):
        if getattr(self, "_nargs", None) is None:
            tc = np.array([HEIGHT, Z0, S, BOWL, _SG0, self.sw])
            self._nargs = (tc, np.ascontiguousarray(self.rk), self.ra.copy(), self.rp.copy(),
                           self.sz.copy(), self.sa.copy(), self.sc.copy(), np.ascontiguousarray(self.patch))
        return self._nargs

    def hg_fast(self, x: float, z: float):
        """Scalar (h, dh/dx, dh/dz) via the compiled kernel (same maths as height_grad)."""
        from .kernel import height_grad
        return height_grad(float(x), float(z), *self.numba_args()[:7])

    def mu_fast(self, x: float, z: float) -> float:
        from .kernel import friction
        return friction(float(x), float(z), self.numba_args()[7])

    # ------------------------------------------------------------------ height
    def height_grad(self, x, z):
        """Return (h, dh/dx, dh/dz) for scalar or array inputs (analytic derivatives)."""
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        u = (z - Z0) / S
        sg = 1.0 / (1.0 + np.exp(-u))
        h = HEIGHT * (sg - _SG0) + BOWL * x * x
        dz = HEIGHT / S * sg * (1.0 - sg)
        dx = 2.0 * BOWL * x
        xe, ze = x[..., None], z[..., None]
        ph = self.rk[:, 0] * xe + self.rk[:, 1] * ze + self.rp
        h = h + (self.ra * np.sin(ph)).sum(-1)
        c = self.ra * np.cos(ph)
        dx = dx + (c * self.rk[:, 0]).sum(-1)
        dz = dz + (c * self.rk[:, 1]).sum(-1)
        a = (ze - self.sz - self.sc * xe) / self.sw
        t = np.tanh(a)
        s2 = 1.0 - t * t
        h = h + (self.sa * t).sum(-1)
        dz = dz + (self.sa * s2 / self.sw).sum(-1)
        dx = dx + (-self.sc * self.sa * s2 / self.sw).sum(-1)
        return h, dx, dz

    def height(self, x, z):
        return self.height_grad(x, z)[0]

    def normal(self, x, z):
        _, dx, dz = self.height_grad(x, z)
        n = np.stack([-dx, np.ones_like(dx), -dz], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    # ---------------------------------------------------------------- friction
    def friction(self, x, z):
        """Tyre/sand friction coefficient mu in [0.22, 1.1]."""
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        mu = BASE_MU + 0.10 * np.sin(0.11 * x + 0.045 * z + 1.0) * np.cos(0.07 * z - 0.05 * x)
        xc = 15.0 * np.sin(z / 36.0 + 0.6)                      # firm, winding hard-pack corridor
        mu = mu + CORRIDOR_MU * np.exp(-((x - xc) / 7.0) ** 2)
        xe, ze = x[..., None], z[..., None]
        p = self.patch
        mu = mu - 0.30 * np.exp(-(((xe - p[:, 0]) / p[:, 2]) ** 2 + ((ze - p[:, 1]) / p[:, 3]) ** 2)).sum(-1).clip(0, 1.2)
        mu = mu + 0.04 * np.sin(0.9 * x + 0.4 * z)               # fine crust / ripple variation
        return np.clip(mu, 0.22, 1.1)

    # -------------------------------------------------------------------- grid
    def grid(self, dx: float = 1.5) -> dict:
        xs = np.arange(X_MIN, X_MAX + 1e-6, dx)
        zs = np.arange(Z_MIN, Z_MAX + 1e-6, dx)
        X, Z = np.meshgrid(xs, zs)
        H = self.height(X, Z)
        M = self.friction(X, Z)
        return {
            "x0": float(xs[0]), "z0": float(zs[0]), "dx": dx, "nx": len(xs), "nz": len(zs),
            "heights": np.round(H, 3).ravel().tolist(),
            "mu": np.round(M, 3).ravel().tolist(),
            "summit": [0.0, float(self.height(0.0, SUMMIT_Z)), SUMMIT_Z],
            "hmax": float(H.max()),
        }
