"""Moreeb-inspired dune: analytic heightfield + friction field.

Single source of truth. The physics engine queries it directly and the frontend renders the
arrays produced by `Terrain.grid()`, so what you see is what the truck drives on.

Coordinates (right-handed, Y up):  x = lateral,  z = climbing direction,  y = elevation.
"""
from __future__ import annotations

import os
import numpy as np

X_MIN, X_MAX = -60.0, 60.0
Z_MIN = -30.0

HEIGHT = float(os.environ.get('MOREEB_HEIGHT', '38'))     # total climb (m)
ZA = 16.0                                                  # foot of the ramp (z)
RAMP = float(os.environ.get('MOREEB_RAMP', '42'))          # horizontal length of the climb (m) -> sustained slope = atan(HEIGHT / RAMP)
ZB = ZA + RAMP                                             # top edge of the ramp, where the flat summit plateau starts
W = 3.0                                                    # rounding of the two corners (m)
M = HEIGHT / RAMP                                          # slope (rise / run) along the whole climb
BOWL = 0.0012          # gentle lateral bowl that funnels the truck back in
N_WAVES = 18           # random wave components that give the surface its irregular, natural relief
N_STEPS = 5            # soft shelves ("steps") on the climb, placed at random
SUMMIT_Z = ZB + 10.0   # flag, on the flat plateau at the top
Z_MAX = ZB + 45.0
MU_SCALE = float(os.environ.get('MOREEB_MUS', '2.4'))   # tyre/sand grip multiplier (needed for very steep slopes)


class Terrain:
    def __init__(self, seed: int = 7):
        r = np.random.default_rng(seed)
        # Irregular relief: many sinusoids with random directions, random phases and log-uniform wavelengths
        # (7-70 m). With this many incommensurate components no regular row/column pattern survives, so the
        # surface reads as natural rolling sand. Amplitude grows with wavelength (roughly 1/f noise).
        lam = np.exp(r.uniform(np.log(7.0), np.log(70.0), N_WAVES))
        ang = r.uniform(0.0, 2.0 * np.pi, N_WAVES)
        k = 2 * np.pi / lam
        self.rk = np.stack([k * np.sin(ang), k * np.cos(ang)], axis=1)  # (kx, kz)
        self.ra = 0.0048 * lam ** 0.85
        self.rp = r.uniform(0, 2 * np.pi, N_WAVES)
        # a few soft shelves at random heights up the hill, each with its own lean, drop and size
        base = np.linspace(ZA + 8.0, ZB - 8.0, N_STEPS)
        self.sz = base + r.uniform(-3.0, 3.0, N_STEPS)
        self.sa = r.uniform(0.06, 0.14, N_STEPS)
        self.sc = r.uniform(-0.55, 0.55, N_STEPS)
        self.sw = 4.2
        # soft-sand patches (x, z, wx, wz)
        self.patch = np.stack([
            r.uniform(-35, 35, 8), r.uniform(ZA + 4.0, ZB, 8),
            r.uniform(8, 14, 8), r.uniform(12, 22, 8)], axis=1)
    # ------------------------------------------------------- numba interface
    def numba_args(self):
        if getattr(self, "_nargs", None) is None:
            tc = np.array([M, ZA, W, BOWL, ZB, self.sw])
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
        u1 = (z - ZA) / W
        u2 = (z - ZB) / W
        # constant-slope ramp between ZA and ZB with rounded corners, flat on both sides:
        # h = M*W*(softplus(u1) - softplus(u2)),  dh/dz = M*(sigmoid(u1) - sigmoid(u2))
        h = M * W * (np.logaddexp(0.0, u1) - np.logaddexp(0.0, u2)) + BOWL * x * x
        dz = M * (1.0 / (1.0 + np.exp(-u1)) - 1.0 / (1.0 + np.exp(-u2)))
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
        mu = 0.66 + 0.08 * np.sin(0.11 * x + 0.045 * z + 1.0) * np.cos(0.07 * z - 0.05 * x)
        xc = 15.0 * np.sin(z / 36.0 + 0.6)                      # firm, winding hard-pack corridor
        mu = mu + 0.30 * np.exp(-((x - xc) / 7.0) ** 2)
        xe, ze = x[..., None], z[..., None]
        p = self.patch
        mu = mu - 0.25 * np.exp(-(((xe - p[:, 0]) / p[:, 2]) ** 2 + ((ze - p[:, 1]) / p[:, 3]) ** 2)).sum(-1).clip(0, 1.2)
        mu = mu + 0.02 * np.sin(0.9 * x + 0.4 * z)               # fine crust / ripple variation
        return MU_SCALE * np.clip(mu, 0.22, 1.1)

    # -------------------------------------------------------------------- grid
    def grid(self, dx: float = 1.5) -> dict:
        xs = np.arange(X_MIN, X_MAX + 1e-6, dx)
        zs = np.arange(Z_MIN, Z_MAX + 1e-6, dx)
        X, Z = np.meshgrid(xs, zs)
        H = self.height(X, Z)
        M = self.friction(X, Z) / MU_SCALE   # relative grip, so the traction overlay keeps its colour scale
        return {
            "x0": float(xs[0]), "z0": float(zs[0]), "dx": dx, "nx": len(xs), "nz": len(zs),
            "heights": np.round(H, 3).ravel().tolist(),
            "mu": np.round(M, 3).ravel().tolist(),
            "summit": [0.0, float(self.height(0.0, SUMMIT_Z)), SUMMIT_Z],
            "hmax": float(H.max()),
        }
