"""Vehicle wrapper around the Numba kernel (see kernel.py for the dynamics)."""
from __future__ import annotations

import math

import numpy as np

from .config import VehicleConfig
from .kernel import sim
from .terrain import Terrain


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


class Vehicle:
    WHEELS = ("FL", "FR", "RL", "RR")

    def __init__(self, terrain: Terrain, cfg: VehicleConfig | None = None):
        self.t = terrain
        self.P = cfg or VehicleConfig()
        self.targs = terrain.numba_args()
        self.mounts = np.zeros((4, 3))
        # Hilux single-cab body (see public/models/hilux.glb): bumpers z=+2.33 / -2.97, roof ~0.97 m above the CoM
        self.hull = np.array([
            [0.85, -0.48, 2.33], [-0.85, -0.48, 2.33], [0.85, -0.43, -2.97], [-0.85, -0.43, -2.97],
            [0.0, -0.57, 0.0], [0.8, 0.97, 0.68], [-0.8, 0.97, 0.68], [0.8, 0.97, -0.75], [-0.8, 0.97, -0.75]])
        self.refresh_params()
        self.reset(0.0, 5.0, 0.0)

    def refresh_params(self):
        P = self.P
        wx = P.wheel_x
        self.mounts[:] = [[wx, 0, P.axle_front], [-wx, 0, P.axle_front], [wx, 0, P.axle_rear], [-wx, 0, P.axle_rear]]
        self.I = np.array(P.inertia, dtype=np.float64)
        self.pv = np.array([
            P.mass, P.wheel_radius, P.wheel_inertia, P.susp_len, P.susp_travel, P.susp_k, P.susp_c,
            P.bump_k, P.drive_torque, P.omega_free, P.brake_torque, P.roll_res, P.drag, P.ang_damp,
            P.slip_vmin, P.Bx, P.Cx, P.By, P.Cy, P.dig_rate, P.dig_threshold, P.sink_recover,
            P.sink_recover_speed, P.sink_mu_loss, P.grip])

    def reset(self, x: float, z: float, yaw: float = 0.0):
        n = self.t.normal(x, z)
        f0 = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
        f = f0 - n * (f0 @ n)
        f /= np.linalg.norm(f)
        R = np.stack([np.cross(n, f), n, f], axis=1)
        self.q = mat_to_quat(R)
        self.p = np.array([x, float(self.t.height(x, z)) + 0.95, z])
        self.v = np.zeros(3)
        self.w = np.zeros(3)
        self.omega = np.zeros(4)
        self.wheel_angle = np.zeros(4)
        self.sink = np.zeros(4)
        self.comp = np.zeros(4)
        self.kappa = np.zeros(4)
        self.mu_t = np.full(4, 0.6)
        self.fn = np.zeros(4)
        self.flags = np.zeros(2)
        self.steer = 0.0

    def step_n(self, n: int, dt: float, throttle: float, steer: float, brake: float):
        sim(n, dt, throttle, steer, brake, self.p, self.q, self.v, self.w, self.omega,
            self.wheel_angle, self.sink, self.comp, self.kappa, self.mu_t, self.fn, self.flags,
            self.pv, self.mounts, self.hull, self.I, *self.targs)
        self.steer = steer

    def step(self, dt, throttle, steer, brake):
        self.step_n(1, dt, throttle, steer, brake)

    @property
    def hull_hit(self) -> bool:
        return bool(self.flags[0] > 0.5)

    def axes(self):
        R = quat_to_mat(self.q)
        return R[:, 0], R[:, 1], R[:, 2]  # left, up, forward (world)

    def state_dict(self) -> dict:
        return {
            "p": self.p.copy(), "q": self.q.copy(), "v": self.v.copy(),
            "wa": self.wheel_angle.copy(), "om": self.omega.copy(), "comp": self.comp.copy(),
            "slip": self.kappa.copy(), "sink": self.sink.copy(), "mu": self.mu_t.copy(),
            "steer": float(self.steer),
        }
