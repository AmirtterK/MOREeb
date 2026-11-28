"""Gymnasium environment: an off-road truck tries to climb Moreeb Hill.

Observation (37, normalised, clipped to [-5, 5])   see OBS_LABELS
Action      (3, continuous)                          throttle [0,1], steering [-1,1], brake [0,1]

Reward (all weights live in RewardWeights and can be changed while training):
  + climb      potential-based shaping  Phi = elevation + 0.15 * progress   (telescopes -> cannot be farmed by
                                         moving forward and backward: the net over any cycle is Phi_end - Phi_start)
  + frontier   bonus only for NEW best elevation this episode (no pay for re-climbing lost ground)
  + momentum   forward-speed bonus, paid only on frontier steps
  - wheelspin  penalty on excess slip speed (digging in)
  - backslide  penalty for backwards motion
  - time       small per-step cost
  terminal: +success (+time bonus) | -flip | -out_of_bounds | -stuck (no new best elevation for `stuck_time`)
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import EnvConfig, RewardWeights, VehicleConfig
from .physics import Vehicle
from .terrain import Terrain, SUMMIT_Z, corridor_x

OBS_LABELS = (
    ["pos_x", "pos_y", "pos_z", "vel_x", "vel_y(vertical)", "vel_z", "v_forward", "v_lateral",
     "pitch", "roll", "heading_err", "dist_summit", "slope_long", "slope_lat"]
    + [f"wheel_w_{w}" for w in Vehicle.WHEELS]
    + [f"slip_{w}" for w in Vehicle.WHEELS]
    + [f"traction_mu_{w}" for w in Vehicle.WHEELS]
    + [f"sinkage_{w}" for w in Vehicle.WHEELS]
    + ["throttle", "steering", "brake"]
    + ["stuck_timer", "time_elapsed"]
    + ["corridor_dx", "corridor_dx_ahead"]
)
OBS_GROUPS = [
    ("Position", 0, 3), ("Velocity", 3, 8), ("Orientation", 8, 11), ("Terrain", 11, 14),
    ("Wheel speed", 14, 18), ("Wheel slip", 18, 22), ("Traction μ", 22, 26), ("Sinkage", 26, 30), ("Controls", 30, 33), ("Timers", 33, 35), ("Corridor", 35, 37),
]
OBS_DIM = len(OBS_LABELS)
assert OBS_DIM == 37


class MoreebEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig | None = None, vcfg: VehicleConfig | None = None,
                 rw: RewardWeights | None = None, terrain: Terrain | None = None):
        super().__init__()
        self.cfg = cfg or EnvConfig()
        self.rw = rw or RewardWeights()
        self.terrain = terrain or Terrain()
        self.veh = Vehicle(self.terrain, vcfg)
        self.dt_ctrl = 1.0 / self.cfg.control_hz
        self.substeps = self.cfg.physics_hz // self.cfg.control_hz
        self.dt_phys = self.dt_ctrl / self.substeps
        sy = float(self.terrain.height(0.0, SUMMIT_Z))
        self.summit = np.array([0.0, sy, SUMMIT_Z])
        self.action_space = spaces.Box(low=np.array([0.0, -1.0, 0.0], np.float32),
                                       high=np.array([1.0, 1.0, 1.0], np.float32), dtype=np.float32)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(OBS_DIM,), dtype=np.float32)
        self.thr = self.brk = self.steer = 0.0
        self._init_episode_state()

    # ------------------------------------------------------------------ helpers
    def _init_episode_state(self):
        self.t = 0.0
        self.steps = 0
        self.ep_reward = 0.0
        self.best_elev = 0.0
        self.best_z = 0.0
        self.t_improve = 0.0
        self.y0 = 0.0
        self.z0 = 0.0
        self.prev_phi = 0.0
        self.max_back = 0.0
        self.min_up = 1.0
        self.hist = {k: [] for k in ("thr", "slip", "mu", "speed", "z", "x", "elev")}
        self.last_info: dict = {}

    def _geometry(self):
        left, up, fwd = self.veh.axes()
        return left, up, fwd

    def _slip_metrics(self):
        v = self.veh
        left, up, fwd = self._geometry()
        vf = float(v.v @ fwd)
        slip = float(np.mean(np.clip(np.abs(v.kappa), 0.0, 1.0)))
        slip_speed = np.abs(v.omega * v.P.wheel_radius - vf)
        excess = float(np.mean(np.clip((slip_speed - 2.0) / 8.0, 0.0, 1.0)))
        return vf, slip, excess

    def _obs(self) -> np.ndarray:
        v = self.veh
        left, up, fwd = self._geometry()
        p, vel = v.p, v.v
        _, hx, hz = self.terrain.hg_fast(p[0], p[2])
        d = float(np.linalg.norm(self.summit - p))
        o = np.empty(OBS_DIM, np.float32)
        o[0:3] = (p[0] / 45.0, (p[1] - self.y0) / 70.0, (p[2] - 100.0) / 100.0)
        o[3:6] = vel / 15.0
        o[6] = float(vel @ fwd) / 15.0
        o[7] = float(vel @ left) / 8.0
        o[8] = math.asin(max(-1.0, min(1.0, fwd[1]))) / (math.pi / 3)
        o[9] = math.asin(max(-1.0, min(1.0, left[1]))) / (math.pi / 3)
        o[10] = math.atan2(fwd[0], fwd[2]) / math.pi
        o[11] = d / 120.0
        o[12] = math.atan(hz) / (math.pi / 4)
        o[13] = math.atan(hx) / (math.pi / 4)
        o[14:18] = v.omega / (v.P.omega_free * 0.86)
        o[18:22] = np.clip(v.kappa, -3.0, 3.0) / 3.0
        o[22:26] = (v.mu_t - 0.6) / 0.4
        o[26:30] = v.sink * 2.0 - 1.0
        o[30] = self.thr * 2.0 - 1.0
        o[31] = self.steer / v.P.max_steer
        o[32] = self.brk * 2.0 - 1.0
        # the two episode clocks that end an episode, so the (otherwise hidden) deadlines are part of the state
        o[33] = min(1.0, max(0.0, (self.t - self.t_improve) / self.cfg.stuck_time)) * 2.0 - 1.0
        o[34] = min(1.0, max(0.0, self.t / self.cfg.max_time)) * 2.0 - 1.0
        # where the firm green line is: sideways distance to it right here and 15 m further up (+ = it is to the +x side)
        o[35] = (float(corridor_x(p[2])) - p[0]) / 15.0
        o[36] = (float(corridor_x(p[2] + 15.0)) - p[0]) / 15.0
        return np.clip(o, -5.0, 5.0)

    # ------------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        c = self.cfg
        rnd = bool(opts.get("randomize", c.randomize_start))
        x = float(opts.get("start_x", self.np_random.uniform(-c.start_x_range, c.start_x_range) if rnd else 0.0))
        yaw = float(opts.get("yaw", self.np_random.uniform(-c.start_yaw_range, c.start_yaw_range) if rnd else 0.0))
        self._init_episode_state()
        self.veh.reset(x, c.start_z, yaw)
        self.thr = self.brk = self.steer = 0.0
        n_settle = int(c.settle_time * c.physics_hz)
        self.veh.step_n(n_settle, self.dt_phys, 0.0, 0.0, 1.0)  # parked on its brakes while the suspension settles
        self.veh.omega[:] = 0.0
        self.veh.v[:] *= 0.0
        self.veh.w[:] *= 0.0
        self.y0 = float(self.veh.p[1])
        self.z0 = float(self.veh.p[2])
        self.prev_phi = 0.0
        self.best_z = self.z0
        obs = self._obs()
        self.last_info = self._info({})
        return obs, self.last_info

    def step(self, action):
        c, rw, v = self.cfg, self.rw, self.veh
        a = np.asarray(action, dtype=np.float64).reshape(3)
        thr_t = float(np.clip(a[0], 0.0, 1.0))
        steer_t = float(np.clip(a[1], -1.0, 1.0)) * v.P.max_steer
        brk_t = float(np.clip(a[2], 0.0, 1.0))
        dt = self.dt_ctrl
        self.thr += (thr_t - self.thr) * (1.0 - math.exp(-dt / v.P.throttle_tau))
        self.brk += (brk_t - self.brk) * (1.0 - math.exp(-dt / v.P.brake_tau))
        ds = steer_t - self.steer
        mx = v.P.steer_rate * dt
        self.steer += max(-mx, min(mx, ds))

        v.step_n(self.substeps, self.dt_phys, self.thr, self.steer, self.brk)
        self.t += dt
        self.steps += 1

        p = v.p
        elev = float(p[1] - self.y0)
        prog = float(p[2] - self.z0)
        vf, slip, excess = self._slip_metrics()
        _, up, _ = self._geometry()
        self.min_up = min(self.min_up, float(up[1]))

        # ---------------------------------------------------------------- reward
        phi = elev + 0.15 * prog
        r_climb = rw.climb * (phi - self.prev_phi)
        self.prev_phi = phi
        gain = max(0.0, elev - self.best_elev)
        r_front = r_mom = 0.0
        if gain > 0.0:
            self.best_elev = elev
            self.t_improve = self.t
            r_front = rw.frontier * gain
            r_mom = rw.momentum * float(np.clip(vf / 10.0, 0.0, 1.0))
        if p[2] > self.best_z:
            self.best_z = float(p[2])
        self.max_back = max(self.max_back, self.best_z - float(p[2]))
        r_spin = -rw.wheelspin * excess
        r_back = -rw.backslide * max(0.0, -float(v.v[2])) / 5.0
        r_time = -rw.time
        reward = r_climb + r_front + r_mom + r_spin + r_back + r_time

        # ----------------------------------------------------------- termination
        terminated = truncated = False
        reason = ""
        r_term = 0.0
        if p[2] >= c.summit_z:
            terminated, reason = True, "success"
            frac = (c.slow_time - self.t) / max(1e-6, c.slow_time - c.target_time)  # 1 at target_time, 0 at slow_time
            r_term = rw.success + rw.time_bonus * min(1.0, max(0.0, frac))
        elif up[1] < c.flip_up:
            terminated, reason, r_term = True, "flipped", -rw.flip
        elif abs(p[0]) > c.x_limit or p[2] < c.z_back_limit:
            terminated, reason, r_term = True, "out_of_bounds", -rw.out_of_bounds
        elif self.t - self.t_improve > c.stuck_time:
            terminated, reason, r_term = True, "stuck", -rw.stuck
        elif self.t >= c.max_time:
            truncated, reason = True, "time_limit"
        reward += r_term
        self.ep_reward += reward

        h = self.hist
        mu_mean = float(v.mu_t.mean())
        h["thr"].append(self.thr); h["slip"].append(slip); h["mu"].append(mu_mean)
        h["speed"].append(float(np.linalg.norm(v.v))); h["z"].append(float(p[2]))
        h["x"].append(float(p[0])); h["elev"].append(elev)

        comps = {"climb": r_climb, "frontier": r_front, "momentum": r_mom, "wheelspin": r_spin,
                 "backslide": r_back, "time": r_time, "terminal": r_term}
        info = self._info(comps, slip=slip, excess=excess, vf=vf, elev=elev)
        if terminated or truncated:
            info["episode"] = self.episode_summary(reason)
        self.last_info = info
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------- reports
    def _info(self, comps: dict, slip=0.0, excess=0.0, vf=0.0, elev=0.0) -> dict:
        v = self.veh
        return {
            "t": self.t, "steps": self.steps, "elev": elev, "max_elev": self.best_elev,
            "progress": float(v.p[2] - self.z0), "dist_summit": float(np.linalg.norm(self.summit - v.p)),
            "speed": float(np.linalg.norm(v.v)), "v_forward": vf, "slip": slip, "spin_excess": excess,
            "ep_reward": self.ep_reward, "reward_components": comps,
        }

    def episode_summary(self, reason: str) -> dict:
        h = {k: np.asarray(x) for k, x in self.hist.items()}
        n = max(1, len(h["thr"]))
        hi = h["slip"] > 0.5
        lo = ~hi
        base = self.hist["z"][0] if n else self.z0
        return {
            "reason": reason, "success": reason == "success",
            "steps": self.steps, "time": self.t, "reward": self.ep_reward,
            "max_elev": self.best_elev, "max_progress": self.best_z - self.z0,
            "final_dist": float(np.linalg.norm(self.summit - self.veh.p)),
            "final_x": float(self.veh.p[0]),
            "mean_slip": float(h["slip"].mean()) if n else 0.0,
            "spin_frac": float(hi.mean()) if n else 0.0,
            "mean_thr": float(h["thr"].mean()) if n else 0.0,
            "thr_hi_slip": float(h["thr"][hi].mean()) if hi.sum() >= 1 else None,
            "thr_lo_slip": float(h["thr"][lo].mean()) if lo.sum() >= 1 else None,
            "n_hi_slip": int(hi.sum()),
            "back_slide": float(self.max_back),
            "mean_mu": float(h["mu"].mean()) if n else 0.0,
            "mean_speed": float(h["speed"].mean()) if n else 0.0,
            "min_up": float(self.min_up),
            "start_z": float(base),
        }

    def snapshot(self) -> dict:
        """Everything the frontend needs to draw the truck, straight from the physics state."""
        s = self.veh.state_dict()
        s.update(thr=self.thr, brk=self.brk, t=self.t, elev=self.last_info.get("elev", 0.0),
                 dist=self.last_info.get("dist_summit", 0.0), speed=self.last_info.get("speed", 0.0),
                 slip_mean=self.last_info.get("slip", 0.0))
        return s
