"""Central, serialisable configuration for the whole project."""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict, fields

from .terrain import SUMMIT_Z


@dataclass
class VehicleConfig:
    mass: float = 2200.0
    inertia: tuple = (5600.0, 6000.0, 2200.0)  # pitch(x), yaw(y), roll(z) about body axes
    wheel_radius: float = 0.58
    wheel_inertia: float = 14.0
    wheel_x: float = 1.15            # half track width
    axle_front: float = 1.5
    axle_rear: float = -1.45
    susp_len: float = 1.05           # mount -> ground distance at zero compression
    susp_travel: float = 0.55        # bump stop starts here
    susp_k: float = 30000.0
    susp_c: float = 4500.0
    bump_k: float = 250000.0
    drive_torque: float = float(os.environ.get('MOREEB_TORQUE', '8000'))     # Nm per wheel (4WD)
    omega_free: float = 70.0         # rad/s where drive torque tapers to zero
    brake_torque: float = 3200.0
    max_steer: float = 0.5           # rad
    steer_rate: float = 1.8          # rad/s
    throttle_tau: float = 0.12       # s
    brake_tau: float = 0.08          # s
    roll_res: float = 0.07           # rolling resistance in sand
    drag: float = 1.8                # N/(m/s)^2
    ang_damp: float = 0.6
    slip_vmin: float = 1.5
    # tyre curve (sand-like: peak near slip 0.25)
    Bx: float = 7.0
    Cx: float = 1.5
    By: float = 6.0
    Cy: float = 1.4
    # sinkage: spinning digs the tyre in and cuts traction
    dig_rate: float = 0.5
    dig_threshold: float = 1.5       # m/s of slip speed before digging starts
    sink_recover: float = 0.25
    sink_recover_speed: float = 0.06
    sink_mu_loss: float = 0.6


@dataclass
class RewardWeights:
    climb: float = 1.0          # potential-based shaping on (elevation + 0.15*progress)
    frontier: float = 0.5       # bonus per metre of NEW best elevation this episode
    momentum: float = 0.02      # forward speed bonus, only paid on frontier steps
    wheelspin: float = 0.05     # penalty on excess slip
    backslide: float = 0.02     # penalty on backwards speed
    time: float = 0.005         # per-step cost
    stuck: float = 5.0
    flip: float = 10.0
    out_of_bounds: float = 5.0
    success: float = 100.0
    time_bonus: float = 20.0


@dataclass
class EnvConfig:
    control_hz: int = 20
    physics_hz: int = 120
    max_time: float = 40.0
    stuck_time: float = 8.0        # s without a new best elevation
    stuck_margin: float = 0.3      # m
    x_limit: float = 45.0
    z_back_limit: float = -10.0
    summit_z: float = SUMMIT_Z - 2.0   # finish line just before the flag, on the plateau
    flip_up: float = 0.1
    settle_time: float = 0.6
    randomize_start: bool = True
    start_x_range: float = 12.0
    start_yaw_range: float = 0.25
    start_z: float = 6.0


@dataclass
class PPOConfig:
    lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.003
    vf_coef: float = 0.5
    n_steps: int = 512
    batch_size: int = 128
    n_epochs: int = 8
    max_grad_norm: float = 0.5
    target_kl: float = 0.05
    hidden: tuple = (64, 64)
    total_timesteps: int = 800_000
    seed: int = 0
    value_warmup: int = 8        # first N updates train only the critic (the policy is frozen) so early advantages are not noise


def to_dict(obj) -> dict:
    d = asdict(obj)
    for k, v in d.items():
        if isinstance(v, tuple):
            d[k] = list(v)
    return d


def update_dataclass(obj, values: dict, allowed: set | None = None) -> dict:
    """Update fields in place from a dict; returns the changes actually applied."""
    applied = {}
    names = {f.name: f for f in fields(obj)}
    for k, v in values.items():
        if k not in names or (allowed is not None and k not in allowed):
            continue
        cur = getattr(obj, k)
        try:
            if isinstance(cur, bool):
                nv = bool(v)
            elif isinstance(cur, int):
                nv = int(v)
            elif isinstance(cur, float):
                nv = float(v)
            else:
                continue
        except (TypeError, ValueError):
            continue
        setattr(obj, k, nv)
        applied[k] = nv
    return applied
