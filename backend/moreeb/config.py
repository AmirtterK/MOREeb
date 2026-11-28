"""Central, serialisable configuration for the whole project."""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields


@dataclass
class VehicleConfig:
    # --- Toyota Hilux single cab (2008) pickup: geometry taken from the 3D model in public/models/hilux.glb ---
    # TUNED like a Moreeb competition car: more power + taller gearing, flotation tyres (grip x1.2) that resist digging in.
    # Stock Hilux values: drive_torque 1275, omega_free 111, dig_rate 0.5, sink_recover 0.25, sink_mu_loss 0.6, grip 1.0.
    # (older geometries: monster truck: mass 2200, wheel_radius 0.58, wheel_x 1.15, axles +1.5/-1.45;
    #  Land Cruiser 79 stand-in: mass 2300, wheel_radius 0.389, wheel_x 0.76, axles +1.45/-1.73)
    mass: float = 1800.0             # kerb mass, kg (Hilux 4x4 single cab diesel ~1.7-1.9 t)
    inertia: tuple = (4500.0, 4850.0, 1700.0)  # pitch(x), yaw(y), roll(z) about body axes
    wheel_radius: float = 0.363      # rolling radius of the modelled tyres, m
    wheel_inertia: float = 5.5
    wheel_x: float = 0.733           # half track width (track 1.466 m)
    axle_front: float = 1.316        # wheelbase 2.925 m, CoM 45% back from the front axle
    axle_rear: float = -1.609
    susp_len: float = 1.05           # mount -> ground distance at zero compression
    susp_travel: float = 0.55        # bump stop starts here
    susp_k: float = 23500.0
    susp_c: float = 3520.0
    bump_k: float = 196000.0
    drive_torque: float = 1910.0     # Nm per wheel (4WD): tuned V8-class engine (stock Hilux was 1275)
    omega_free: float = 139.0        # rad/s where drive torque tapers to zero (taller gearing, higher top speed; stock 111)
    brake_torque: float = 1570.0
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
    dig_rate: float = 0.25
    dig_threshold: float = 1.5       # m/s of slip speed before digging starts
    sink_recover: float = 0.5
    sink_recover_speed: float = 0.06
    sink_mu_loss: float = 0.3
    grip: float = 1.2                # grip multiplier on the sand friction: paddle / flotation tyres at low pressure (stock 1.0)


@dataclass
class RewardWeights:
    climb: float = 1.0          # potential-based shaping on (elevation + 0.15*progress)
    frontier: float = 0.5       # bonus per metre of NEW best elevation this episode
    momentum: float = 0.02      # forward speed bonus, only paid on frontier steps
    wheelspin: float = 0.05     # penalty on excess slip
    backslide: float = 0.02     # penalty on backwards speed
    time: float = 0.01          # per-step cost
    stuck: float = 5.0
    flip: float = 10.0
    out_of_bounds: float = 5.0
    success: float = 100.0
    time_bonus: float = 60.0    # extra reward for a fast summit: full at EnvConfig.target_time, zero at slow_time


@dataclass
class EnvConfig:
    control_hz: int = 20
    physics_hz: int = 120
    max_time: float = 50.0
    target_time: float = 14.0      # summit time that earns the full time bonus (a record-class run)
    slow_time: float = 40.0        # summit time that earns none of it
    stuck_time: float = 8.0        # s without a new best elevation
    stuck_margin: float = 0.3      # m
    x_limit: float = 45.0
    z_back_limit: float = -10.0
    summit_z: float = 190.0
    flip_up: float = 0.1
    settle_time: float = 0.6
    randomize_start: bool = True
    start_x_range: float = 12.0
    start_yaw_range: float = 0.25
    start_z: float = 6.0


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.003
    vf_coef: float = 0.5
    n_steps: int = 2048
    batch_size: int = 256
    n_epochs: int = 8
    max_grad_norm: float = 0.5
    target_kl: float = 0.05
    hidden: tuple = (64, 64)
    total_timesteps: int = 3_000_000
    seed: int = 0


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
