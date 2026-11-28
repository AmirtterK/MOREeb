"""Phase 2 verification: Gymnasium API compliance, determinism, reward integrity, termination rules."""
import time

import numpy as np
from gymnasium.utils.env_checker import check_env

from moreeb.env import MoreebEnv, OBS_DIM, OBS_LABELS


def make():
    return MoreebEnv()


def test_gymnasium_api():
    env = make()
    check_env(env, skip_render_check=True)
    assert env.observation_space.shape == (OBS_DIM,) == (len(OBS_LABELS),)
    assert env.action_space.shape == (3,)


def test_deterministic_with_seed():
    def roll(seed):
        env = make()
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(5)
        tot = 0.0
        for _ in range(80):
            obs, r, te, tr, _ = env.step(rng.uniform(env.action_space.low, env.action_space.high))
            tot += r
            if te or tr:
                break
        return obs, tot
    o1, r1 = roll(3)
    o2, r2 = roll(3)
    assert np.allclose(o1, o2) and abs(r1 - r2) < 1e-9


def test_observation_finite_and_bounded():
    env = make()
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(300):
        o, r, te, tr, _ = env.step(rng.uniform(env.action_space.low, env.action_space.high))
        assert np.all(np.isfinite(o)) and np.all(np.abs(o) <= 5.0) and np.isfinite(r)
        if te or tr:
            env.reset()


def test_climb_reward_telescopes_so_oscillation_cannot_be_farmed():
    """Sum of the climb term must equal w_climb * (Phi_end - Phi_start), however the truck wiggles."""
    env = make()
    env.reset(seed=1, options={"randomize": False})
    total_climb = 0.0
    for i in range(240):
        a = [1.0, 0.0, 0.0] if (i // 20) % 2 == 0 else [0.0, 0.0, 0.0]  # pulse throttle: roll forward/back
        _, _, te, tr, info = env.step(a)
        total_climb += info["reward_components"]["climb"]
        if te or tr:
            break
    phi_end = (env.veh.p[1] - env.y0) + 0.15 * (env.veh.p[2] - env.z0)
    assert abs(total_climb - env.rw.climb * phi_end) < 1e-6


def test_frontier_pays_only_for_new_best_elevation():
    env = make()
    env.reset(seed=2, options={"randomize": False})
    best = 0.0
    for i in range(200):
        _, _, te, tr, info = env.step([1.0 if i < 100 else 0.0, 0.0, 0.0])
        fr = info["reward_components"]["frontier"]
        if fr > 0:
            assert info["max_elev"] > best - 1e-9
            best = info["max_elev"]
        if te or tr:
            break


def test_stuck_termination_and_summary():
    env = make()
    env.reset(seed=0, options={"randomize": False})
    info = {}
    for _ in range(int(env.cfg.max_time * env.cfg.control_hz)):
        _, _, te, tr, info = env.step([0.0, 0.0, 1.0])  # park on the brakes
        if te or tr:
            break
    ep = info["episode"]
    print("idle episode:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ep.items()})
    assert ep["reason"] == "stuck" and not ep["success"]
    assert abs(ep["time"] - (env.cfg.stuck_time + env.dt_ctrl)) < 1.0


def test_out_of_bounds_and_flip_rules():
    env = make()
    env.reset(seed=0, options={"randomize": False})
    env.veh.p[0] = 50.0
    _, _, te, _, info = env.step([0, 0, 0])
    assert te and info["episode"]["reason"] == "out_of_bounds"
    env.reset(seed=0, options={"randomize": False})
    env.veh.q[:] = [0.0, 1.0, 0.0, 0.0]  # rotated 180 degrees about x -> upside down
    _, r, te, _, info = env.step([0, 0, 0])
    assert te and info["episode"]["reason"] == "flipped" and r < -5


def test_success_rule():
    env = make()
    env.reset(seed=0, options={"randomize": False})
    env.veh.reset(0.0, env.cfg.summit_z + 1.0, 0.0)  # placed properly on the ground at the summit
    _, r, te, _, info = env.step([0, 0, 0])
    assert te and info["episode"]["success"] and r > 50


def test_env_throughput():
    env = make()
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    n = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 2.0:
        _, _, te, tr, _ = env.step(rng.uniform(env.action_space.low, env.action_space.high))
        n += 1
        if te or tr:
            env.reset()
    sps = n / 2.0
    print(f"{sps:.0f} env steps/s ({sps / env.cfg.control_hz:.0f}x realtime)")
    assert sps > 500

def test_corridor_input_points_at_green_line():
    import math
    env = make()
    env.reset(seed=0, options={"randomize": False})
    xc = 15.0 * math.sin(env.veh.p[2] / 36.0 + 0.6)
    o = env._obs()
    assert abs(o[35] - (xc - env.veh.p[0]) / 15.0) < 1e-5
    env.veh.p[0] = xc  # on the line: no sideways offset to it
    assert abs(env._obs()[35]) < 1e-5
