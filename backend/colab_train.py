"""SUPERSEDED by record_demo.py (kept for reference): the app no longer reads this exporter's output.

Old headless trainer + demo exporter (sampled replays + nine snapshots).

Trains PPO exactly like the live app does, and records everything the static "demo" needs so the Python backend
does not have to be deployed:

    python colab_train.py --steps 800000 --out demo_export

Output folder (also zipped as <out>.zip):
    meta.json          architecture, observation labels/groups, reward + PPO + env settings, run totals
    episodes.json      one summary per training episode (id, step, wall time, reward, success, time, ...)
    updates.json       PPO update metrics (losses, KL, entropy, ...) + mean |dW| per layer for the learning chart
    evals.json         periodic deterministic evaluations
    feedback.json      the coaching messages the app would have shown
    milestones.json    snapshots at fixed points of training: weights + deterministic replays (frames, the
                       observations the policy saw, and its actions) from three start positions
    train_replays.json a sample of stochastic training episodes (first ones, every 25th, every new fastest summit)
    final.pt           final checkpoint (loadable by the live app)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
import zipfile
from collections import deque
from pathlib import Path

import numpy as np
import torch

from moreeb.analysis import FeedbackEngine
from moreeb.config import EnvConfig, PPOConfig, RewardWeights
from moreeb.env import MoreebEnv, OBS_DIM, OBS_GROUPS, OBS_LABELS
from moreeb.evaluation import EVAL_STARTS, run_eval, save_checkpoint, summarize_eval
from moreeb.ppo import PPO

REPLAY_STRIDE = 2  # control steps between stored frames (10 Hz), same as the live app
MILESTONE_FRACS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
MILESTONE_STARTS = EVAL_STARTS[:3]  # x = 0, -8, 8
MAX_TRAIN_REPLAYS = 90


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    raise TypeError(type(o))


def dump(path: Path, obj) -> int:
    path.write_text(json.dumps(obj, default=_default, separators=(",", ":")), encoding="utf-8")
    return path.stat().st_size


def frame_of(env: MoreebEnv) -> np.ndarray:
    s = env.veh.state_dict()
    # same layout the live app streams for replays: [t, p(3), q(4), wheel angles(4), steer, suspension(4)]
    return np.concatenate([[env.t], s["p"], s["q"], s["wa"], [s["steer"]], s["comp"]])


def weights_of(policy) -> dict:
    mats = lambda body, out: [np.round(l.weight.detach().cpu().numpy(), 3).tolist() for l in [*body, out]]
    bias = lambda body, out: [np.round(l.bias.detach().cpu().numpy(), 3).tolist() for l in [*body, out]]
    return {"actor": mats(policy.actor_body, policy.actor_out), "critic": mats(policy.critic_body, policy.critic_out),
            "actor_b": bias(policy.actor_body, policy.actor_out), "critic_b": bias(policy.critic_body, policy.critic_out)}


def layer_snapshot(policy) -> dict:
    return {"actor": [l.weight.detach().clone() for l in (*policy.actor_body, policy.actor_out)],
            "critic": [l.weight.detach().clone() for l in (*policy.critic_body, policy.critic_out)]}


def record_run(policy, env: MoreebEnv, start_x: float) -> dict:
    """One deterministic episode, keeping frames, the observations the policy saw and the actions it chose."""
    obs, _ = env.reset(options={"randomize": False, "start_x": start_x, "yaw": 0.0})
    frames, observations, actions = [], [], []
    info: dict = {}
    while True:
        out = policy.act(obs, deterministic=True, with_acts=False)
        seen = obs
        obs, _, te, tr, info = env.step(out["action"])
        if env.steps % REPLAY_STRIDE == 0:
            frames.append(frame_of(env))
            observations.append(seen)
            actions.append(out["action"])
        if te or tr:
            break
    s = info["episode"]
    return {
        "start_x": start_x,
        "summary": {k: s[k] for k in ("reason", "success", "time", "reward", "max_elev", "max_progress", "mean_slip", "mean_speed", "final_x")},
        "stride_dt": REPLAY_STRIDE / env.cfg.control_hz,
        "frames": np.round(np.array(frames), 3),
        "obs": np.round(np.array(observations), 2),
        "actions": np.round(np.array(actions), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="demo_export")
    ap.add_argument("--n-steps", type=int, default=PPOConfig().n_steps)
    ap.add_argument("--eval-every", type=int, default=5, help="updates between deterministic evaluations")
    args = ap.parse_args()

    torch.set_num_threads(2)
    cfg = PPOConfig(seed=args.seed, n_steps=args.n_steps)
    env, eval_env, rec_env = MoreebEnv(), MoreebEnv(), MoreebEnv()
    ppo = PPO(OBS_DIM, cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    episodes_log, updates_log, evals_log, feedback_log, milestones = [], [], [], [], []
    train_replays: dict[str, dict] = {}
    fb = FeedbackEngine()
    recent: deque = deque(maxlen=30)

    thresholds = sorted({int(f * args.steps) for f in MILESTONE_FRACS})
    next_ms = 0

    def take_milestone(label: str, frac_steps: int):
        runs = [record_run(ppo.policy, rec_env, x) for x in MILESTONE_STARTS]
        ok = [r["summary"]["success"] for r in runs]
        best = min((r["summary"]["time"] for r in runs if r["summary"]["success"]), default=None)
        milestones.append({
            "label": label, "update": ppo.updates, "steps": steps, "episodes": episodes,
            "recent_success_rate": float(np.mean([e["success"] for e in recent])) if recent else None,
            "weights": weights_of(ppo.policy), "runs": runs,
        })
        print(f"   MILESTONE {label}: deterministic runs success {sum(ok)}/{len(ok)}"
              + (f", best summit {best:.1f}s" if best is not None else ""), flush=True)

    obs, _ = env.reset(seed=args.seed)
    steps, episodes = 0, 0
    best_time = 1e9
    cur_frames: list = []
    t0 = time.time()

    take_milestone("untrained", 0)  # the random network, before any learning
    next_ms = 1
    save_checkpoint(out / "untrained.pt", ppo, {"steps": 0, "kind": "untrained"})

    while steps < args.steps:
        for _ in range(cfg.n_steps):
            o = ppo.act(obs, with_acts=False)
            nobs, r, te, tr, info = env.step(o["action"])
            boot = ppo.value(nobs) if (tr and not te) else 0.0
            ppo.store(obs, o["raw"], o["logp"], o["value"], r, te or tr, boot)
            steps += 1
            if env.steps % REPLAY_STRIDE == 0:
                cur_frames.append(frame_of(env))
            if te or tr:
                s = info["episode"]
                episodes += 1
                recent.append(s)
                episodes_log.append({"id": episodes, "step": steps, "wall": time.time() - t0, **s})
                for m in fb.analyze(episodes, s):
                    feedback_log.append(m)
                keep = episodes <= 3 or episodes % 25 == 0
                if s["success"] and s["time"] < best_time:
                    best_time = s["time"]
                    keep = True
                if keep and len(train_replays) < MAX_TRAIN_REPLAYS:
                    train_replays[str(episodes)] = {"stride_dt": REPLAY_STRIDE / env.cfg.control_hz,
                                                    "frames": np.round(np.array(cur_frames), 3), "summary": s}
                cur_frames = []
                nobs, _ = env.reset()
            obs = nobs

        before = layer_snapshot(ppo.policy)
        ppo.progress = min(1.0, steps / args.steps)
        m = ppo.update(obs, False)
        after = layer_snapshot(ppo.policy)
        m["dw_actor"] = [float((a - b).abs().mean()) for a, b in zip(after["actor"], before["actor"])]
        m["dw_critic"] = [float((a - b).abs().mean()) for a, b in zip(after["critic"], before["critic"])]
        m["steps"], m["wall"] = steps, time.time() - t0
        updates_log.append(m)

        rr = np.mean([e["reward"] for e in recent]) if recent else 0.0
        me = np.mean([e["max_elev"] for e in recent]) if recent else 0.0
        sr = np.mean([e["success"] for e in recent]) if recent else 0.0
        print(f"upd {m['update']:3d} steps {steps:7d} eps {episodes:4d} | R {rr:7.1f} maxElev {me:5.1f} succ {sr:4.0%} "
              f"| kl {m['approx_kl']:.4f} | {steps / (time.time() - t0):5.0f} sps | {time.time() - t0:5.0f}s", flush=True)

        if m["update"] % args.eval_every == 0:
            ev = summarize_eval(run_eval(ppo.policy, eval_env, 5))
            ev.update(checkpoint="current", at_steps=steps, at_episode=episodes)
            evals_log.append(ev)
            print(f"   EVAL (deterministic): success {ev['success_rate']:.0%}  maxElev {ev['mean_max_elev']:.1f}  "
                  f"mean time {ev['mean_time']:.1f}s", flush=True)

        while next_ms < len(thresholds) and steps >= thresholds[next_ms] and thresholds[next_ms] < args.steps:
            take_milestone(f"{round(100 * thresholds[next_ms] / args.steps)}% of training", thresholds[next_ms])
            next_ms += 1

    take_milestone("final", args.steps)
    save_checkpoint(out / "final.pt", ppo, {"steps": steps, "episodes": episodes, "kind": "final"})

    meta = {
        "format": 1, "seed": args.seed, "total_steps": steps, "episodes": episodes, "updates": ppo.updates,
        "train_seconds": time.time() - t0, "best_summit_time": None if best_time > 1e8 else best_time,
        "arch": ppo.policy.arch(), "algorithm": "PPO",
        "obs_labels": list(OBS_LABELS), "obs_groups": [list(g) for g in OBS_GROUPS],
        "ppo": dataclasses.asdict(cfg), "reward": dataclasses.asdict(RewardWeights()), "env": dataclasses.asdict(EnvConfig()),
        "milestone_starts": list(MILESTONE_STARTS),
    }
    sizes = {name: dump(out / f"{name}.json", obj) for name, obj in (
        ("meta", meta), ("episodes", episodes_log), ("updates", updates_log), ("evals", evals_log),
        ("feedback", feedback_log), ("milestones", milestones), ("train_replays", train_replays))}
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            z.write(p, f"{out.name}/{p.name}")
    print("\nExported:", ", ".join(f"{k}.json {v / 1e6:.2f} MB" for k, v in sizes.items()))
    print(f"Zip: {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)  |  {steps} steps in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
