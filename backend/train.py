"""Headless PPO training (no UI). Useful for verifying that the agent really learns.

    python train.py --steps 300000
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from moreeb.config import PPOConfig
from moreeb.env import MoreebEnv, OBS_DIM
from moreeb.evaluation import run_eval, summarize_eval, save_checkpoint
from moreeb.ppo import PPO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10, help="updates between deterministic evaluations")
    ap.add_argument("--out", default="checkpoints_cli")
    ap.add_argument("--n-steps", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(2)
    cfg = PPOConfig(seed=args.seed, n_steps=args.n_steps, lr=args.lr, batch_size=args.batch, n_epochs=args.epochs, value_warmup=args.warmup)
    env, eval_env = MoreebEnv(), MoreebEnv()
    ppo = PPO(OBS_DIM, cfg)
    out = Path(args.out)
    save_checkpoint(out / "untrained.pt", ppo, {"steps": 0, "kind": "untrained"})
    obs, _ = env.reset(seed=args.seed)
    steps, episodes = 0, 0
    recent = deque(maxlen=30)
    t0 = time.time()
    best = -1e9
    solved_at = 0
    while steps < args.steps:
        for _ in range(cfg.n_steps):
            o = ppo.act(obs, with_acts=False)
            nobs, r, te, tr, info = env.step(o["action"])
            boot = ppo.value(nobs) if (tr and not te) else 0.0
            ppo.store(obs, o["raw"], o["logp"], o["value"], r, te or tr, boot)
            steps += 1
            if te or tr:
                recent.append(info["episode"])
                episodes += 1
                nobs, _ = env.reset()
            obs = nobs
        m = ppo.update(obs, False)
        rr = np.mean([e["reward"] for e in recent]); me = np.mean([e["max_elev"] for e in recent])
        sr = np.mean([e["success"] for e in recent])
        sr10 = np.mean([e["success"] for e in list(recent)[-10:]]) if len(recent) >= 10 else 0.0
        if sr10 >= 0.9 and not solved_at:
            solved_at = steps
            print(f"*** SOLVED (>=90% of last 10 episodes) at {steps} steps", flush=True)
        print(f"upd {m['update']:3d} steps {steps:7d} eps {episodes:4d} | R {rr:7.1f} maxElev {me:5.1f} succ {sr:4.0%} | "
              f"actor {m['actor_loss']:+.3f} critic {m['critic_loss']:.3f} ent {m['entropy']:+.2f} kl {m['approx_kl']:.4f} "
              f"| {steps / (time.time() - t0):5.0f} sps", flush=True)
        if rr > best and len(recent) >= 10:
            best = rr
            save_checkpoint(out / "best.pt", ppo, {"steps": steps, "episodes": episodes, "kind": "best"})
        if m["update"] % args.eval_every == 0:
            ev = summarize_eval(run_eval(ppo.policy, eval_env, 5))
            print(f"   EVAL (deterministic): success {ev['success_rate']:.0%}  maxElev {ev['mean_max_elev']:.1f} "
                  f"(best {ev['best_max_elev']:.1f})  reward {ev['mean_reward']:.1f}", flush=True)
    save_checkpoint(out / "final.pt", ppo, {"steps": steps, "episodes": episodes, "kind": "final"})


if __name__ == "__main__":
    main()
