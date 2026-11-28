"""Evaluation + checkpoint helpers shared by the CLI trainer and the live session."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

EVAL_STARTS = (0.0, -8.0, 8.0, -4.0, 4.0)


def run_eval(policy, env, n_episodes: int = 5, on_step=None, should_abort=None) -> list[dict]:
    """Deterministic episodes (policy mean, no exploration noise, fixed start positions). Never updates the policy."""
    results = []
    for i in range(n_episodes):
        obs, _ = env.reset(options={"randomize": False, "start_x": EVAL_STARTS[i % len(EVAL_STARTS)], "yaw": 0.0})
        info: dict = {}
        while True:
            if should_abort and should_abort():
                return results
            out = policy.act(obs, deterministic=True, with_acts=on_step is not None)
            out["obs"] = obs
            obs, r, te, tr, info = env.step(out["action"])
            if on_step:
                on_step(out, r, info, i)
            if te or tr:
                break
        results.append(info["episode"])
    return results


def summarize_eval(results: list[dict]) -> dict:
    if not results:
        return {"episodes": 0}
    return {
        "episodes": len(results),
        "success_rate": float(np.mean([r["success"] for r in results])),
        "mean_reward": float(np.mean([r["reward"] for r in results])),
        "mean_max_elev": float(np.mean([r["max_elev"] for r in results])),
        "best_max_elev": float(np.max([r["max_elev"] for r in results])),
        "mean_slip": float(np.mean([r["mean_slip"] for r in results])),
        "mean_time": float(np.mean([r["time"] for r in results])),
        "per_episode": [{k: r[k] for k in ("reason", "success", "max_elev", "reward", "time", "mean_slip", "final_dist")}
                        for r in results],
    }


def save_checkpoint(path: Path, algo, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"algo": algo.name, "state": algo.state_dict(), "meta": {**meta, "saved_at": time.time()},
                "cfg": algo.cfg.__dict__}, path)


def load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def list_checkpoints(directory: Path) -> list[dict]:
    out = []
    for p in sorted(directory.glob("*.pt")):
        try:
            m = load_checkpoint(p).get("meta", {})
        except Exception:
            continue
        out.append({"name": p.stem, **{k: m.get(k) for k in ("steps", "episodes", "updates", "recent_reward",
                                                              "recent_max_elev", "success_rate", "saved_at", "kind")}})
    return out
