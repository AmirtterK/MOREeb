"""PPO (clipped surrogate objective, GAE) implemented directly in PyTorch.

Written from scratch (rather than wrapping Stable-Baselines3) so the live session can stream every real actor / critic
loss, pause between environment steps, hot-swap hyper-parameters and reward weights, and expose hidden activations.
`Algorithm` is the small interface a future SAC implementation would also fulfil.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np
import torch

from .config import PPOConfig, update_dataclass
from .networks import ActorCritic


class Algorithm(ABC):
    name = "base"

    @abstractmethod
    def act(self, obs, deterministic: bool = False) -> dict: ...

    @abstractmethod
    def store(self, **transition) -> None: ...

    @abstractmethod
    def ready(self) -> bool: ...

    @abstractmethod
    def update(self, last_obs, last_done: bool) -> dict: ...

    @abstractmethod
    def state_dict(self) -> dict: ...

    @abstractmethod
    def load_state_dict(self, state: dict) -> None: ...


class RunningMeanStd:
    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x: np.ndarray):
        bm, bv, bc = float(np.mean(x)), float(np.var(x)), len(x)
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot


class PPO(Algorithm):
    name = "PPO"

    def __init__(self, obs_dim: int, cfg: PPOConfig | None = None, act_dim: int = 3):
        self.cfg = cfg or PPOConfig()
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        self.policy = ActorCritic(obs_dim, act_dim, self.cfg.hidden)
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr, eps=1e-5)
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.ret_rms = RunningMeanStd()
        self._run_ret = 0.0
        self.updates = 0
        self.progress = 0.0   # fraction of total training done; set by the trainer, drives the LR schedule
        self.lr_scale = 1.0   # extra multiplier, lowered by the trainer after a rollback
        self._reset_buffer()

    def current_lr(self) -> float:
        c = self.cfg
        frac = max(c.lr_min_frac, 1.0 - min(1.0, max(0.0, self.progress))) if c.anneal_lr else 1.0
        return c.lr * frac * self.lr_scale

    # ------------------------------------------------------------------ rollout
    def _reset_buffer(self):
        self.buf = {k: [] for k in ("obs", "raw", "logp", "val", "rew", "done", "raw_rew")}

    def act(self, obs, deterministic: bool = False, with_acts: bool = True) -> dict:
        return self.policy.act(obs, deterministic, with_acts)

    def value(self, obs) -> float:
        with torch.no_grad():
            return float(self.policy.value(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)))

    def store(self, obs, raw, logp, value, reward, done, truncated_bootstrap: float = 0.0):
        """`truncated_bootstrap` = V(final_obs) when the episode was cut by the time limit (not a true terminal)."""
        g = self.cfg.gamma
        self._run_ret = self._run_ret * g + reward
        self.ret_rms.update(np.array([self._run_ret]))
        if done:
            self._run_ret = 0.0
        # The critic works in scaled-reward units, so its bootstrap value is added AFTER the reward is scaled.
        scaled = float(np.clip(reward / np.sqrt(self.ret_rms.var + 1e-8), -10.0, 10.0)) + g * truncated_bootstrap
        b = self.buf
        b["obs"].append(np.asarray(obs, np.float32)); b["raw"].append(np.asarray(raw, np.float32))
        b["logp"].append(logp); b["val"].append(value); b["rew"].append(scaled)
        b["done"].append(float(done)); b["raw_rew"].append(reward)

    def ready(self) -> bool:
        return len(self.buf["obs"]) >= self.cfg.n_steps

    def end_episode(self, bootstrap_value: float):
        """Cut the current episode early (manual env reset): bootstrap from V(s) instead of treating it as terminal."""
        if not self.buf["obs"]:
            return
        # bootstrap_value is the critic's output, already in scaled-reward units (no further division)
        self.buf["rew"][-1] += float(self.cfg.gamma * bootstrap_value)
        self.buf["done"][-1] = 1.0
        self._run_ret = 0.0

    # ------------------------------------------------------------------- update
    def update(self, last_obs, last_done: bool) -> dict:
        c = self.cfg
        t0 = time.perf_counter()
        n = len(self.buf["obs"])
        obs = torch.as_tensor(np.array(self.buf["obs"]))
        raw = torch.as_tensor(np.array(self.buf["raw"]))
        old_logp = torch.as_tensor(np.array(self.buf["logp"]), dtype=torch.float32)
        values = np.array(self.buf["val"], np.float32)
        rews = np.array(self.buf["rew"], np.float32)
        dones = np.array(self.buf["done"], np.float32)
        last_v = 0.0 if last_done else self.value(last_obs)
        adv = np.zeros(n, np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            nv = last_v if t == n - 1 else values[t + 1]
            nonterm = 1.0 - dones[t]
            delta = rews[t] + c.gamma * nv * nonterm - values[t]
            gae = delta + c.gamma * c.gae_lambda * nonterm * gae
            adv[t] = gae
        ret = torch.as_tensor(adv + values)
        adv_t = torch.as_tensor(adv)

        lr = self.current_lr()
        for g in self.opt.param_groups:
            g["lr"] = lr
        pg_l, v_l, ent_l, kl_l, cf_l = [], [], [], [], []
        epochs_run = 0
        stop = False
        for _ in range(c.n_epochs):
            perm = torch.randperm(n)
            for s in range(0, n, c.batch_size):
                idx = perm[s:s + c.batch_size]
                if len(idx) < 2:
                    continue
                logp, ent, v = self.policy.evaluate(obs[idx], raw[idx])
                a = adv_t[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = (logp - old_logp[idx]).exp()
                pg = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                vl = 0.5 * (ret[idx] - v).pow(2).mean()
                ent_m = ent.mean()
                loss = pg + c.vf_coef * vl - c.ent_coef * ent_m
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - (ratio.log())).mean().item()
                    cf = ((ratio - 1).abs() > c.clip).float().mean().item()
                pg_l.append(pg.item()); v_l.append(vl.item()); ent_l.append(ent_m.item())
                kl_l.append(kl); cf_l.append(cf)
                if kl > 1.5 * c.target_kl:
                    stop = True
                    break
            epochs_run += 1
            if stop:
                break
        var_y = float(np.var(ret.numpy()))
        ev = float("nan") if var_y < 1e-9 else float(1 - np.var(ret.numpy() - values) / var_y)
        self.updates += 1
        self._reset_buffer()
        return {
            "update": self.updates,
            "actor_loss": float(np.mean(pg_l)), "critic_loss": float(np.mean(v_l)),
            "entropy": float(np.mean(ent_l)), "approx_kl": float(np.mean(kl_l)),
            "clip_fraction": float(np.mean(cf_l)), "explained_variance": ev,
            "policy_std": [float(x) for x in self.policy.log_std.exp().detach().numpy()],
            "lr": lr, "epochs_run": epochs_run, "update_seconds": time.perf_counter() - t0,
            "batch": n,
        }

    # -------------------------------------------------------------- misc / io
    def set_hparams(self, values: dict) -> dict:
        allowed = {"lr", "gamma", "gae_lambda", "clip", "ent_coef", "vf_coef", "n_steps", "batch_size",
                   "n_epochs", "max_grad_norm", "target_kl", "anneal_lr", "lr_min_frac", "rollback", "rollback_drop",
                   "rollback_patience", "rollback_max", "rollback_lr_decay"}
        return update_dataclass(self.cfg, values, allowed)

    def state_dict(self) -> dict:
        return {"policy": self.policy.state_dict(), "opt": self.opt.state_dict(),
                "ret_rms": (self.ret_rms.mean, self.ret_rms.var, self.ret_rms.count), "updates": self.updates}

    def load_state_dict(self, st: dict) -> None:
        self.policy.load_state_dict(st["policy"])
        if "opt" in st:
            self.opt.load_state_dict(st["opt"])
        if "ret_rms" in st:
            self.ret_rms.mean, self.ret_rms.var, self.ret_rms.count = st["ret_rms"]
        self.updates = st.get("updates", 0)
        self._reset_buffer()
        self._run_ret = 0.0
