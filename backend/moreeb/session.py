"""Live training session: owns the env, PPO, history and a background training thread.

The thread keeps training whether or not any browser is connected. The server only reads `latest` and the
history, and pushes discrete events through `emit` (thread-safe, supplied by the server).
"""
from __future__ import annotations

import copy
import threading
import time
import traceback
import queue
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .analysis import FeedbackEngine
from .config import EnvConfig, PPOConfig, RewardWeights, VehicleConfig, to_dict, update_dataclass
from .env import MoreebEnv, OBS_DIM, OBS_LABELS, OBS_GROUPS
from .evaluation import (list_checkpoints, load_checkpoint, run_eval, save_checkpoint, summarize_eval)
from .networks import ActorCritic
from .ppo import PPO
from .terrain import Terrain

PATH_STRIDE = 6      # control steps between stored ghost-path points (3.3 Hz)
REPLAY_STRIDE = 2    # control steps between stored replay frames (10 Hz)
SPEEDS = (1, 2, 5, 10, 0)  # 0 == unthrottled ("max")


class TrainingSession:
    def __init__(self, ckpt_dir: Path, emit, autostart: bool = True):
        self.emit = emit
        # Optional recorder hook (backend/record_demo.py): called with (frame snapshot, step info, env) after every published step.
        self.on_frame = None
        self.dir = Path(ckpt_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(2)
        self.terrain = Terrain()
        self.vcfg, self.env_cfg, self.rw, self.ppo_cfg = VehicleConfig(), EnvConfig(), RewardWeights(), PPOConfig()
        self.env = MoreebEnv(self.env_cfg, self.vcfg, self.rw, self.terrain)
        self.eval_env = MoreebEnv(self.env_cfg, self.vcfg, self.rw, self.terrain)
        self.cmds: queue.Queue = queue.Queue()
        self.status = "idle"
        self.sim_speed = 2.0
        self.error: str | None = None
        self.latest: dict | None = None
        self.seq = 0
        self._shutdown = False
        self._build_training_state()
        self.thread = None
        if autostart:  # the demo recorder drives _train_step itself, on its own thread, with no pacing
            self.thread = threading.Thread(target=self._run, daemon=True, name="trainer")
            self.thread.start()

    # ------------------------------------------------------------------ state
    def _build_training_state(self):
        self.ppo = PPO(OBS_DIM, self.ppo_cfg)
        self.feedback = FeedbackEngine()
        self.total_steps = 0
        self.target_steps = self.ppo_cfg.total_timesteps
        self.episodes = 0
        self.updates = 0
        self.train_seconds = 0.0
        self._tick = None
        self.ep_log: list[dict] = []
        self.update_log: list[dict] = []
        self.eval_log: list[dict] = []
        self.feed_log: list[dict] = []
        self.paths: dict[int, np.ndarray] = {}
        self.replays: dict[int, np.ndarray] = {}
        self.best_reward = -1e9
        self.best_elev = 0.0
        self.best_time = None  # fastest summit time this run (s)
        self.best_recent = -1e9
        self.best_recent_ep = 0   # episode count when best.pt was last written
        self.rollbacks = 0
        self.recent = deque(maxlen=30)
        self.cur_path: list = []
        self.cur_replay: list = []
        self.cur_ep_id = 1
        self.obs, _ = self.env.reset(seed=self.ppo_cfg.seed)
        self._last_info = self.env.last_info
        self._pace_t0 = time.perf_counter()
        self._pace_sim = 0.0
        self._sps_window = deque(maxlen=40)
        self._save_ckpt("untrained", "untrained")

    # -------------------------------------------------------------- public API
    def command(self, msg: dict):
        self.cmds.put(msg)

    def shutdown(self):
        self._shutdown = True

    def hello(self) -> dict:
        eps = self.ep_log
        if len(eps) > 3000:
            old = eps[:-1500]
            step = max(1, len(old) // 1500)
            eps = old[::step] + eps[-1500:]
        return {
            "type": "hello", "status": self.status, "sim_speed": self.sim_speed,
            "config": self.config(), "episodes": eps, "updates": self.update_log[-1500:],
            "evals": self.eval_log, "feedback": self.feed_log[-60:], "checkpoints": self.checkpoints(),
            "stats": self.live_stats(), "error": self.error,
        }

    def config(self) -> dict:
        return {
            "env": to_dict(self.env_cfg), "vehicle": to_dict(self.vcfg), "reward": to_dict(self.rw),
            "ppo": to_dict(self.ppo_cfg), "arch": self.ppo.policy.arch(), "algorithm": self.ppo.name,
            "obs_labels": OBS_LABELS, "obs_groups": OBS_GROUPS, "speeds": list(SPEEDS),
        }

    def checkpoints(self) -> list[dict]:
        return list_checkpoints(self.dir)

    def live_stats(self) -> dict:
        i = self._last_info or {}
        rec = list(self.recent)
        sps = 0.0
        if len(self._sps_window) >= 2:
            (t0, s0), (t1, s1) = self._sps_window[0], self._sps_window[-1]
            sps = (s1 - s0) / max(1e-6, t1 - t0)
        mins = max(self.train_seconds / 60.0, 1e-9)
        return {
            "type": "stats", "status": self.status, "mode": (self.latest or {}).get("mode", "train"),
            "total_steps": self.total_steps, "target_steps": self.target_steps, "episodes": self.episodes,
            "updates": self.updates, "train_seconds": self.train_seconds,
            "env_steps_per_sec": sps, "sim_speed": self.sim_speed, "sim_realtime": sps / self.env_cfg.control_hz,
            "eps_per_min": self.episodes / mins if self.episodes else 0.0,
            "episode": self.cur_ep_id, "ep_reward": i.get("ep_reward", 0.0), "ep_steps": i.get("steps", 0),
            "ep_time": i.get("t", 0.0), "elev": i.get("elev", 0.0), "max_elev_now": i.get("max_elev", 0.0),
            "dist": i.get("dist_summit", 0.0), "speed": i.get("speed", 0.0), "slip": i.get("slip", 0.0),
            "best_reward": None if self.best_reward < -1e8 else self.best_reward, "best_elev": self.best_elev, "best_time": self.best_time,
            "recent_reward": float(np.mean([e["reward"] for e in rec])) if rec else None,
            "recent_max_elev": float(np.mean([e["max_elev"] for e in rec])) if rec else None,
            "success_rate": float(np.mean([e["success"] for e in rec])) if rec else None,
            "recent_n": len(rec),
            "policy_std": self.update_log[-1]["policy_std"] if self.update_log else None,
        }

    def get_paths(self, ids: list[int]) -> dict:
        return {"type": "paths", "paths": {str(i): np.round(self.paths[i], 1).tolist() for i in ids if i in self.paths}}

    def get_weights(self) -> dict:
        """Snapshot of every weight matrix (rounded) for the Network tab's node graph and learning view."""
        pol = self.ppo.policy

        def mats(body, out):
            return [np.round(l.weight.detach().cpu().numpy(), 4).tolist() for l in [*body, out]]

        return {"type": "weights", "updates": self.updates, "total_steps": self.total_steps,
                "actor": mats(pol.actor_body, pol.actor_out), "critic": mats(pol.critic_body, pol.critic_out)}

    def get_replay(self, ep: int) -> dict:
        r = self.replays.get(ep)
        if r is None:
            return {"type": "replay", "episode": ep, "frames": None,
                    "note": "Replay frames for this episode were not kept (only first, recent, best, successful and sampled episodes are stored)."}
        return {"type": "replay", "episode": ep, "stride_dt": REPLAY_STRIDE / self.env_cfg.control_hz,
                "frames": np.round(r, 3).tolist()}

    # --------------------------------------------------------------- internals
    def _set_status(self, s: str):
        if s != self.status:
            self.status = s
            self.emit({"type": "status", "status": s})

    def _save_ckpt(self, name: str, kind: str):
        rec = list(self.recent)
        meta = {"steps": self.total_steps, "episodes": self.episodes, "updates": self.updates, "kind": kind,
                "recent_reward": float(np.mean([e["reward"] for e in rec])) if rec else None,
                "recent_max_elev": float(np.mean([e["max_elev"] for e in rec])) if rec else None,
                "success_rate": float(np.mean([e["success"] for e in rec])) if rec else None}
        save_checkpoint(self.dir / f"{name}.pt", self.ppo, meta)

    def _prune_auto(self):
        autos = sorted(self.dir.glob("auto_*.pt"), key=lambda p: p.stat().st_mtime)
        for p in autos[:-6]:
            p.unlink(missing_ok=True)

    def _publish(self, mode: str, out: dict, info: dict, env: MoreebEnv, ep_id: int):
        snap = env.snapshot()
        snap.update(mode=mode, ep=ep_id,
                    act=np.asarray(out["action"], float), ctrl=np.array([env.thr, env.steer / env.veh.P.max_steer, env.brk]),
                    viz=out.get("acts"), vmean=out.get("mean"), vvalue=out.get("value"), obs=out.get("obs"))
        self.seq += 1
        snap["seq"] = self.seq
        self.latest = snap
        if self.on_frame is not None:
            self.on_frame(snap, info, env)

    # ---------------------------------------------------------------- main loop
    def _run(self):
        try:
            while not self._shutdown:
                self._drain()
                if self.status == "training":
                    self._train_step()
                else:
                    self._tick = None
                    time.sleep(0.02)
        except Exception:
            self.error = traceback.format_exc()
            self.status = "error"
            self.emit({"type": "status", "status": "error"})
            self.emit({"type": "error", "message": self.error})

    def _drain(self):
        while True:
            try:
                msg = self.cmds.get_nowait()
            except queue.Empty:
                return
            try:
                self._handle(msg)
            except Exception as e:  # a bad command must never kill training
                self.emit({"type": "error", "message": f"{msg.get('cmd')}: {e}"})

    def _handle(self, m: dict):
        c = m.get("cmd")
        if c == "start":
            if self.status == "completed":
                self.target_steps = self.total_steps + self.ppo_cfg.total_timesteps
            if self.status in ("idle", "stopped", "completed", "paused"):
                if self.status == "stopped":
                    self._restart_episode()
                self._pace_t0, self._pace_sim = time.perf_counter(), 0.0
                self._set_status("training")
        elif c == "pause" and self.status == "training":
            self._set_status("paused")
        elif c == "resume" and self.status == "paused":
            self._pace_t0, self._pace_sim = time.perf_counter(), 0.0
            self._set_status("training")
        elif c == "stop" and self.status in ("training", "paused"):
            self._set_status("stopped")
        elif c == "reset_env":
            self._restart_episode()
        elif c == "reset_training":
            self._set_status("idle")
            self.ppo_cfg = PPOConfig(**{**to_dict(self.ppo_cfg), "hidden": tuple(self.ppo_cfg.hidden)})
            self._build_training_state()
            self.emit(self.hello())
        elif c == "save":
            name = f"manual_{int(time.time())}"
            self._save_ckpt(name, "manual")
            self.emit({"type": "checkpoints", "checkpoints": self.checkpoints(), "saved": name})
        elif c == "load":
            self._load(m.get("name", ""))
        elif c == "evaluate":
            self._evaluate(m.get("checkpoint", "current"), int(m.get("episodes", 5)))
        elif c == "set_speed":
            sp = float(m.get("speed", 10))
            self.sim_speed = sp if sp in (1, 2, 5, 10) else 0.0
            self._pace_t0, self._pace_sim = time.perf_counter(), 0.0
            self.emit({"type": "speed", "sim_speed": self.sim_speed})
        elif c == "set_hparams":
            applied = self.ppo.set_hparams(m.get("values", {}))
            if "total_timesteps" in m.get("values", {}):
                applied.update(update_dataclass(self.ppo_cfg, {"total_timesteps": m["values"]["total_timesteps"]}))
                self.target_steps = max(self.total_steps + 1, int(m["values"]["total_timesteps"]))
            self.emit({"type": "config", "ppo": to_dict(self.ppo_cfg), "applied": applied})
        elif c == "set_reward":
            applied = update_dataclass(self.rw, m.get("values", {}))
            self.emit({"type": "config", "reward": to_dict(self.rw), "applied": applied})
        elif c == "get_paths":
            self.emit(self.get_paths([int(i) for i in m.get("ids", [])][:60]))
        elif c == "get_replay":
            self.emit(self.get_replay(int(m.get("episode", 0))))
        elif c == "list_checkpoints":
            self.emit({"type": "checkpoints", "checkpoints": self.checkpoints()})
        elif c == "get_weights":
            self.emit(self.get_weights())

    def _restart_episode(self):
        if self.ppo.buf["obs"]:
            self.ppo.end_episode(self.ppo.value(self.obs))
        self.obs, _ = self.env.reset()
        self._last_info = self.env.last_info
        self.cur_path, self.cur_replay = [], []
        self.cur_ep_id = self.episodes + 1

    def _load(self, name: str):
        p = self.dir / f"{name}.pt"
        if not p.exists():
            self.emit({"type": "error", "message": f"checkpoint '{name}' not found"})
            return
        ck = load_checkpoint(p)
        try:
            if ck["state"]["policy"]["actor_body.0.weight"].shape[1] != OBS_DIM:
                raise RuntimeError("observation size mismatch")
            self.ppo.load_state_dict(ck["state"])
        except (RuntimeError, KeyError):
            self.emit({"type": "error", "message": f"checkpoint '{name}' was trained with a different observation/network size and cannot be loaded. Retrain."})
            return
        self._restart_episode()
        self.emit({"type": "notice", "message": f"Loaded checkpoint '{name}' ({ck['meta'].get('steps', '?')} steps)."})

    def _pace(self, dt_sim: float):
        if self.sim_speed <= 0:
            return
        self._pace_sim += dt_sim
        target = self._pace_t0 + self._pace_sim / self.sim_speed
        while True:
            lag = target - time.perf_counter()
            if lag <= 0:
                break
            time.sleep(min(lag, 0.02))
            if not self.cmds.empty():
                break
        if time.perf_counter() - target > 1.0:  # fell far behind real time: do not try to catch up in a burst
            self._pace_t0, self._pace_sim = time.perf_counter(), 0.0

    # ----------------------------------------------------------------- training
    def _train_step(self):
        now = time.perf_counter()
        if self._tick is not None:
            self.train_seconds += now - self._tick
        self._tick = now
        env, ppo = self.env, self.ppo
        out = ppo.act(self.obs, with_acts=(self.sim_speed > 0 or self.total_steps % 8 == 0))
        out["obs"] = self.obs
        nobs, r, te, tr, info = env.step(out["action"])
        boot = ppo.value(nobs) if (tr and not te) else 0.0
        ppo.store(self.obs, out["raw"], out["logp"], out["value"], r, te or tr, boot)
        self.total_steps += 1
        self._last_info = info
        self._sps_window.append((now, self.total_steps))
        if env.steps % PATH_STRIDE == 1:
            self.cur_path.append(env.veh.p.copy())
        if env.steps % REPLAY_STRIDE == 0:
            s = env.veh.state_dict()
            self.cur_replay.append(np.concatenate([[env.t], s["p"], s["q"], s["wa"], [s["steer"]], s["comp"]]))
        self._publish("train", out, info, env, self.cur_ep_id)
        if self.sim_speed <= 0 and self.total_steps % 16 == 0:
            time.sleep(0.0005)  # at unthrottled speed, yield so frames stream smoothly
        if te or tr:
            self._finish_episode(info["episode"])
            nobs, _ = env.reset()
            self._last_info = env.last_info
        self.obs = nobs
        if ppo.ready():
            self._do_update()
        if self.total_steps >= self.target_steps and self.status == "training":
            self._set_status("completed")
            self._save_ckpt("final", "final")
            self.emit({"type": "checkpoints", "checkpoints": self.checkpoints()})
            return
        self._pace(self.env.dt_ctrl)

    def _finish_episode(self, s: dict):
        self.episodes += 1
        ep = self.episodes
        rec = {"id": ep, "step": self.total_steps, "wall": self.train_seconds, **s}
        self.ep_log.append(rec)
        self.recent.append(rec)
        self.paths[ep] = np.array(self.cur_path + [self.env.veh.p.copy()], np.float32)
        self.replays[ep] = np.array(self.cur_replay, np.float32)
        self.cur_path, self.cur_replay = [], []
        self.cur_ep_id = ep + 1
        self.best_reward = max(self.best_reward, s["reward"])
        self.best_elev = max(self.best_elev, s["max_elev"])
        if s["success"]:
            self.best_time = s["time"] if self.best_time is None else min(self.best_time, s["time"])
        if ep % 100 == 0:
            self._prune_replays()
        self.emit({"type": "episode", "episode": rec})
        for m in self.feedback.analyze(ep, s):
            self.feed_log.append(m)
            self.emit({"type": "feedback", **m})
        if len(self.recent) >= 20:
            mr = float(np.mean([e["reward"] for e in self.recent]))
            if mr > self.best_recent:
                self.best_recent = mr
                self.best_recent_ep = ep
                self._save_ckpt("best", "best")
            else:
                self._maybe_rollback(mr)

    def _maybe_rollback(self, mr: float):
        """Policy-collapse guard: recent reward far below the best -> restore best.pt and lower the learning rate."""
        c = self.ppo_cfg
        if not c.rollback or self.rollbacks >= c.rollback_max or len(self.recent) < self.recent.maxlen:
            return
        if self.episodes - self.best_recent_ep < c.rollback_patience:
            return
        if self.best_recent <= 0 or mr >= (1.0 - c.rollback_drop) * self.best_recent:
            return
        path = self.dir / "best.pt"
        if not path.exists():
            return
        try:
            ck = load_checkpoint(path)
            self.ppo.load_state_dict(ck["state"])
        except Exception:
            return
        self.ppo.updates = self.updates  # keep the update counter (and the charts built on it) moving forward
        self.ppo.lr_scale = max(0.125, self.ppo.lr_scale * c.rollback_lr_decay)
        self.rollbacks += 1
        self.recent.clear()
        self.best_recent_ep = self.episodes
        self.emit({"type": "notice", "message": (
            f"Performance collapsed (recent reward {mr:.0f} vs best {self.best_recent:.0f}). Restored the best checkpoint and "
            f"cut the learning rate to {self.ppo.current_lr():.1e} (rollback {self.rollbacks}/{c.rollback_max}).")})

    def _prune_replays(self):
        keep = set(range(1, 31)) | set(range(self.episodes - 150, self.episodes + 1))
        keep |= {e["id"] for e in sorted(self.ep_log, key=lambda e: -e["max_elev"])[:20]}
        keep |= {e["id"] for e in [x for x in self.ep_log if x["success"]][-100:]}
        keep |= set(range(25, self.episodes + 1, 25))
        for k in [k for k in self.replays if k not in keep]:
            del self.replays[k]

    def _do_update(self):
        t = time.perf_counter()
        self.ppo.progress = min(1.0, self.total_steps / max(1, self.target_steps))
        m = self.ppo.update(self.obs, False)
        self.updates = self.ppo.updates
        m.update(step=self.total_steps, episodes=self.episodes, wall=self.train_seconds)
        self.update_log.append(m)
        self.emit({"type": "update", "metrics": m})
        if self.updates % 10 == 0:
            self._save_ckpt(f"auto_{self.total_steps}", "auto")
            self._prune_auto()
            self.emit({"type": "checkpoints", "checkpoints": self.checkpoints()})
        self._tick = time.perf_counter()  # do not count update time twice
        self._pace_t0 += (time.perf_counter() - t) if self.sim_speed > 0 else 0.0

    # --------------------------------------------------------------- evaluation
    def _evaluate(self, which: str, n: int):
        prev = self.status
        if which in ("current", "", None):
            pol, label = copy.deepcopy(self.ppo.policy), "current"
        else:
            p = self.dir / f"{which}.pt"
            if not p.exists():
                self.emit({"type": "error", "message": f"checkpoint '{which}' not found"})
                return
            ck = load_checkpoint(p)
            pol = ActorCritic(OBS_DIM, 3, tuple(self.ppo_cfg.hidden))
            try:
                pol.load_state_dict(ck["state"]["policy"])
            except RuntimeError:
                self.emit({"type": "error", "message": f"checkpoint '{which}' was trained with a different observation/network size and cannot be evaluated."})
                return
            label = which
        pol.eval()
        self.status = "evaluating"
        self.emit({"type": "status", "status": "evaluating", "checkpoint": label})
        self.eval_env.rw = self.rw
        aborted = {"v": False}
        cur = {"ep": 0}
        pace = {"t0": time.perf_counter(), "sim": 0.0}

        def on_step(out, r, info, i):
            cur["ep"] = i
            self._publish("eval", out, info, self.eval_env, -(i + 1))
            if self.sim_speed > 0:
                pace["sim"] += self.eval_env.dt_ctrl
                tgt = pace["t0"] + pace["sim"] / self.sim_speed
                lag = tgt - time.perf_counter()
                if lag > 0:
                    time.sleep(lag)

        def should_abort():
            while True:
                try:
                    m = self.cmds.get_nowait()
                except queue.Empty:
                    return aborted["v"]
                if m.get("cmd") in ("stop", "reset_training"):
                    aborted["v"] = True
                    self.cmds.put(m)
                    return True
                if m.get("cmd") in ("set_speed", "set_hparams", "set_reward", "get_paths", "get_replay", "list_checkpoints", "get_weights"):
                    self._handle(m)

        res = run_eval(pol, self.eval_env, max(1, min(n, 20)), on_step, should_abort)
        summ = summarize_eval(res)
        summ.update(checkpoint=label, at_steps=self.total_steps, at_episode=self.episodes, aborted=aborted["v"])
        if res and not aborted["v"]:
            self.eval_log.append(summ)
            self.emit({"type": "eval_result", "result": summ})
        self.status = prev if prev in ("training", "paused", "idle", "stopped", "completed") else "idle"
        self._pace_t0, self._pace_sim = time.perf_counter(), 0.0
        self._tick = None
        self.emit({"type": "status", "status": self.status})
