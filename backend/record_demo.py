"""Record a live training session, frame for frame, for the static demo (works anywhere, made for Google Colab).

This runs the REAL `TrainingSession` (the same object the live app uses: same environment, PPO, LR schedule,
rollback guard, feedback engine) with no pacing and no browser, and records everything the live UI would have
received: every control step of every episode (20 Hz, not sampled), the weights the policy had at each moment,
and every episode / update / feedback / notice / evaluation event. The browser then replays that stream through the
same message path as the live WebSocket, so the demo is the live train mode, recorded.

Training stops once the truck has reached the summit `--stop-after-summits` times (default 3: the first summit and
two more), or at `--max-steps` as a safety cap.

    python record_demo.py --out demo_export                          # Colab / anywhere
    python record_demo.py --out demo_export --publish ../frontend/public/demo   # also install it into the app

Output (also zipped as <out>.zip):
    meta.json         architecture, observation labels, settings, frame/weight layouts, run totals, stop reason
    events.json       the exact messages the live server would have emitted (episode, update, feedback, notice,
                      eval_result), each tagged with `at` = index of the frame it followed
    frames.bin.gz     every control step, column-major and delta-coded (layout in meta.i16 / meta.i32)
    weights.bin.gz    float32 policy weights for every moment the policy changed (meta.versions says from which frame)
    terrain.json, vehicle.json, preview.json   what the app normally fetches from /api
    final.pt, best.pt checkpoints (loadable by the live app)
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import struct
import types
import zipfile
from pathlib import Path
from time import perf_counter, sleep as _sleep, time as _time

import numpy as np
import torch

import moreeb.session as S
from moreeb.config import VehicleConfig, to_dict
from moreeb.env import OBS_DIM, OBS_GROUPS, OBS_LABELS
from moreeb.physics import Vehicle
from moreeb.session import TrainingSession

# Fixed-point layout of one frame. int16 value = round(x * scale). Precisions match what the live WebSocket stream sends (positions
# 1 cm instead of 1 mm so the whole hill fits in 16 bits; observations 0.001 instead of 0.01); values outside the range are
# clipped, never wrapped.
I16_FIELDS = [
    ("p", 3, 100), ("q", 4, 10000), ("v", 3, 100), ("om", 4, 10), ("comp", 4, 1000), ("slip", 4, 100),
    ("sink", 4, 100), ("mu", 4, 100), ("steer", 1, 1000), ("act", 3, 1000), ("ctrl", 3, 1000),
    ("elev", 1, 100), ("dist", 1, 10), ("speed", 1, 100), ("slip_mean", 1, 1000), ("obs", OBS_DIM, 1000),
]
I32_FIELDS = [("wa", 4, 1000), ("ep_reward", 1, 100)]  # wheel angles accumulate without bound; reward is not bounded either
NI = sum(n for _, n, _ in I16_FIELDS)
NF = sum(n for _, n, _ in I32_FIELDS)
assert (NI * 2) % 4 == 0


def clean(o):
    """JSON-safe: numpy -> python, NaN/inf -> null."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dump(path: Path, obj) -> int:
    path.write_text(json.dumps(clean(obj), separators=(",", ":")), encoding="utf-8")
    return path.stat().st_size


class Recorder:
    def __init__(self, sess: TrainingSession, stop_after_summits: int, max_steps: int, eval_every: int, eval_episodes: int):
        self.s = sess
        self.stop_after = stop_after_summits
        self.max_steps = max_steps
        self.eval_every = eval_every
        self.eval_episodes = eval_episodes
        self.cap = 1 << 16
        self.i16 = np.empty((self.cap, NI), np.int16)
        self.i32 = np.empty((self.cap, NF), np.int32)
        self.n = 0
        self.ep_start = 0
        self.events: list[dict] = []
        self.versions: list[dict] = []
        self.weights: list[np.ndarray] = []
        self.summits = 0
        self.stop_reason = ""
        self.check: list[dict] = []
        self.done = False
        self._snap_weights("init")
        sess.emit = self._emit
        sess.on_frame = self._on_frame
        # the policy changes at PPO updates and at rollbacks; remember the weights for every frame that follows
        upd = sess._do_update

        def do_update():
            upd()
            self._snap_weights("update")
            if self.eval_every > 0 and sess.updates % self.eval_every == 0:
                sess._evaluate("current", self.eval_episodes)

        sess._do_update = do_update
        rb = sess._maybe_rollback

        def maybe_rollback(mr):
            before = sess.rollbacks
            rb(mr)
            if sess.rollbacks != before:
                self._snap_weights("rollback")

        sess._maybe_rollback = maybe_rollback

    # ------------------------------------------------------------------ weights
    def _snap_weights(self, kind: str):
        pol = self.s.ppo.policy
        parts = []
        for body, out in ((pol.actor_body, pol.actor_out), (pol.critic_body, pol.critic_out)):
            for lyr in [*body, out]:
                parts.append(lyr.weight.detach().cpu().numpy().astype(np.float32).ravel())
                parts.append(lyr.bias.detach().cpu().numpy().astype(np.float32).ravel())
        self.weights.append(np.concatenate(parts))
        self.versions.append({"from": self.n, "update": self.s.updates, "kind": kind})

    # ------------------------------------------------------------------- frames
    def _grow(self):
        self.cap *= 2
        self.i16 = np.resize(self.i16, (self.cap, NI))
        self.i32 = np.resize(self.i32, (self.cap, NF))

    def _on_frame(self, snap: dict, info: dict, env):
        if snap["mode"] != "train":
            return
        if self.n >= self.cap:
            self._grow()
        i = self.n
        vals = {k: np.asarray(snap[k], np.float64).reshape(-1) for k in ("p", "q", "v", "om", "comp", "slip", "sink", "mu", "act", "ctrl", "obs")}
        vals["steer"] = np.array([snap["steer"]])
        vals["elev"] = np.array([snap["elev"]])
        vals["dist"] = np.array([snap["dist"]])
        vals["speed"] = np.array([snap["speed"]])
        vals["slip_mean"] = np.array([snap["slip_mean"]])
        row = np.concatenate([vals[name] * scale for name, _, scale in I16_FIELDS])
        self.i16[i] = np.clip(np.rint(row), -32768, 32767).astype(np.int16)
        wide = np.concatenate([np.asarray(snap["wa"], np.float64).reshape(-1), [info["ep_reward"]]]) * 1000.0
        self.i32[i] = np.clip(np.rint(wide), -2**31, 2**31 - 1).astype(np.int32)
        if i % 4000 == 17:  # a few ground-truth policy outputs so the browser's forward pass can be verified against PyTorch
            self.check.append({"frame": i, "mean": np.asarray(snap["vmean"]).tolist(), "value": float(snap["vvalue"])})
        self.n += 1

    # ------------------------------------------------------------------- events
    def _emit(self, msg: dict):
        t = msg.get("type")
        if t == "episode":
            rec = dict(msg["episode"])
            rec["f0"], rec["fn"] = self.ep_start, self.n - self.ep_start
            self.ep_start = self.n
            self.events.append({"at": self.n - 1, "type": "episode", "episode": rec})
            if rec["success"]:
                self.summits += 1
                print(f"   *** episode {rec['id']} reached the summit in {rec['time']:.1f}s ({self.summits}/{self.stop_after})", flush=True)
                if self.summits >= self.stop_after:
                    self.done = True
                    self.stop_reason = f"reached the summit {self.summits} times (episode {rec['id']})"
            elif rec["id"] % 20 == 0:
                print(f"   ep {rec['id']:4d} step {rec['step']:7d} maxElev {rec['max_elev']:5.1f}m {rec['reason']}", flush=True)
        elif t in ("update", "feedback", "notice", "eval_result"):
            self.events.append({"at": self.n - 1, **msg})
            if t == "update":
                m = msg["metrics"]
                rec = list(self.s.recent)
                sr = np.mean([e["success"] for e in rec]) if rec else 0.0
                me = np.mean([e["max_elev"] for e in rec]) if rec else 0.0
                print(f"upd {m['update']:3d} steps {m['step']:7d} eps {m['episodes']:4d} | maxElev {me:5.1f} succ {sr:4.0%} | kl {m['approx_kl']:.4f}", flush=True)
            elif t == "notice":
                print("   NOTICE:", msg["message"], flush=True)
            elif t == "eval_result":
                r = msg["result"]
                print(f"   EVAL (deterministic): success {r['success_rate']:.0%} maxElev {r['mean_max_elev']:.1f}", flush=True)

    # --------------------------------------------------------------------- run
    def run(self):
        s = self.s
        s.sim_speed = 0.0  # unthrottled
        s.status = "training"
        t0 = perf_counter()
        while not self.done and s.total_steps < self.max_steps:
            s._train_step()
        if not self.done:
            self.stop_reason = f"safety cap of {self.max_steps} steps reached before {self.stop_after} summits"
        self.seconds = perf_counter() - t0
        return self.seconds


def delta_columns(a: np.ndarray) -> np.ndarray:
    """(N, K) integer rows -> (K, N) columns, each stored as differences from the previous frame (modular, so lossless).
    Smooth signals become runs of tiny numbers, which is what makes the gzip below small."""
    d = a.copy()
    d[1:] = a[1:] - a[:-1]
    return np.ascontiguousarray(d.T)


def write_binary(out: Path, rec: Recorder):
    n = rec.n
    header = struct.pack("<4I", n, NI, NF, 0)
    with gzip.open(out / "frames.bin.gz", "wb", compresslevel=9) as f:
        f.write(header)
        f.write(delta_columns(rec.i16[:n]).astype("<i2").tobytes())
        f.write(delta_columns(rec.i32[:n]).astype("<i4").tobytes())
    w = np.stack(rec.weights).astype("<f4")
    with gzip.open(out / "weights.bin.gz", "wb", compresslevel=9) as f:
        f.write(struct.pack("<2I", w.shape[0], w.shape[1]))
        f.write(w.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="demo_export")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stop-after-summits", type=int, default=3, help="stop once the truck has reached the top this many times")
    ap.add_argument("--max-steps", type=int, default=600_000, help="safety cap")
    ap.add_argument("--eval-every", type=int, default=5, help="PPO updates between deterministic evaluations (0 = none)")
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--publish", default="", help="also copy the result into this folder (e.g. ../frontend/public/demo)")
    args = ap.parse_args()

    # no pacing sleeps in the session loop (on Windows even sleep(0.0005) costs ~15 ms)
    S.time = types.SimpleNamespace(perf_counter=perf_counter, sleep=lambda *_: None, time=_time)

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    sess = TrainingSession(out / "_session", lambda m: None, autostart=False)
    sess.ppo_cfg.seed = args.seed
    sess._build_training_state()  # rebuild with the chosen seed (same defaults as the live app otherwise)
    rec = Recorder(sess, args.stop_after_summits, args.max_steps, args.eval_every, args.eval_episodes)
    print(f"Recording the live training session (seed {args.seed}); stopping after {args.stop_after_summits} summit(s) or {args.max_steps} steps.", flush=True)
    secs = rec.run()
    sess._save_ckpt("final", "final")

    n = rec.n
    wins = [e["episode"]["time"] for e in rec.events if e["type"] == "episode" and e["episode"]["success"]]
    meta = {
        "format": 2, "seed": args.seed, "control_hz": sess.env_cfg.control_hz, "dt": 1.0 / sess.env_cfg.control_hz,
        "frames": n, "total_steps": sess.total_steps, "episodes": sess.episodes, "updates": sess.updates,
        "summits": rec.summits, "best_summit_time": min(wins) if wins else None, "stop_reason": rec.stop_reason,
        "record_seconds": secs, "rollbacks": sess.rollbacks,
        "arch": sess.ppo.policy.arch(), "algorithm": "PPO", "obs_labels": list(OBS_LABELS),
        "obs_groups": [list(g) for g in OBS_GROUPS], "speeds": [1, 2, 5, 10, 0],
        "ppo": to_dict(sess.ppo_cfg), "reward": to_dict(sess.rw), "env": to_dict(sess.env_cfg),
        "i16": [{"name": k, "n": c, "scale": sc} for k, c, sc in I16_FIELDS],
        "i32": [{"name": k, "n": c, "scale": sc} for k, c, sc in I32_FIELDS],
        "versions": rec.versions,
        "weights": {"actor": sess.ppo.policy.arch()["actor"], "critic": sess.ppo.policy.arch()["critic"]},
        "check": rec.check,
    }
    sizes = {"meta": dump(out / "meta.json", meta), "events": dump(out / "events.json", rec.events)}
    write_binary(out, rec)
    terrain = sess.terrain
    sizes["terrain"] = dump(out / "terrain.json", terrain.grid(1.5))
    sizes["vehicle"] = dump(out / "vehicle.json", {**to_dict(VehicleConfig()), "wheels": ["FL", "FR", "RL", "RR"]})
    veh = Vehicle(terrain)
    veh.reset(0.0, 6.0, 0.0)
    veh.step_n(120, 1 / 120, 0.0, 0.0, 1.0)
    sizes["preview"] = dump(out / "preview.json", veh.state_dict())
    for name in ("final.pt", "best.pt"):
        if (sess.dir / name).exists():
            shutil.copy(sess.dir / name, out / name)
    shutil.rmtree(sess.dir, ignore_errors=True)

    print("\nStopped:", rec.stop_reason)
    print(f"{sess.total_steps} steps = {n} frames, {sess.episodes} episodes, {sess.updates} updates, {len(rec.versions)} weight versions, "
          f"{len(rec.check)} verification samples, recorded in {secs:.0f}s")
    for p in sorted(out.iterdir()):
        print(f"  {p.name:18s} {p.stat().st_size / 1e6:7.2f} MB")

    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            z.write(p, f"{out.name}/{p.name}")
    print(f"Zip: {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")

    if args.publish:
        dst = Path(args.publish)
        dst.mkdir(parents=True, exist_ok=True)
        for old in ("episodes.json", "updates.json", "evals.json", "feedback.json", "milestones.json", "train_replays.json"):
            (dst / old).unlink(missing_ok=True)  # the old sampled-replay format
        for name in ("meta.json", "events.json", "frames.bin.gz", "weights.bin.gz", "terrain.json", "vehicle.json", "preview.json"):
            shutil.copy(out / name, dst / name)
        print("Installed into", dst)


if __name__ == "__main__":
    main()
