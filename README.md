# Moreeb — Live Reinforcement Learning on Moreeb Hill

An AI-controlled off-road truck learns to climb a Moreeb-Hill-inspired dune (Tal Moreeb, Liwa, Abu Dhabi)
through trial and error. **Python runs the real physics + PPO training; the browser only renders what Python streams.**

---

## 🚦 CURRENT PHASE

| # | Phase | Status |
|---|-------|--------|
| 1 | 3D environment + initial physics | ✅ done (your visual check pending) |
| 2 | Python physics environment (Gymnasium) | ✅ done |
| 3 | Reinforcement learning (PPO) | ✅ done — summit reached in deterministic evals, but training is unstable afterwards (see below) |
| 4 | Live communication (FastAPI + WebSockets) | ✅ done (tested over a real WebSocket) |
| 5 | Frontend visualization | ✅ built, type-checked and smoke-tested over the real WebSocket — **your visual check pending** |
| 6 | Advanced features | ✅ corridor-speed physics + record-time reward, node-graph network viewer, recorded demo mode |
| 7 | Polish & deployment | ⏳ in progress: static demo done on the `demo` branch; Oracle VM backend deployment planned for `main` |

_This table is updated at the end of every phase._

---

## Current state (v3, 29/11/2026)

Physics (tuned like a Moreeb competition car): drive torque 1910 Nm per wheel, wheel-speed limit 139 rad/s, tyre grip x1.2.
Plain sand base friction 0.52 plus a firm "green corridor" (+0.32) so the corridor is the faster line.
Reward: climb + progress, a summit bonus of 100, and a time bonus of up to 60 that is full at a 14 s summit and zero at 40 s.
The policy sees 37 inputs, including the stuck timer, the episode timer and where the green line is.

Known result: in a recorded 800k-step run the agent reaches the summit in about 17.9-21.3 s, but it does **not** stay on the
green line (its runs end about 14 m to the side of it at the summit), so the corridor is not yet the clearly best route. Not fixed yet.

## Recorded demo mode (no backend) and deploying to Vercel

On load the app looks for the Python backend (`/api/health`). If it is there you get the live trainer; if it is not (a static
host such as Vercel, a stopped server, or `?demo` in the URL) it switches to a recording of a real training run instead. If the
backend disappears mid-session for 10 s it switches to the demo too. The demo is the live train mode, recorded:
the truck drives episode 1, 2, 3 ... in order and the HUD, charts, sand spray, episode list and Network tab update exactly as
they do live, because the recording is fed through the same message handler as the WebSocket (`frontend/src/demo.ts`).
Training stops once the truck has reached the summit a few times. Every episode keeps its full replay (Episodes tab, ▶).

- Deploy without a backend: import the repo in Vercel, set **Root Directory** to `frontend` (everything else comes from
  `frontend/vercel.json`), and deploy. Any static host works the same way: `cd frontend && npm run build`, serve `dist/`.
- Dev: open `http://localhost:5173/?demo` (the app also falls back to the demo automatically if the backend is unreachable).
- Static build: `cd frontend` then `npm run build:demo`, and host `dist/` anywhere (paths are relative).
- Make new data: run `colab/MOREeb_demo_training.ipynb` in Google Colab, or on your machine from `backend/`:
  `python record_demo.py --out demo_export --publish ../frontend/public/demo`. It runs the real `TrainingSession` unpaced and
  records every control step, the policy weights each time they change, and every episode / update / feedback / evaluation event.
  `--stop-after-summits N` (default 3), `--max-steps` (safety cap, default 600k) and `--seed` control when it stops.
- Files in `frontend/public/demo/`: `meta.json`, `events.json`, `frames.bin.gz` (column-major, delta-coded 16-bit frames),
  `weights.bin.gz` (float32 weights per policy version), `terrain.json`, `vehicle.json`, `preview.json`.
  The old `colab_train.py` exporter (sampled replays, nine snapshots) is superseded and its files are no longer read.
## Layout

```
Moreeb/
  backend/    Python: terrain, vehicle physics (Numba), Gymnasium env, PPO, FastAPI server
  frontend/   React + TypeScript + R3F dashboard
```

## Honesty rules (from the spec)

- No scripted climbing, no prerecorded "training", no invented metrics.
- Terrain heights + friction are generated **once, in Python**, and the frontend renders exactly those arrays.
- The truck, trail, charts, network activations, feedback text and replays all come from Python messages.
- Anything not implemented yet is labelled as such in the UI.

## Phase 1 — what was verified

- `pytest tests/test_physics.py`: **9/9 pass** (terrain gradient vs finite differences, Numba kernel == NumPy terrain,
  suspension settles, throttle accelerates, full throttle spins/digs more than moderate throttle, rolls back downhill
  when idle, long random driving stays finite, ~46k physics substeps/s on CPU).
- Frontend: `tsc --noEmit` clean, `vite build` succeeds, scene loads terrain + friction arrays from Python.
- Not verified by me: how the scene looks in a browser. Please open http://localhost:5173 and check it.

## Phase 2 — what was verified

`pytest tests` -> **18/18 pass**: Gymnasium `check_env`, seed determinism, observations finite and bounded,
climb-reward telescoping (oscillation cannot be farmed), frontier reward only on new best elevation,
stuck / out-of-bounds / flip / success termination, ~2,800 env steps/s on CPU (142x realtime).

Difficulty check (diagnostic only, not part of the product): constant-throttle driving reaches 6-30 m of the ~58 m
climb and never the summit, so reaching the top requires learning to steer toward firm sand and manage wheelspin.

## Phase 3 — what was verified

- `tests/test_ppo.py` 5/5: update changes weights with finite real losses, actions bounded, deterministic mode, checkpoint
  round-trip, evaluation never touches the policy, hyper-parameters hot-swap.
- PPO is my own PyTorch implementation (not Stable-Baselines3): needed to stream real per-update actor/critic losses,
  pause between env steps, hot-swap hyper-parameters and expose hidden activations. `Algorithm` in `ppo.py` is the
  interface a SAC implementation would fulfil. Actor/critic are separate 64x64 tanh MLPs, Gaussian policy.
- Note: the policy's initial output bias releases the brake and sets moderate throttle (an initialisation prior, not scripted
  driving). Everything else is learned.

### Headless run (`python train.py --steps 600000`, log: `backend/train_run1.log`)

Real results from that log, not estimates:

- Start: mean episode reward ~27, mean max elevation ~19 m, 0% success.
- Deterministic evaluations (19 in total): **first reached the summit at 40% success (~51.9 m mean max elevation), and hit
  100% success (all 5 episodes, mean max elevation 60.2 m) at ~460k steps.**
- **It did not stay there.** After ~460k steps the training success rate fell from ~47% to 3-13%, and later deterministic evals
  were 80%, 60%, 80%, 20%. So the policy learned to climb but is not stable at 600k steps. Likely causes (unverified, not yet
  investigated): entropy/learning-rate settings, or the reward balance now that summit rewards are frequent. The best checkpoint
  is kept as `checkpoints_cli/best.pt`; the end-of-run policy is `final.pt`.
- Training throughput during that run: ~370 env steps/s with PPO updates included.

## Phase 4 — what was verified

`tests/test_session.py` 4/4 over a real WebSocket: hello/config, live frames + episode + stats events, pause really halts the
env, **training keeps running after the browser disconnects**, reconnect receives the full history, reward-weight and
PPO hyper-parameter hot-swap, save, replay + ghost-path retrieval, deterministic evaluation streamed as `mode: eval`,
stop + reset training.

Protocol (JSON over `/ws`): server -> `hello, frame (25 Hz), stats (4 Hz), episode, update, feedback, status,
eval_result, checkpoints, config, paths, replay, notice, error`; client -> `{cmd: start|pause|resume|stop|reset_env|
reset_training|save|load|evaluate|set_speed|set_hparams|set_reward|get_paths|get_replay|list_checkpoints}`.
Simulation speed (1x/2x/5x/10x/max) only paces wall-clock playback; env steps, PPO updates and rendering are separate counters.
Network activations are attached to every frame except some frames at max speed; the UI keeps the last one it received.

## Phase 5 — what exists

Dashboard (all data from the Python session over `/ws`):

- **Layout**: one tabbed panel on each side. Left: Run / Stats / View (keys Q W E). Right: Charts / Network / Episodes / Tuning (keys 1-4). H hides or shows all panels.`n- **Scene**: live truck driven by streamed frames (interpolated between 25 Hz frames), current-episode trail, ghost paths
  for selected/compared episodes, summit flag, start line, traction (friction) overlay, four cameras.
- **Controls**: Start / Pause / Resume / Stop / Reset env / Save / Evaluate / Reset training (with confirmation), sim speed.
- **HUD**: status, steps, episode, reward, speed, slip, success rate, best elevation, env steps/s.
- **Charts tab**: reward, max elevation, success rate, evaluation history, slip/backslide, PPO losses, entropy, per-action
  policy std, KL + clip fraction, critic explained variance.
- **Network tab**: live actor and critic activations, action means, V(s), the observation vector grouped as Python defines it.
- **Episodes tab**: sortable table, replay of recorded states (play/pause/speed/scrub), ghost paths, A-vs-B comparison.
- **Eval & tuning tab**: rule-based feedback, evaluation table, checkpoints (load / evaluate), live PPO hyper-parameter and
  reward-weight sliders.

Verified so far: `tsc` clean, `vite build` succeeds, and a Python WebSocket client through the Vite proxy received `hello`
(arch 37→64→64→3, actions throttle/steering/brake), then frames, stats, episodes, updates and feedback while training at max speed
(~1,000-1,500 env steps/s).

**Not verified (I was told not to take screenshots):** how any of it looks or behaves in a real browser. Things most likely to
need a fix after a look: panel layout on small windows, the network canvas proportions, the replay scrubber, ghost-path height
offset.

Smoothness: default sim speed is 2x (10x and Max skip most frames, which looks jumpy; use them for training, not watching). Frames stream at up to ~32 fps and are interpolated 130 ms behind; measured gaps between frames: ~50 ms at 1x, ~33 ms at 2x (p95 35 ms). For the fastest UI run the production build at http://localhost:8000 (served by uvicorn after `npm run build`) rather than the Vite dev server. Trainer and server share one Python process, so a PPO update can still cause a brief hitch.

Theme: neutral greys/black/white UI; colour is used only in graphs and status indicators.

Not implemented (so not shown): dust particles, force arrows, SAC, spectator/sharing features.

## Run

```
cd backend
.venv\Scripts\python -m uvicorn server:app --port 8000
cd ..\frontend
npm run dev        # http://localhost:5173
```

Headless training only: `cd backend` then `.venv\Scripts\python train.py --steps 600000`.

---

## Restore note (28/11/2026) - historical, the numbers below are no longer current (see "Current state")

The hill, physics and training settings were **restored to the original first build** (commit `02517f8`): 60 m dune,
steepest section about 28 deg, summit flag at z = 192, 2600 Nm per-wheel drive torque, PPO defaults (lr 3e-4, 2048 steps).
The later edits (lower/easier hills, 42-degree ramp, grip x2.4, torque 8000, smoother-playback and truck-easing changes)
were not deleted. They are still in git history and under two tags:

- `backup-head-40db008` - the last commit before the restore
- `backup-uncommitted-edits` - the uncommitted 300 m hill attempt

To look at or bring back a piece of them: `git diff 02517f8 backup-head-40db008 -- <file>` or
`git checkout backup-head-40db008 -- <file>`. Checkpoints trained on the edited hill were moved to
`backend/checkpoints_edited_hill_backup/` because they do not match the restored physics.

## Visual fix: terrain edge / floating shadow (28/11/2026)

The playable hill used to end in a flat rectangular slab with dark side walls ("skirts") sitting in a smooth orange
desert. That showed up as a dark jagged line along the dune edge and a stray dark shadow blob on the slope.
`frontend/src/scene/Terrain.tsx` now builds **one continuous mesh**: the inner part is still the exact Python heightfield
(sample for sample, so physics and visuals match), and outside the playable rectangle a purely decorative 260 m flank
flows down to the desert floor. The decorative flank, far dunes and desert floor are not part of the physics.

