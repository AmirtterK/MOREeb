# Moreeb - Live Reinforcement Learning on Moreeb Hill

An AI-controlled off-road truck learns to climb a Moreeb-Hill-inspired dune (Tal Moreeb, Liwa, Abu Dhabi) through trial and error,
and you watch it learn in real time. **Python runs the real physics and PPO training; the browser only renders what Python streams.**

## What it does

- **Learns live.** A PPO agent (own PyTorch implementation) drives a simulated truck over soft sand. Nothing is scripted or prerecorded in live mode.
- **Shows everything.** The 3D scene, HUD, charts, the neural network's activations and the rule-based feedback all come from messages sent by the Python trainer.
- **Works without a backend.** If no Python server is reachable, the app plays a recording of a real training run that looks and behaves like live mode.

## Features

- **3D scene** (React Three Fiber): the exact Python heightfield, the truck interpolated between streamed frames, trail, ghost paths, summit flag, a traction overlay, sand spray and four cameras.
- **Run controls:** Start / Pause / Resume / Stop / Reset env / Save / Evaluate / Reset training, with 1x, 2x, 5x, 10x and Max simulation speed.
- **Charts:** reward, max elevation, success rate, evaluation history, slip and backslide, PPO losses, entropy, per-action policy std, KL and clip fraction, critic explained variance.
- **Network view:** a live node graph of the actor and critic, action means, V(s), and the observation vector grouped as Python defines it.
- **Episodes:** a sortable table, replay of any finished episode, ghost paths and A-vs-B comparison.
- **Tuning:** live PPO hyper-parameter and reward-weight sliders, checkpoints (load / evaluate) and rule-based feedback.

## How it works

- **Physics:** a Numba-accelerated vehicle model (suspension, per-wheel drive torque, slip, sinkage, sand friction) on a terrain generated once in Python.
- **Environment:** a Gymnasium env with a 37-value observation (including the stuck timer, the episode timer and the position of the firm "green corridor") and throttle / steering / brake actions.
- **Reward:** climb and progress, a summit bonus, and a time bonus that rewards faster summits.
- **Training:** PPO with separate 64x64 tanh actor and critic networks and a Gaussian policy. It was written from scratch so it can stream real per-update losses, pause between env steps, hot-swap hyper-parameters and expose hidden activations.
- **Live link:** FastAPI serves a JSON WebSocket (`/ws`). The server sends frames, stats, episodes, updates, feedback, evaluations and status; the client sends commands such as start, pause, set_speed, set_hparams, set_reward, evaluate and get_replay. Training keeps running if the browser disconnects, and a reconnecting client receives the full history.

## Run it locally

```
cd backend
.venv\Scripts\python -m uvicorn server:app --port 8000
cd ..\frontend
npm run dev        # http://localhost:5173
```

For the smoothest UI, run `npm run build` in `frontend` and open http://localhost:8000, which uvicorn serves directly.

Headless training only: `cd backend` then `.venv\Scripts\python train.py --steps 600000`.

Tests: `cd backend` then `.venv\Scripts\python -m pytest tests`.

## Recorded demo (no backend)

On load the app checks for the backend at `/api/health`. If it answers, you get the live trainer. If not (a static host such as Vercel, a stopped server, or `?demo` in the URL), it plays the recorded demo instead. If the backend disappears mid-session for 10 seconds, it switches to the demo too.

The demo is live mode, recorded. The truck drives episode 1, 2, 3 ... in order, and the HUD, charts, sand spray, episode list and Network tab update as they do live, because the recording goes through the same message handler as the WebSocket (`frontend/src/demo.ts`). The recording stops after the truck reaches the summit a few times, and every episode keeps its full replay.

**Deploy without a backend (Vercel):** import the repo, set **Root Directory** to `frontend`, and deploy. Everything else comes from `frontend/vercel.json`. Any static host works the same way: `cd frontend && npm run build`, then serve `dist/`.

**Make a new recording:** run `colab/MOREeb_demo_training.ipynb` in Google Colab, or locally from `backend/`:

```
python record_demo.py --out demo_export --publish ../frontend/public/demo
```

It runs the real `TrainingSession` unpaced and records every control step, the policy weights each time they change, and every episode, update, feedback and evaluation event. `--stop-after-summits N` (default 3), `--max-steps` (default 600k) and `--seed` control when it stops.

Files in `frontend/public/demo/`: `meta.json`, `events.json`, `frames.bin.gz` (delta-coded 16-bit frames), `weights.bin.gz` (float32 weights per policy version), `terrain.json`, `vehicle.json`, `preview.json`.

## Project layout

```
Moreeb/
  backend/    Python: terrain, vehicle physics (Numba), Gymnasium env, PPO, FastAPI server, demo recorder
  frontend/   React + TypeScript + R3F dashboard
  colab/      Notebook for recording new demo data
```

## Design principles

- No scripted climbing, no prerecorded "training" in live mode, no invented metrics.
- Terrain heights and friction are generated once in Python, and the frontend renders exactly those arrays.
- The truck, trail, charts, network activations, feedback text and replays all come from Python messages.
- Anything not implemented is labelled as such in the UI.