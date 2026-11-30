import { create } from 'zustand'
import { live, tickReplay } from './live'
import { useApp } from './store'
import { hooks } from './ws'
import { setReference } from './components/NetworkGraph'
import type { Config, EpisodeRec, EvalResult, Feedback, Stats, UpdateMetrics } from './types'

/**
 * Demo mode: plays back a REAL recorded PPO training run (exported by backend/colab_train.py) with no Python backend.
 * Nothing is simulated or invented here: charts come from the recorded episode / update logs, the truck replays recorded
 * physics states, and the network graph runs the recorded weights on the observations the policy actually saw.
 */
export const DEMO_FORCED = import.meta.env.MODE === 'demo' || new URLSearchParams(location.search).has('demo')
const BASE = import.meta.env.BASE_URL

interface Run { start_x: number; summary: Record<string, any>; stride_dt: number; frames: number[][]; obs: number[][]; actions: number[][] }
interface Weights { actor: number[][][]; critic: number[][][]; actor_b?: number[][]; critic_b?: number[][] }
interface Milestone { label: string; update: number; steps: number; episodes: number; recent_success_rate: number | null; weights: Weights; runs: Run[] }
interface TrainReplay { stride_dt: number; frames: number[][]; summary: Record<string, any> }
interface DemoData {
  meta: any; episodes: EpisodeRec[]; updates: UpdateMetrics[]; evals: EvalResult[]; feedback: Feedback[]
  milestones: Milestone[]; trainReplays: Record<string, TrainReplay>
}

export interface DemoUI {
  active: boolean; loading: boolean
  steps: number; total: number; playing: boolean; speed: number
  ms: number; run: number; tour: boolean; caption: string; runInfo: string | null
  milestones: { label: string; steps: number }[]
  totalEpisodes: number; totalUpdates: number; trainSeconds: number; bestTime: number | null
}
export const useDemo = create<DemoUI>(() => ({
  active: false, loading: false, steps: 0, total: 1, playing: false, speed: 1, ms: 0, run: 0, tour: false,
  caption: '', runInfo: null, milestones: [], totalEpisodes: 0, totalUpdates: 0, trainSeconds: 0, bestTime: null,
}))
const ui = (d: Partial<DemoUI>) => useDemo.setState(d)

let D: DemoData | null = null
let curRun: Run | null = null
let runActive = false
let netIdx = 0
let startPromise: Promise<boolean> | null = null
let token = 0
let lastApply = 0
let baseY = 0
let summitZ = 190
/** The truck always drives the snapshot at the timeline position (and loops it) unless the person picked a specific run. */
let follow = true
let curSummary: Record<string, any> | null = null
let loopTimer = 0
/** The person pressed Pause: the truck holds still too, until Play / a new run / the tour. */
let frozen = false
let trailFor: number[][] | null = null
let trailN = 0

const app = () => useApp.getState()
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v))
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))
/** Playback speed: drives the timeline AND the truck replay, so 8x really is 8x everywhere. */
const spd = () => useDemo.getState().speed
/** Sleep that shrinks with playback speed (tour pauses). */
const tsleep = (ms: number) => sleep(ms / spd())

/** Number of leading items whose key is <= v (arrays are sorted by key). */
function upperBound<T>(arr: T[], key: (x: T) => number, v: number) {
  let lo = 0, hi = arr.length
  while (lo < hi) {
    const m = (lo + hi) >> 1
    if (key(arr[m]) <= v) lo = m + 1
    else hi = m
  }
  return lo
}

async function getJson(name: string) {
  const r = await fetch(`${BASE}demo/${name}.json`)
  if (!r.ok) throw new Error(name)
  return r.json()
}

// ---------------------------------------------------------------- network forward pass (same maths as the PyTorch policy)
function mlp(W: number[][][], B: number[][], x: number[]) {
  const hid: number[][] = []
  let h = x
  for (let l = 0; l < W.length; l++) {
    const w = W[l], b = B[l]
    const out = new Array<number>(w.length)
    for (let j = 0; j < w.length; j++) {
      let s = b[j]
      const row = w[j]
      for (let i = 0; i < row.length; i++) s += row[i] * h[i]
      out[j] = s
    }
    if (l < W.length - 1) {
      for (let j = 0; j < out.length; j++) out[j] = Math.tanh(out[j])
      hid.push(out)
    }
    h = out
  }
  return { hid, out: h }
}

function selectNet(i: number) {
  if (!D) return
  netIdx = i
  const m = D.milestones[i]
  live.weights = { type: 'weights', actor: m.weights.actor, critic: m.weights.critic, updates: m.update }
}

// ---------------------------------------------------------------- stats / charts follow the timeline cursor
function applyCursor(steps: number, force = false) {
  if (!D) return
  const now = performance.now()
  if (!force && now - lastApply < (useDemo.getState().speed >= 4 ? 600 : 300)) return // charts redraw on every update, so keep this gentle
  lastApply = now
  const d = D
  const eps = d.episodes.slice(0, upperBound(d.episodes, (e) => e.step, steps))
  const upd = d.updates.slice(0, upperBound(d.updates, (u) => u.step, steps))
  const evals = d.evals.slice(0, upperBound(d.evals, (e) => e.at_steps, steps))
  const fb = d.feedback.slice(0, upperBound(d.feedback, (f) => f.episode, eps.length))
  const recent = eps.slice(-30)
  const mean = (a: number[]) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null)
  const wins = eps.filter((e) => e.success)
  const lastU = upd[upd.length - 1]
  const wall = lastU ? lastU.wall : 0
  const playing = useDemo.getState().playing
  const status = steps >= d.meta.total_steps ? 'completed' : playing ? 'training' : steps > 0 ? 'paused' : 'idle'
  const prev = app().stats
  const stats: Stats = {
    status, mode: 'train', total_steps: Math.round(steps), target_steps: d.meta.total_steps, episodes: eps.length, updates: upd.length,
    train_seconds: wall, env_steps_per_sec: d.meta.total_steps / d.meta.train_seconds, sim_speed: 0, sim_realtime: 0,
    eps_per_min: wall > 0 ? eps.length / (wall / 60) : 0, episode: eps.length + 1,
    ep_reward: prev?.ep_reward ?? NaN, ep_steps: 0, ep_time: prev?.ep_time ?? 0,
    elev: prev?.elev ?? 0, max_elev_now: prev?.max_elev_now ?? 0, dist: prev?.dist ?? 0, speed: prev?.speed ?? 0, slip: prev?.slip ?? NaN,
    best_reward: eps.length ? Math.max(...eps.map((e) => e.reward)) : null,
    best_elev: eps.length ? Math.max(...eps.map((e) => e.max_elev)) : 0,
    best_time: wins.length ? Math.min(...wins.map((e) => e.time)) : null,
    recent_reward: mean(recent.map((e) => e.reward)), recent_max_elev: mean(recent.map((e) => e.max_elev)),
    success_rate: recent.length ? recent.filter((e) => e.success).length / recent.length : null, recent_n: recent.length,
    policy_std: lastU ? lastU.policy_std : null,
  }
  live.demoHist = upd.map((u: any) => ({ u: u.update, a: u.dw_actor ?? [], c: u.dw_critic ?? [] }))
  app().setData({ episodes: eps, updates: upd, evals, feedback: fb.slice(-200), stats, status })
}

// ---------------------------------------------------------------- timeline controls
function setSteps(steps: number, force = true) {
  const total = useDemo.getState().total
  const s = clamp(steps, 0, total)
  ui({ steps: s })
  applyCursor(s, force)
  if (!useDemo.getState().tour) {
    const idx = Math.max(0, upperBound(D!.milestones, (m) => m.steps, s) - 1)
    if (idx !== netIdx && (follow || !runActive)) {
      if (follow) playRun(idx, 0)
      else { selectNet(idx); ui({ ms: idx }); curRun = null; live.demoObs = null; live.viz = null }
    }
  }
}

export function stopTour() {
  token++
  if (useDemo.getState().tour) ui({ tour: false })
}
export function setPlaying(on: boolean) {
  stopTour()
  frozen = !on
  if (on) follow = true
  const u = useDemo.getState()
  if (on && u.steps >= u.total) setSteps(0)
  ui({ playing: on })
  applyCursor(useDemo.getState().steps, true)
  // Pause / Play drives the truck as well, not just the charts
  const r = live.replay
  if (r) {
    const end = (r.frames.length - 1) * r.dt
    if (!on) { r.playing = false; clearTimeout(loopTimer) }
    else if (r.clock >= end - 1e-6) { if (curRun) playRun(netIdx, useDemo.getState().run); else { r.clock = 0; r.playing = true; r.lastWall = performance.now() } }
    else { r.playing = true; r.lastWall = performance.now() }
  }
}
export function setSpeed(s: number) {
  ui({ speed: s })
  if (live.replay) live.replay.speed = s // whatever the truck is replaying speeds up with the timeline
}
export function seek(frac: number) {
  stopTour()
  frozen = false
  follow = true
  const total = useDemo.getState().total
  ui({ playing: false })
  setSteps(frac * total)
}
export function jumpMilestone(i: number) {
  stopTour()
  frozen = false
  follow = true
  ui({ playing: false })
  playRun(i, 0)
  setSteps(D!.milestones[i].steps)
}

// ---------------------------------------------------------------- truck replays
const REASON: Record<string, string> = {
  stuck: 'got stuck', flipped: 'flipped over', flip: 'flipped over', out_of_bounds: 'left the track',
  timeout: 'ran out of time', time_limit: 'ran out of time', time: 'ran out of time',
}
export function describeRun(run: Run) {
  const s = run.summary
  if (s.success) return `reached the summit in ${Number(s.time).toFixed(1)} s`
  return `${REASON[s.reason] ?? String(s.reason)} after climbing ${Number(s.max_elev).toFixed(0)} m (${Number(s.time).toFixed(1)} s)`
}

export function playRun(msIdx: number, runIdx: number) {
  if (!D) return
  const m = D.milestones[msIdx]
  const run = m.runs[runIdx]
  app().setData({ replayEp: null, replayNote: null })
  selectNet(msIdx)
  curRun = run
  runActive = true
  baseY = run.frames[0][2]
  curSummary = run.summary
  live.trail = []
  live.replay = { frames: run.frames, dt: run.stride_dt, clock: 0, playing: !frozen, speed: spd(), ep: 0, lastWall: performance.now() }
  ui({ ms: msIdx, run: runIdx, runInfo: describeRun(run) })
}
/** Back from an Episodes replay: put the demo truck back on the run the timeline is at. */
export function resumeAfterReplay() { if (!D) return; frozen = false; follow = true; playRun(netIdx, useDemo.getState().run) }
export function userPlayRun(msIdx: number, runIdx: number) { stopTour(); frozen = false; follow = false; clearTimeout(loopTimer); playRun(msIdx, runIdx) }

export function fastestRun(): [number, number] | null {
  if (!D) return null
  let best: [number, number] | null = null
  let bt = 1e9
  D.milestones.forEach((m, i) => m.runs.forEach((r, j) => { if (r.summary.success && r.summary.time < bt) { bt = r.summary.time; best = [i, j] } }))
  return best
}

/** ~15 Hz: network activations and HUD numbers for the replay that is on screen, and end-of-run detection. */
function vizTick() {
  tickReplay() // advance the replay clock even if the 3D view is busy, so numbers, trail and network never lag the truck
  const r = live.replay
  if (!r || !D) return
  const n = r.frames.length
  const i = clamp(Math.floor(r.clock / r.dt), 0, n - 1)
  const obs = curRun?.obs[i]
  if (obs) {
    live.demoObs = obs
    const m = D.milestones[netIdx].weights
    if (m.actor_b && m.critic_b) {
      const a = mlp(m.actor, m.actor_b, obs)
      const c = mlp(m.critic, m.critic_b, obs)
      live.viz = { a: a.hid, c: c.hid, mean: a.out, value: c.out[0] }
    }
  }
  // the yellow trail is the path driven so far in the run on screen
  if (trailFor !== r.frames || i + 1 < trailN) { live.trail = []; trailFor = r.frames; trailN = 0 }
  if (i + 1 > trailN) {
    for (let k = trailN; k <= i && live.trail.length < 11997; k++) live.trail.push(r.frames[k][1], r.frames[k][2] + 0.4, r.frames[k][3])
    trailN = i + 1
    live.frameAt = performance.now()
  }
  const f = r.frames[i], g = r.frames[Math.max(0, i - 1)]
  const prev = app().stats
  if (prev) {
    const sp = i > 0 ? Math.hypot(f[1] - g[1], f[3] - g[3]) / r.dt : 0
    const done = r.clock >= (n - 1) * r.dt - 1e-6
    const reward = done && curSummary ? Number(curSummary.reward) : NaN // only known once the run has finished
    const slip = done && curSummary ? Number(curSummary.mean_slip) : NaN
    const elev = f[2] - baseY, dist = summitZ - f[3]
    // skip the store update (and every re-render it causes) when nothing on screen would change
    if (!(Object.is(prev.elev, elev) && Object.is(prev.dist, dist) && Object.is(prev.speed, sp) && Object.is(prev.ep_reward, reward) && Object.is(prev.slip, slip))) {
      app().setData({ stats: { ...prev, elev, dist, speed: sp, ep_time: f[0], ep_reward: reward, slip } })
    }
  }
  if (runActive && !r.playing && r.clock >= (n - 1) * r.dt - 1e-6) {
    runActive = false
    // keep the truck driving the snapshot that the timeline is at
    if (follow && !useDemo.getState().tour) {
      clearTimeout(loopTimer)
      const ms = netIdx, ri = useDemo.getState().run
      loopTimer = window.setTimeout(() => { if (follow && !runActive && !useDemo.getState().tour && netIdx === ms) playRun(ms, ri) }, 1000 / spd())
    }
  }
}

// ---------------------------------------------------------------- guided tour
const intro = 'Reinforcement learning on a real run: the truck is never told how to climb. It tries things, gets reward for height and speed, and PPO nudges the network after every 2,048 steps.'

async function runTour() {
  if (!D) return
  const my = ++token
  const alive = () => token === my
  const labels = D.milestones.map((m) => m.label)
  const want = ['untrained', '5% of training', '10% of training', '35% of training', 'final']
  const stops = want.map((w) => labels.indexOf(w)).filter((i) => i >= 0)
  frozen = false
  ui({ tour: true, playing: false, caption: intro })
  setSteps(0)
  selectNet(0)
  playRun(0, 0) // show the untrained truck straight away instead of leaving the old run idling at the summit
  await tsleep(4500)
  for (let k = 0; k < stops.length && alive(); k++) {
    const idx = stops[k]
    const m = D.milestones[idx]
    // fast-forward the charts to this point of training
    const from = useDemo.getState().steps
    const dur = k === 0 ? 0 : 2600 / spd()
    const t0 = performance.now()
    while (alive() && dur > 0) {
      const f = clamp((performance.now() - t0) / dur, 0, 1)
      ui({ steps: from + (m.steps - from) * f })
      applyCursor(from + (m.steps - from) * f)
      if (f >= 1) break
      await sleep(50)
    }
    if (!alive()) return
    ui({ steps: m.steps })
    applyCursor(m.steps, true)
    let runIdx = 0
    if (idx === stops[stops.length - 1]) {
      let bt = 1e9
      m.runs.forEach((r, j) => { if (r.summary.success && r.summary.time < bt) { bt = r.summary.time; runIdx = j } })
    }
    if (k > 0 || runIdx !== 0) playRun(idx, runIdx) // the untrained run is already under way from the intro
    const head = m.steps === 0 ? 'Before any learning' : `After ${m.steps.toLocaleString()} training steps (${m.update} PPO updates)`
    ui({ caption: `${head}, the truck ${describeRun(m.runs[runIdx])}.` })
    while (alive() && runActive) await sleep(200)
    if (!alive()) return
    await tsleep(1200)
  }
  if (!alive()) return
  const best = fastestRun()
  const t = best ? D.milestones[best[0]].runs[best[1]].summary.time : null
  ui({
    tour: false,
    caption: `Done. The fastest recorded run reached the summit in ${t != null ? Number(t).toFixed(1) + ' s' : 'n/a'}. Drag the timeline, pick any snapshot, or open the Network tab to see what changed.`,
  })
}
export function startTour() { stopTour(); void runTour() }

// ---------------------------------------------------------------- commands the normal UI sends to the backend
function demoCommand(cmd: Record<string, unknown>) {
  if (!D) return
  if (cmd.cmd === 'get_replay') {
    stopTour()
    const ep = Number(cmd.episode)
    const r = D.trainReplays[String(ep)]
    if (!r) {
      app().setData({ replayNote: `No replay stored for episode ${ep}. The demo keeps the first episodes, every 25th, and each new fastest summit.`, replayEp: null })
      return
    }
    curRun = null
    runActive = false
    curSummary = r.summary
    baseY = r.frames[0][2]
    live.demoObs = null
    live.viz = null
    ui({ runInfo: null })
    live.replay = { frames: r.frames, dt: r.stride_dt, clock: 0, playing: true, speed: spd(), ep, lastWall: performance.now() }
  } else if (cmd.cmd === 'get_paths') {
    // Only touch the store when something was added: Episodes re-asks whenever paths changes, so an unconditional update loops forever.
    const cur = { ...app().paths }
    let changed = false
    for (const id of (cmd.ids as number[]) ?? []) {
      const r = D.trainReplays[String(id)]
      if (r && !cur[id]) { cur[id] = r.frames.map((f) => [f[1], f[2], f[3]]); changed = true }
    }
    if (changed) app().setData({ paths: cur })
  }
}

// ---------------------------------------------------------------- start
export function startDemo(): Promise<boolean> {
  if (!startPromise) startPromise = load()
  return startPromise
}

async function load(): Promise<boolean> {
  ui({ loading: true })
  try {
    const [terrain, vehicle, preview, meta, episodes, updates, evals, feedback, milestones, trainReplays] = await Promise.all(
      ['terrain', 'vehicle', 'preview', 'meta', 'episodes', 'updates', 'evals', 'feedback', 'milestones', 'train_replays'].map(getJson))
    const eps = episodes as EpisodeRec[]
    D = {
      meta,
      episodes: eps,
      updates: (updates as any[]).map((u) => ({ ...u, step: u.steps, episodes: upperBound(eps, (e) => e.step, u.steps) })),
      evals: (evals as any[]).map((e) => ({ ...e, episodes: e.at_episode })),
      feedback, milestones, trainReplays,
    }
    summitZ = terrain.summit?.[2] ?? meta.env.summit_z ?? 190
    const config: Config = {
      env: meta.env, vehicle, reward: meta.reward, ppo: meta.ppo, arch: meta.arch, algorithm: 'PPO',
      obs_labels: meta.obs_labels, obs_groups: meta.obs_groups, speeds: [1, 2, 4, 8],
    }
    live.demo = true
    ;(window as any).__moreeb = { live, useDemo, useApp } // handy for tests and for poking around in the console
    hooks.demoSend = demoCommand
    hooks.demoStop = resumeAfterReplay
    setReference({ actor: D.milestones[0].weights.actor, critic: D.milestones[0].weights.critic, updates: D.milestones[0].update })
    const bestWin = Math.min(...eps.filter((e) => e.success).map((e) => e.time))
    ui({
      active: true, loading: false, total: meta.total_steps, steps: meta.total_steps, playing: false, speed: 1,
      milestones: D.milestones.map((m) => ({ label: m.label, steps: m.steps })), totalEpisodes: meta.episodes, totalUpdates: meta.updates,
      trainSeconds: meta.train_seconds, bestTime: Number.isFinite(bestWin) ? bestWin : null,
      caption: 'Recorded demo of a real PPO training run. The truck is driving the final trained policy. Press “Guided tour”, or drag the timeline.',
    })
    app().setData({
      terrain, vehicleCfg: vehicle, vehicle: preview, config, loadError: null, conn: 'connected', checkpoints: [],
      tab: 'charts', showGhosts: true,
    })
    const last = D.milestones.length - 1
    applyCursor(meta.total_steps, true)
    // start on the final trained policy driving its fastest recorded run
    const fast = fastestRun()
    follow = true
    if (fast && fast[0] === last) playRun(last, fast[1])
    else playRun(last, 0)
    // timeline playback: the whole run takes ~75 s at 1x
    window.setInterval(() => {
      const u = useDemo.getState()
      if (!u.playing) return
      const next = u.steps + (u.total / 75) * u.speed * 0.1
      if (next >= u.total) { ui({ playing: false }); setSteps(u.total) } else setSteps(next, false)
    }, 100)
    window.setInterval(vizTick, 66)
    return true
  } catch {
    ui({ loading: false })
    return false
  }
}
