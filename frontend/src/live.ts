import * as THREE from 'three'
import type { Frame, VehicleState, Viz } from './types'

/**
 * Non-reactive live data. The truck is drawn ONLY from frames the Python backend streamed (or from a recorded
 * replay Python returned).
 *
 * Playback is driven by SIMULATION time, not by when packets happen to arrive. Every frame carries the episode
 * clock `t`; the browser keeps a small jitter buffer, measures how fast sim time flows in the stream, and plays
 * back at that rate with a gentle correction that keeps the buffer at a steady depth. Network or timer jitter
 * therefore never shows up as stutter, and position is interpolated with a cubic Hermite spline (it uses the
 * velocity Python sends) so motion has no kinks at the 20 Hz control steps.
 */
const MIN_LAG_WALL = 0.09 // seconds of wall time the display runs behind the newest frame
interface Item { f: Frame; t: number }
let buf: Item[] = []
let segKey = ''
let playT = 0
let started = false
let lastWall = 0
let lastCall = -1
let rate = 1 // sim seconds per wall second, measured from the stream
let gap = 0.05 // sim seconds between frames (smoothed)
const win: { w: number; t: number }[] = []

export interface ReplayState { frames: number[][]; dt: number; clock: number; playing: boolean; speed: number; ep: number; lastWall: number }

export const live = {
  latest: null as Frame | null,
  /** Last frame that carried network activations (they are skipped on some frames at max sim speed). */
  viz: null as Viz | null,
  trail: [] as number[],
  trailEp: 0,
  slip: [] as { t: number; s: number; thr: number }[],
  frameAt: 0,
  replay: null as ReplayState | null,
}

export function resetLive() {
  buf = []
  win.length = 0
  started = false
  live.latest = null
  live.viz = null
  live.trail = []
  live.slip = []
}

export function pushFrame(f: Frame) {
  const now = performance.now()
  const last = buf[buf.length - 1]
  const key = f.mode + ':' + f.ep
  if (last && last.f.seq === f.seq) return
  const jumped = !!last && (key !== segKey || f.t < last.t - 1e-6 || Math.hypot(last.f.p[0] - f.p[0], last.f.p[1] - f.p[1], last.f.p[2] - f.p[2]) > 8)
  if (jumped || !last) {
    buf = []
    win.length = 0
    started = false
    segKey = key
  } else if (win.length && now - win[win.length - 1].w > 500) {
    win.length = 0 // stream was paused: re-measure the rate and re-fill the buffer
    started = false
  }
  const prev = buf[buf.length - 1]
  if (prev) gap += (Math.min(1, Math.max(1e-3, f.t - prev.t)) - gap) * 0.15
  buf.push({ f, t: f.t })
  if (buf.length > 600) buf.shift()

  win.push({ w: now, t: f.t })
  while (win.length > 2 && now - win[0].w > 1500) win.shift()
  if (win.length >= 2) {
    const span = (win[win.length - 1].w - win[0].w) / 1000
    if (span > 0.25) {
      const inst = (win[win.length - 1].t - win[0].t) / span
      rate += (Math.min(400, Math.max(0.2, inst)) - rate) * 0.25
    }
  }

  live.latest = f
  if (f.viz) live.viz = f.viz
  live.frameAt = now
  const tkey = f.mode === 'eval' ? -1000 + f.ep : f.ep
  if (live.trailEp !== tkey || jumped) {
    live.trail = []
    live.slip = []
    live.trailEp = tkey
  }
  live.trail.push(f.p[0], f.p[1] + 0.4, f.p[2])
  if (live.trail.length > 12000) live.trail.splice(0, 3)
  live.slip.push({ t: f.t, s: f.slip_mean, thr: f.ctrl ? f.ctrl[0] : 0 })
  if (live.slip.length > 1500) live.slip.shift()
}

const qa = new THREE.Quaternion(), qb = new THREE.Quaternion()
const lerp = (a: number, b: number, t: number) => a + (b - a) * t
const lerpInto = (o: number[], a: number[], b: number[], t: number) => {
  for (let i = 0; i < o.length; i++) o[i] = a[i] + (b[i] - a[i]) * t
}

const out: VehicleState = {
  p: [0, 0, 0], q: [1, 0, 0, 0], v: [0, 0, 0], wa: [0, 0, 0, 0], om: [0, 0, 0, 0], comp: [0, 0, 0, 0],
  slip: [0, 0, 0, 0], sink: [0, 0, 0, 0], mu: [0.6, 0.6, 0.6, 0.6], steer: 0, ctrl: [0, 0, 0], speed: 0,
}

/** Interpolate between two streamed frames. Position uses cubic Hermite with the physics velocities. */
function blend(a: Frame, b: Frame, t: number, span: number): VehicleState {
  qa.set(a.q[1], a.q[2], a.q[3], a.q[0])
  qb.set(b.q[1], b.q[2], b.q[3], b.q[0])
  qa.slerp(qb, t)
  const t2 = t * t, t3 = t2 * t
  const h00 = 2 * t3 - 3 * t2 + 1, h10 = t3 - 2 * t2 + t, h01 = -2 * t3 + 3 * t2, h11 = t3 - t2
  for (let k = 0; k < 3; k++) {
    out.p[k] = h00 * a.p[k] + h10 * span * a.v[k] + h01 * b.p[k] + h11 * span * b.v[k]
  }
  out.q[0] = qa.w; out.q[1] = qa.x; out.q[2] = qa.y; out.q[3] = qa.z
  const near = t < 0.5 ? a : b
  out.v = near.v
  lerpInto(out.wa, a.wa, b.wa, t)
  lerpInto(out.comp, a.comp, b.comp, t)
  out.om = near.om; out.slip = near.slip; out.sink = near.sink; out.mu = near.mu
  out.steer = lerp(a.steer, b.steer, t)
  out.ctrl = near.ctrl; out.speed = near.speed
  return out
}

function replayState(r: ReplayState): VehicleState {
  const n = r.frames.length
  const i = Math.min(n - 1, Math.max(0, Math.floor(r.clock / r.dt)))
  const j = Math.min(n - 1, i + 1)
  const t = j === i ? 0 : Math.min(1, Math.max(0, r.clock / r.dt - i))
  const A = r.frames[i], B = r.frames[j]
  qa.set(A[5], A[6], A[7], A[4]); qb.set(B[5], B[6], B[7], B[4]); qa.slerp(qb, t)
  const g = (k: number) => lerp(A[k], B[k], t)
  return {
    p: [g(1), g(2), g(3)], q: [qa.w, qa.x, qa.y, qa.z],
    v: [0, 0, 0], wa: [g(8), g(9), g(10), g(11)], om: [0, 0, 0, 0], comp: [g(13), g(14), g(15), g(16)],
    slip: [0, 0, 0, 0], sink: [0, 0, 0, 0], mu: [0.6, 0.6, 0.6, 0.6], steer: g(12),
  }
}

export function tickReplay() {
  const r = live.replay
  if (!r) return
  const now = performance.now()
  if (r.playing) {
    r.clock += ((now - r.lastWall) / 1000) * r.speed
    const end = (r.frames.length - 1) * r.dt
    if (r.clock >= end) { r.clock = end; r.playing = false }
  }
  r.lastWall = now
}

let cached: VehicleState | null = null

export function getVehicleState(): VehicleState | null {
  if (live.replay && live.replay.frames.length > 1) {
    tickReplay()
    return replayState(live.replay)
  }
  if (!buf.length) return null
  const now = performance.now()
  if (cached && now - lastCall < 2) return cached // several callers in the same animation frame share one state
  lastCall = now
  cached = compute(now)
  return cached
}

function compute(now: number): VehicleState {
  const dtw = Math.min(0.1, Math.max(0, (now - lastWall) / 1000))
  lastWall = now

  const newest = buf[buf.length - 1].t
  const want = Math.max(MIN_LAG_WALL * rate, 2.2 * gap) // sim seconds of buffer to keep
  if (!started) {
    if (buf.length < 2) return buf[0].f
    playT = newest - want
    started = true
  } else {
    const ahead = newest - playT
    if (ahead > want * 4 + 0.5) playT = newest - want // fell far behind (tab was hidden): jump forward
    else {
      const corr = Math.max(-0.2, Math.min(0.2, ((ahead - want) / want) * 0.25))
      playT += dtw * rate * (1 + corr)
    }
    if (playT > newest) playT = newest // starved or paused: hold on the newest frame
  }

  while (buf.length > 2 && buf[1].t < playT - 0.5) buf.shift()
  let j = buf.length - 1
  while (j > 0 && buf[j - 1].t >= playT) j--
  if (j === 0) return buf[0].f
  const a = buf[j - 1], b = buf[j]
  const span = Math.max(1e-4, b.t - a.t)
  return blend(a.f, b.f, Math.min(1, Math.max(0, (playT - a.t) / span)), span)
}