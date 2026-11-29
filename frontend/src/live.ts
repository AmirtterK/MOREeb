import * as THREE from 'three'
import type { Frame, VehicleState, Viz } from './types'

/**
 * Non-reactive live data. The truck is drawn ONLY from frames the Python backend streamed (or from a recorded
 * replay Python returned). Between frames we interpolate so motion stays smooth at 60 fps.
 */
const DELAY_MS = 130
interface Stamped { f: Frame; at: number }
const buf: Stamped[] = []

export interface ReplayState { frames: number[][]; dt: number; clock: number; playing: boolean; speed: number; ep: number; lastWall: number }

export const live = {
  latest: null as Frame | null,
  /** Last frame that carried network activations (they are skipped on some frames at max sim speed). */
  viz: null as Viz | null,
  /** Latest network weights snapshot sent by the backend (Network tab). */
  weights: null as any,
  /** Demo mode: the observation the recorded policy saw at the current replay time, and the weight-change history. */
  demo: false,
  demoObs: null as number[] | null,
  demoHist: null as { u: number; a: number[]; c: number[] }[] | null,
  trail: [] as number[],
  trailEp: 0,
  slip: [] as { t: number; s: number; thr: number }[],
  frameAt: 0,
  replay: null as ReplayState | null,
}

export function resetLive() {
  buf.length = 0
  live.latest = null
  live.viz = null
  live.trail = []
  live.slip = []
}

export function pushFrame(f: Frame) {
  const last = buf[buf.length - 1]
  if (last && last.f.seq === f.seq) return
  const jumped = last && (last.f.ep !== f.ep || last.f.mode !== f.mode || Math.hypot(last.f.p[0] - f.p[0], last.f.p[1] - f.p[1], last.f.p[2] - f.p[2]) > 8)
  if (jumped) buf.length = 0
  buf.push({ f, at: performance.now() })
  if (buf.length > 8) buf.shift()
  live.latest = f
  if (f.viz) live.viz = f.viz
  live.frameAt = performance.now()
  const key = f.mode === 'eval' ? -1000 + f.ep : f.ep
  if (live.trailEp !== key || jumped) {
    live.trail = []
    live.slip = []
    live.trailEp = key
  }
  live.trail.push(f.p[0], f.p[1] + 0.4, f.p[2])
  if (live.trail.length > 12000) live.trail.splice(0, 3)
  live.slip.push({ t: f.t, s: f.slip_mean, thr: f.ctrl ? f.ctrl[0] : 0 })
  if (live.slip.length > 1500) live.slip.shift()
}

const qa = new THREE.Quaternion(), qb = new THREE.Quaternion()
const lerp = (a: number, b: number, t: number) => a + (b - a) * t
const lerpArr = (a: number[], b: number[], t: number) => a.map((x, i) => lerp(x, b[i], t))

function blend(a: Frame, b: Frame, t: number): VehicleState {
  qa.set(a.q[1], a.q[2], a.q[3], a.q[0])
  qb.set(b.q[1], b.q[2], b.q[3], b.q[0])
  qa.slerp(qb, t)
  const near = t < 0.5 ? a : b
  return {
    p: [lerp(a.p[0], b.p[0], t), lerp(a.p[1], b.p[1], t), lerp(a.p[2], b.p[2], t)],
    q: [qa.w, qa.x, qa.y, qa.z],
    v: near.v, wa: lerpArr(a.wa, b.wa, t), om: near.om, comp: lerpArr(a.comp, b.comp, t),
    slip: near.slip, sink: near.sink, mu: near.mu, steer: lerp(a.steer, b.steer, t),
    ctrl: near.ctrl, speed: near.speed,
  }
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

export function getVehicleState(): VehicleState | null {
  if (live.replay && live.replay.frames.length > 1) {
    tickReplay()
    return replayState(live.replay)
  }
  if (!buf.length) return null
  const now = performance.now() - DELAY_MS
  if (now <= buf[0].at) return buf[0].f
  for (let i = 0; i < buf.length - 1; i++) {
    const a = buf[i], b = buf[i + 1]
    if (now >= a.at && now <= b.at) return blend(a.f, b.f, (now - a.at) / Math.max(1, b.at - a.at))
  }
  return buf[buf.length - 1].f
}
