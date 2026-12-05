import { live, pushFrame, resetLive } from './live'
import { useApp } from './store'
import type { EpisodeRec, UpdateMetrics } from './types'

let ws: WebSocket | null = null
let enabled = true
/** Demo mode plugs in here so the normal UI keeps "sending commands" without a backend. */
export const hooks: { demoSend: ((cmd: Record<string, unknown>) => void) | null; demoStop: (() => void) | null } = { demoSend: null, demoStop: null }
export function disconnect() { enabled = false; ws?.close() }
let retry = 1000
let pendingEps: EpisodeRec[] = []
let pendingUpd: UpdateMetrics[] = []
let flushTimer: number | null = null

const set = (d: Partial<ReturnType<typeof useApp.getState>>) => useApp.getState().setData(d)

function flush() {
  flushTimer = null
  const s = useApp.getState()
  if (pendingEps.length) {
    const eps = [...s.episodes, ...pendingEps]
    pendingEps = []
    set({ episodes: eps.length > 20000 ? eps.slice(-20000) : eps })
  }
  if (pendingUpd.length) {
    const u = [...s.updates, ...pendingUpd]
    pendingUpd = []
    set({ updates: u.length > 3000 ? u.slice(-3000) : u })
  }
}
function schedule() { if (flushTimer == null) flushTimer = window.setTimeout(flush, 400) }

export function send(cmd: Record<string, unknown>) {
  if (hooks.demoSend) return hooks.demoSend(cmd)
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(cmd))
}

export function playReplay(ep: number) {
  live.replay = null
  set({ replayEp: ep, replayNote: null })
  send({ cmd: 'get_replay', episode: ep })
}
export function stopReplay() { live.replay = null; set({ replayEp: null, replayNote: null }); hooks.demoStop?.() }

export function onMessage(m: any) {
  switch (m.type) {
    case 'frame': pushFrame(m); break
    case 'weights': live.weights = m; break
    case 'stats': set({ stats: m, status: m.status }); break
    case 'hello':
      pendingEps = []; pendingUpd = []
      if (m.episodes.length === 0) { resetLive(); live.replay = null }
      set({ config: m.config, status: m.status, episodes: m.episodes, updates: m.updates, evals: m.evals, feedback: m.feedback,
            checkpoints: m.checkpoints, stats: m.stats, error: m.error, paths: m.episodes.length === 0 ? {} : useApp.getState().paths,
            replayEp: m.episodes.length === 0 ? null : useApp.getState().replayEp })
      break
    case 'status': set({ status: m.status, evalLabel: m.status === 'evaluating' ? (m.checkpoint ?? 'current') : null }); break
    case 'episode': pendingEps.push(m.episode); schedule(); break
    case 'update': pendingUpd.push(m.metrics); schedule(); break
    case 'feedback': {
      const f = [...useApp.getState().feedback, { episode: m.episode, kind: m.kind, text: m.text }]
      set({ feedback: f.slice(-200) })
      break
    }
    case 'eval_result': set({ evals: [...useApp.getState().evals, m.result] }); break
    case 'checkpoints': set({ checkpoints: m.checkpoints, notice: m.saved ? `Saved checkpoint “${m.saved}”` : useApp.getState().notice }); break
    case 'config': {
      const c = useApp.getState().config
      if (c) set({ config: { ...c, ...(m.ppo ? { ppo: m.ppo } : {}), ...(m.reward ? { reward: m.reward } : {}) } })
      break
    }
    case 'paths': {
      const cur = { ...useApp.getState().paths }
      for (const [k, v] of Object.entries(m.paths)) cur[Number(k)] = v as number[][]
      set({ paths: cur })
      break
    }
    case 'replay':
      if (!m.frames) set({ replayNote: m.note ?? 'No replay stored for this episode.', replayEp: null })
      else live.replay = { frames: m.frames, dt: m.stride_dt, clock: 0, playing: true, speed: 1, ep: m.episode, lastWall: performance.now() }
      break
    case 'notice': set({ notice: m.message }); break
    case 'error': set({ error: m.message }); break
    case 'speed': break
  }
}

export function connect() {
  if (!enabled) return
  if (ws && ws.readyState <= WebSocket.OPEN) return // StrictMode double-mount guard
  const proto = location.protocol === 'https:' ? 'wss' : 'ws'
  set({ conn: 'connecting' })
  ws = new WebSocket(`${proto}://${location.host}/ws`)
  ws.onopen = () => { retry = 1000; set({ conn: 'connected' }) }
  ws.onmessage = (e) => { try { onMessage(JSON.parse(e.data)) } catch { /* ignore malformed */ } }
  ws.onclose = () => {
    if (!enabled) return
    set({ conn: 'disconnected' })
    setTimeout(connect, retry)
    retry = Math.min(5000, retry * 1.6)
  }
  ws.onerror = () => ws?.close()
}
