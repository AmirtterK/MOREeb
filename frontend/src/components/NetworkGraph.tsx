import { useEffect, useRef } from 'react'
import { live } from '../live'
import { useApp } from '../store'
import { send } from '../ws'

export type NetKey = 'actor' | 'critic'
export type GraphView = 'live' | 'learn'

interface Layer { rows: number; cols: number; w: Float32Array }
interface Snap { actor: Layer[]; critic: Layer[]; updates: number }

// Module-level so the comparison survives switching tabs. Layers are never mutated after creation.
let refSnap: Snap | null = null
let prevSnap: Snap | null = null
let seenMsg: unknown = null
let vScale = 1
const hist: { u: number; a: number[]; c: number[] }[] = []
const tmp = new Float32Array(8192)

function toLayers(m: number[][][]): Layer[] {
  return m.map((l) => {
    const rows = l.length, cols = l[0].length
    const w = new Float32Array(rows * cols)
    for (let r = 0; r < rows; r++) w.set(l[r], r * cols)
    return { rows, cols, w }
  })
}
function meanAbsDiff(a: Layer, b: Layer) {
  if (!b || a.w.length !== b.w.length) return 0
  let s = 0
  for (let i = 0; i < a.w.length; i++) s += Math.abs(a.w[i] - b.w[i])
  return s / a.w.length
}
function ingest() {
  const m = live.weights
  if (!m || m === seenMsg) return
  seenMsg = m
  const cur: Snap = { actor: toLayers(m.actor), critic: toLayers(m.critic), updates: m.updates }
  if (!refSnap || refSnap.actor[0].w.length !== cur.actor[0].w.length || (prevSnap && cur.updates < prevSnap.updates)) {
    refSnap = cur // first weights ever, new architecture, or training was reset
    hist.length = 0
  }
  if (prevSnap && cur.updates > prevSnap.updates && prevSnap.actor[0].w.length === cur.actor[0].w.length) {
    const n = cur.updates - prevSnap.updates
    hist.push({
      u: cur.updates,
      a: cur.actor.map((l, i) => meanAbsDiff(l, prevSnap!.actor[i]) / n),
      c: cur.critic.map((l, i) => meanAbsDiff(l, prevSnap!.critic[i]) / n),
    })
    if (hist.length > 300) hist.shift()
  }
  prevSnap = cur
}
export function markReference() { if (prevSnap) refSnap = prevSnap }
/** Demo mode: compare against a given starting network (the untrained one). */
export function setReference(m: any) { refSnap = { actor: toLayers(m.actor), critic: toLayers(m.critic), updates: m.updates }; hist.length = 0 }

/** Colour for an activation in [-1, 1]: light = positive, blue = negative, dark = ~0. */
function col(v: number) {
  const a = Math.min(1, Math.abs(v))
  const c = v >= 0 ? [240, 240, 240] : [80, 150, 255]
  const mix = (x: number) => Math.round(26 + (x - 26) * a)
  return `rgb(${mix(c[0])},${mix(c[1])},${mix(c[2])})`
}
const clamp1 = (v: number) => Math.max(-1, Math.min(1, v))

/** |value| of the k-th largest |score| (everything >= it gets drawn). */
function threshold(score: Float32Array, k: number) {
  const n = score.length
  const t = tmp.subarray(0, n)
  for (let i = 0; i < n; i++) t[i] = Math.abs(score[i])
  t.sort()
  return { thr: t[Math.max(0, n - k)], max: t[n - 1] }
}

function drawGraph(cv: HTMLCanvasElement, net: NetKey, view: GraphView) {
  const cfg = useApp.getState().config
  if (!cfg) return
  const dpr = window.devicePixelRatio || 1
  const W = cv.clientWidth, H = cv.clientHeight
  if (cv.width !== W * dpr || cv.height !== H * dpr) { cv.width = W * dpr; cv.height = H * dpr }
  const ctx = cv.getContext('2d')!
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.clearRect(0, 0, W, H)

  const sizes = net === 'actor' ? cfg.arch.actor : cfg.arch.critic
  const snap = prevSnap
  const layers = snap ? snap[net] : null
  const ref = refSnap ? refSnap[net] : null
  const f: any = live.latest
  const viz: any = live.viz
  const obs: number[] | undefined = live.demoObs ?? f?.obs
  const hid: number[][] | undefined = net === 'actor' ? viz?.a : viz?.c
  if (viz && net === 'critic') vScale = Math.max(1, vScale * 0.995, Math.abs(viz.value))
  const outs: number[] | undefined = net === 'actor' ? viz?.mean : viz ? [viz.value / vScale] : undefined
  const acts: (number[] | undefined)[] = [obs, ...(hid ?? [undefined, undefined]), outs]
  const L = sizes.length

  const top = 24, bot = view === 'learn' ? 92 : 20
  const netH = H - top - bot
  // Input labels: sized to the row height, as bright as the rest of the UI, and given as much room as the longest one needs.
  const showLabels = netH / sizes[0] >= 8
  const labelFont = Math.max(7.5, Math.min(10, netH / sizes[0] - 1))
  let labelW = 76
  if (showLabels) {
    ctx.font = `${labelFont}px ui-sans-serif, system-ui`
    let w = 0
    for (const s of cfg.obs_labels) w = Math.max(w, ctx.measureText(s).width)
    labelW = Math.min(Math.round(W * 0.36), Math.ceil(w) + 18)
  }
  const outW = net === 'actor' ? 64 : 46
  const x0 = labelW + 6, x1 = W - outW - 8
  const xs = sizes.map((_, li) => x0 + (li * (x1 - x0)) / (L - 1))
  const yOf = (li: number, i: number) => (li === L - 1 ? top + (netH * (i + 1)) / (sizes[li] + 1) : top + ((i + 0.5) * netH) / sizes[li])

  ctx.font = '11px ui-sans-serif, system-ui'
  ctx.fillStyle = '#e4e4e7'
  ctx.fillText(net === 'actor' ? 'Actor (policy)' : 'Critic (value)', 8, 14)
  ctx.fillStyle = '#a1a1aa'
  ctx.font = '10px ui-sans-serif, system-ui'
  const sub = view === 'live'
    ? (obs ? 'live: red line = pushes the next neuron up, blue = down' : 'waiting for a frame\u2026')
    : refSnap && prevSnap ? `weight change, update ${refSnap.updates} \u2192 ${prevSnap.updates}  (green = grew, red = shrank)` : 'waiting for weights\u2026'
  ctx.fillText(sub, 98, 14)

  if (!layers) {
    ctx.fillStyle = '#a1a1aa'
    ctx.fillText('Waiting for the network weights from the backend\u2026', 10, top + 30)
    return
  }
  const okDims = layers.length === L - 1 && layers.every((ly, l) => ly.cols === sizes[l] && ly.rows === sizes[l + 1])
  if (!okDims) return

  // node "how much did its weights change" (learning view)
  const change: Float32Array[] = sizes.map((n) => new Float32Array(n))

  // ---- connections (strongest ones only)
  for (let l = 0; l < L - 1; l++) {
    const ly = layers[l]
    const rl = view === 'learn' && ref && ref[l] && ref[l].w.length === ly.w.length ? ref[l] : null
    if (view === 'learn' && !rl) continue
    const n = ly.w.length
    const score = new Float32Array(n)
    const src = acts[l]
    for (let j = 0; j < ly.rows; j++) {
      for (let i = 0; i < ly.cols; i++) {
        const idx = j * ly.cols + i
        const s = rl ? ly.w[idx] - rl.w[idx] : ly.w[idx] * (src ? src[i] ?? 0 : 1)
        score[idx] = s
        if (rl) { const d = Math.abs(s); change[l + 1][j] += d; change[l][i] += d }
      }
    }
    const K = l === L - 2 ? 80 : l === 0 ? 120 : 140
    const { thr, max } = threshold(score, K)
    if (max <= 0) continue
    for (let j = 0; j < ly.rows; j++) {
      for (let i = 0; i < ly.cols; i++) {
        const s = score[j * ly.cols + i]
        const a = Math.abs(s) / max
        if (Math.abs(s) < thr || a < 0.02) continue
        const alpha = (0.1 + 0.8 * a).toFixed(2)
        ctx.strokeStyle = rl ? (s > 0 ? `rgba(52,211,153,${alpha})` : `rgba(248,113,113,${alpha})`) : (s > 0 ? `rgba(248,70,70,${alpha})` : `rgba(80,150,255,${alpha})`)
        ctx.lineWidth = 0.3 + 1.5 * a
        ctx.beginPath()
        ctx.moveTo(xs[l], yOf(l, i))
        ctx.lineTo(xs[l + 1], yOf(l + 1, j))
        ctx.stroke()
      }
    }
  }

  // ---- nodes
  for (let li = 0; li < L; li++) {
    const n = sizes[li]
    const r = li === L - 1 ? 8 : Math.max(1.3, Math.min(5, netH / n / 2 - 0.7))
    let cm = 0
    if (view === 'learn') for (let i = 0; i < n; i++) cm = Math.max(cm, change[li][i])
    for (let i = 0; i < n; i++) {
      let fill = '#27272a'
      if (view === 'learn') {
        const a = cm > 0 ? Math.sqrt(change[li][i] / cm) : 0
        fill = `rgb(${Math.round(39 + 200 * a)},${Math.round(39 + 29 * a)},${Math.round(42 + 26 * a)})`
      } else {
        const a = acts[li]
        if (a) fill = col(clamp1(li === 0 ? (a[i] ?? 0) / 3 : a[i] ?? 0))
      }
      ctx.fillStyle = fill
      ctx.beginPath()
      ctx.arc(xs[li], yOf(li, i), r, 0, Math.PI * 2)
      ctx.fill()
      if (r >= 1.3) { ctx.strokeStyle = 'rgba(255,255,255,0.28)'; ctx.lineWidth = 0.7; ctx.stroke() } // so dark (near-zero) neurons stay visible
      if (li === 0 && showLabels) {
        ctx.font = `${labelFont}px ui-sans-serif, system-ui`
        ctx.textAlign = 'right'
        const label = cfg.obs_labels[i] ?? ''
        const lx = xs[0] - r - 5, ly = yOf(0, i) + labelFont * 0.35
        ctx.lineWidth = 3
        ctx.strokeStyle = 'rgba(12,12,14,0.9)'
        ctx.strokeText(label, lx, ly)
        ctx.fillStyle = '#e4e4e7'
        ctx.fillText(label, lx, ly)
        ctx.textAlign = 'left'
      }
    }
    ctx.fillStyle = '#a1a1aa99'
    ctx.font = '9px ui-sans-serif, system-ui'
    ctx.textAlign = 'center'
    ctx.fillText(li === 0 ? `inputs ${n}` : li === L - 1 ? 'out' : `h${li} ${n}`, xs[li], top + netH + 12)
    ctx.textAlign = 'left'
  }
  // output labels
  ctx.font = '11px ui-sans-serif, system-ui'
  if (net === 'actor') {
    cfg.arch.actions.forEach((nm: string, i: number) => {
      const y = yOf(L - 1, i)
      ctx.fillStyle = '#e4e4e7'
      ctx.fillText(nm, xs[L - 1] + 13, y - 1)
      ctx.fillStyle = '#a1a1aa'
      ctx.fillText(outs ? (outs[i] ?? 0).toFixed(2) : '\u2014', xs[L - 1] + 13, y + 11)
    })
  } else {
    const y = yOf(L - 1, 0)
    ctx.fillStyle = '#e4e4e7'
    ctx.fillText('V(s)', xs[L - 1] + 13, y - 1)
    ctx.fillStyle = '#a1a1aa'
    ctx.fillText(viz ? viz.value.toFixed(2) : '\u2014', xs[L - 1] + 13, y + 11)
  }

  // ---- learning chart: how much the weights move per PPO update
  if (view === 'learn') {
    const cy0 = H - 74, ch = 52, cx0 = 10, cw = W - 20
    ctx.strokeStyle = '#ffffff22'
    ctx.lineWidth = 1
    ctx.strokeRect(cx0, cy0, cw, ch)
    ctx.fillStyle = '#a1a1aa'
    ctx.font = '10px ui-sans-serif, system-ui'
    ctx.fillText('mean |\u0394weight| per PPO update', cx0, cy0 - 5)
    const hh = live.demoHist ?? hist
    if (hh.length < 2) {
      ctx.fillText('collecting updates\u2026 (press Start and let it train)', cx0 + 8, cy0 + ch / 2 + 3)
    } else {
      const series = hh.map((h) => (net === 'actor' ? h.a : h.c))
      let mx = 1e-9
      for (const s of series) for (const v of s) mx = Math.max(mx, v)
      const colors = ['#f87171', '#34d399', '#60a5fa']
      const names = ['inputs\u2192h1', 'h1\u2192h2', 'h2\u2192out']
      for (let k = 0; k < colors.length; k++) {
        ctx.strokeStyle = colors[k]
        ctx.lineWidth = 1.3
        ctx.beginPath()
        series.forEach((s, i) => {
          const x = cx0 + (i / (series.length - 1)) * cw
          const y = cy0 + ch - (s[k] / mx) * (ch - 4) - 2
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y)
        })
        ctx.stroke()
        ctx.fillStyle = colors[k]
        ctx.fillText(names[k], cx0 + 4 + k * 78, cy0 + ch + 12)
      }
      ctx.fillStyle = '#a1a1aa'
      ctx.fillText(`max ${mx.toExponential(1)}`, cx0 + cw - 62, cy0 + ch + 12)
    }
  }
}

/** First-order push of each input group on each output: sum over the group of (d out / d input) * input. */
function groupPush(net: NetKey) {
  const layers = prevSnap?.[net]
  const viz: any = live.viz
  const obs: number[] | undefined = live.demoObs ?? (live.latest as any)?.obs
  const hid: number[][] | undefined = net === 'actor' ? viz?.a : viz?.c
  if (!layers || !obs || !hid || hid.length !== layers.length - 1) return null
  const last = layers[layers.length - 1]
  const o = last.rows
  let M = Float32Array.from(last.w)
  let mc = last.cols
  for (let l = layers.length - 2; l >= 0; l--) {
    const W = layers[l], a = hid[l]
    if (W.rows !== mc || a.length !== mc) return null
    const N = new Float32Array(o * W.cols)
    for (let k = 0; k < o; k++) {
      for (let m = 0; m < mc; m++) {
        const g = M[k * mc + m] * (1 - a[m] * a[m])
        if (g === 0) continue
        const base = m * W.cols
        for (let i = 0; i < W.cols; i++) N[k * W.cols + i] += g * W.w[base + i]
      }
    }
    M = N
    mc = W.cols
  }
  return { M, o, n: mc, obs }
}

function drawGroups(cv: HTMLCanvasElement, net: NetKey) {
  const cfg = useApp.getState().config
  if (!cfg) return
  const dpr = window.devicePixelRatio || 1
  const W = cv.clientWidth, H = cv.clientHeight
  if (cv.width !== W * dpr || cv.height !== H * dpr) { cv.width = W * dpr; cv.height = H * dpr }
  const ctx = cv.getContext('2d')!
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.clearRect(0, 0, W, H)
  ctx.font = '10px ui-sans-serif, system-ui'
  const g = groupPush(net)
  if (!g) { ctx.fillStyle = '#a1a1aa'; ctx.fillText('Waiting for weights and a live frame\u2026', 8, 18); return }
  const groups = cfg.obs_groups as [string, number, number][]
  const names: string[] = net === 'actor' ? cfg.arch.actions : ['V(s)']
  const labelW = 80, top = 22
  const colW = (W - labelW - 8) / g.o
  const rowH = (H - top - 4) / groups.length
  const push: number[][] = Array.from({ length: g.o }, (_, k) =>
    groups.map(([, s, e]) => { let t = 0; for (let i = s; i < e; i++) t += g.M[k * g.n + i] * g.obs[i]; return t }))
  for (let k = 0; k < g.o; k++) {
    const cx = labelW + k * colW + colW / 2
    ctx.fillStyle = '#e4e4e7'
    ctx.textAlign = 'center'
    ctx.fillText(names[k] ?? '', cx, 12)
    ctx.strokeStyle = '#ffffff22'
    ctx.beginPath(); ctx.moveTo(cx, top - 4); ctx.lineTo(cx, H - 2); ctx.stroke()
    let mx = 1e-9
    for (const v of push[k]) mx = Math.max(mx, Math.abs(v))
    push[k].forEach((v, r) => {
      const wdt = (Math.abs(v) / mx) * (colW / 2 - 6)
      ctx.fillStyle = v >= 0 ? 'rgb(248,70,70)' : 'rgb(80,150,255)'
      ctx.fillRect(v >= 0 ? cx : cx - wdt, top + r * rowH + 2, Math.max(1, wdt), Math.max(2, rowH - 4))
    })
  }
  ctx.textAlign = 'left'
  ctx.fillStyle = '#a1a1aa'
  groups.forEach(([nm], r) => ctx.fillText(nm, 6, top + r * rowH + rowH / 2 + 3))
}

export default function NetworkGraph({ net, view }: { net: NetKey; view: GraphView }) {
  const cfg = useApp((s) => s.config)
  const gref = useRef<HTMLCanvasElement>(null)
  const pref = useRef<HTMLCanvasElement>(null)
  const mode = useRef({ net, view })
  mode.current = { net, view }

  useEffect(() => {
    send({ cmd: 'get_weights' })
    const id = window.setInterval(() => send({ cmd: 'get_weights' }), 2000)
    return () => window.clearInterval(id)
  }, [])

  useEffect(() => {
    let raf = 0
    let last = 0
    const loop = (t: number) => {
      raf = requestAnimationFrame(loop)
      if (t - last < 66) return
      last = t
      ingest()
      const m = mode.current
      if (gref.current) drawGraph(gref.current, m.net, m.view)
      if (pref.current) drawGroups(pref.current, m.net)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [cfg])

  return (
    <div className="flex flex-col gap-2">
      <canvas ref={gref} className="w-full rounded-lg bg-black/30" style={{ height: view === 'learn' ? 520 : 460 }} />
      <div className="rounded-lg bg-white/5 p-2">
        <div className="mb-1 text-xs font-semibold text-zinc-200">Which input groups push each output right now</div>
        <canvas ref={pref} className="h-[210px] w-full" />
        <div className="mt-1 text-[10px] leading-4 text-zinc-100/55">
          For each output, how much each group of inputs is pushing it up (red) or down (blue) at this moment, estimated from the live network
          (each bar is scaled within its own output).
        </div>
      </div>
    </div>
  )
}
