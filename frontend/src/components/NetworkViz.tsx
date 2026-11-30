import { useEffect, useRef, useState } from 'react'
import NetworkGraph, { markReference, type NetKey } from './NetworkGraph'
import { live } from '../live'
import { useApp } from '../store'

/** Colour for an activation in [-1, 1]: blue = negative, orange = positive, dark = ~0. */
function col(v: number) {
  const a = Math.min(1, Math.abs(v))
  const c = v >= 0 ? [240, 240, 240] : [80, 150, 255]
  const mix = (x: number) => Math.round(26 + (x - 26) * a)
  return `rgb(${mix(c[0])},${mix(c[1])},${mix(c[2])})`
}
function drawColumn(ctx: CanvasRenderingContext2D, vals: number[] | undefined, n: number, x: number, y0: number, h: number, w: number, scale = 1) {
  const cellH = h / n
  for (let i = 0; i < n; i++) {
    const v = vals ? Math.max(-1, Math.min(1, (vals[i] ?? 0) / scale)) : 0
    ctx.fillStyle = vals ? col(v) : '#27272a'
    ctx.fillRect(x, y0 + i * cellH, w, Math.max(1, cellH - 1))
  }
}

export default function NetworkViz() {
  const cfg = useApp((s) => s.config)
  const status = useApp((s) => s.status)
  const ref = useRef<HTMLCanvasElement>(null)
  const [mode, setMode] = useState<'live' | 'learn' | 'compact'>('live')
  const [netSel, setNetSel] = useState<NetKey>('actor')

  useEffect(() => {
    let raf = 0
    let last = 0
    const loop = (t: number) => {
      raf = requestAnimationFrame(loop)
      if (t - last < 66) return // ~15 fps is plenty
      last = t
      const cv = ref.current
      if (!cv || !cfg) return
      const dpr = window.devicePixelRatio || 1
      const W = cv.clientWidth, H = cv.clientHeight
      if (cv.width !== W * dpr || cv.height !== H * dpr) { cv.width = W * dpr; cv.height = H * dpr }
      const ctx = cv.getContext('2d')!
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, W, H)
      const f = live.latest
      const viz = live.viz
      const obs = live.demoObs ?? f?.obs
      const colW = 34
      const top = 22, bottom = 14
      const hh = H - top - bottom
      const arch = cfg.arch
      const nets: { name: string; layers: (number[] | undefined)[]; sizes: number[] }[] = [
        { name: 'Actor (policy)', layers: [obs, ...(viz?.a ?? [undefined, undefined])], sizes: arch.actor.slice(0, -1) },
        { name: 'Critic (value)', layers: [obs, ...(viz?.c ?? [undefined, undefined])], sizes: arch.critic.slice(0, -1) },
      ]
      ctx.font = '11px ui-sans-serif, system-ui'
      nets.forEach((net, ni) => {
        const x0 = 8 + ni * (W / 2)
        const span = W / 2 - 16
        ctx.fillStyle = '#e4e4e7'
        ctx.fillText(net.name, x0, 14)
        const L = net.sizes.length
        // reserve room for the output labels (box + name + value) and shrink the columns to fit, so the text never runs under the next network
        const outW = ni === 0 ? 80 : 54
        const cw = Math.max(14, Math.min(colW, (span - outW - L * 6) / L))
        const gap = Math.max(6, (span - outW - L * cw) / L)
        net.sizes.forEach((n, li) => {
          const x = x0 + li * (cw + gap)
          drawColumn(ctx, net.layers[li], n, x, top, hh, cw, li === 0 ? 3 : 1)
          ctx.fillStyle = '#a1a1aa99'
          ctx.font = '9px ui-sans-serif'
          ctx.fillText(cw + gap < 38 ? `${n}` : li === 0 ? `obs ${n}` : `h${li} ${n}`, x, H - 3)
          ctx.font = '11px ui-sans-serif, system-ui'
        })
        if (ni === 0) {
          // actor output: the action means (before squashing)
          const x = x0 + L * (cw + gap)
          const names = arch.actions
          const m = viz?.mean
          names.forEach((nm, i) => {
            const y = top + 40 + i * 44
            ctx.fillStyle = m ? col(Math.max(-1, Math.min(1, m[i] ?? 0))) : '#27272a'
            ctx.fillRect(x, y, 22, 22)
            ctx.fillStyle = '#e4e4e7'
            ctx.fillText(nm, x + 26, y + 11)
            ctx.fillStyle = '#a1a1aa'
            ctx.fillText(m ? (m[i] ?? 0).toFixed(2) : '—', x + 26, y + 24)
          })
        } else {
          const x = x0 + L * (cw + gap)
          ctx.fillStyle = '#e4e4e7'
          ctx.fillText('V(s)', x, top + 50)
          ctx.fillStyle = '#a1a1aa'
          ctx.fillText(viz ? viz.value.toFixed(2) : '—', x, top + 66)
        }
      })
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [cfg])

  if (!cfg) return <div className="p-3 text-xs text-zinc-100/50">{live.demo ? 'Loading the recording…' : 'Waiting for the backend…'}</div>
  const a = cfg.arch
  return (
    <div className="flex flex-col gap-2 pb-2">
      <div className="flex flex-wrap items-center gap-1 text-[11px]">
        {([['live', 'Live graph'], ['learn', 'Learning'], ['compact', 'Compact']] as const).map(([id, lab]) => (
          <button key={id} onClick={() => setMode(id)} className={`rounded px-2 py-1 ${mode === id ? 'bg-white/20 text-white' : 'bg-white/5 text-zinc-300 hover:bg-white/10'}`}>{lab}</button>
        ))}
        {mode !== 'compact' && (
          <span className="ml-2 flex items-center gap-1">
            {(['actor', 'critic'] as const).map((k) => (
              <button key={k} onClick={() => setNetSel(k)} className={`rounded px-2 py-1 ${netSel === k ? 'bg-white/20 text-white' : 'bg-white/5 text-zinc-300 hover:bg-white/10'}`}>{k === 'actor' ? 'Actor' : 'Critic'}</button>
            ))}
          </span>
        )}
        {mode === 'learn' && (
          <button onClick={() => markReference()} className="ml-auto rounded bg-white/5 px-2 py-1 text-zinc-300 hover:bg-white/10" title="Use the current weights as the starting point for the comparison">Compare from now</button>
        )}
      </div>
      {mode === 'compact' ? <canvas ref={ref} className="h-[330px] w-full rounded-lg bg-black/30" /> : <NetworkGraph net={netSel} view={mode} />}
      <div className="px-1 text-[11px] leading-5 text-zinc-100/70">
        {live.demo
          ? 'Activations of the saved network for the snapshot the truck is driving, computed from the observations it saw at this moment of the run.'
          : `Live activations of the networks the truck is being driven by, sampled from the Python policy at each streamed frame (${status === 'training' || status === 'evaluating' ? 'updating now' : 'last frame shown'}).`}
        <span className="mx-1 inline-block h-2 w-3 align-middle" style={{ background: 'rgb(240,240,240)' }} /> positive
        <span className="mx-1 inline-block h-2 w-3 align-middle" style={{ background: 'rgb(70,150,255)' }} /> negative.
      </div>
      <div className="rounded-lg bg-white/5 p-2 text-[11px] leading-5">
        <div className="mb-1 font-semibold text-zinc-200">Architecture ({cfg.algorithm})</div>
        <div>Actor {a.actor.join(' → ')} ({a.activation} hidden) → {a.actions.join(', ')}</div>
        <div>Separate critic {a.critic.join(' → ')} (state value) · {a.parameters.toLocaleString()} parameters</div>
        <div className="mt-1 text-zinc-100/55">
          Observation groups: {cfg.obs_groups.map(([name, s, e]) => `${name} (${e - s})`).join(' · ')}
        </div>
      </div>
      <ObsList />
    </div>
  )
}

function ObsList() {
  const cfg = useApp((s) => s.config)
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const id = window.setInterval(() => {
      const el = ref.current
      const o = live.demoObs ?? live.latest?.obs
      if (!el || !o) return
      const bars = el.querySelectorAll<HTMLElement>('[data-i]')
      bars.forEach((b) => {
        const i = Number(b.dataset.i)
        const v = Math.max(-1, Math.min(1, (o[i] ?? 0) / 3))
        b.style.width = `${Math.abs(v) * 50}%`
        b.style.marginLeft = v >= 0 ? '50%' : `${50 - Math.abs(v) * 50}%`
        b.style.background = v >= 0 ? '#e4e4e7' : '#4696ff'
      })
    }, 120)
    return () => clearInterval(id)
  }, [])
  if (!cfg) return null
  return (
    <div ref={ref} className="rounded-lg bg-white/5 p-2">
      <div className="mb-1 text-xs font-semibold text-zinc-200">What the policy sees (observation vector)</div>
      {cfg.obs_groups.map(([name, s, e]) => (
        <div key={name} className="mb-1.5">
          <div className="text-[10px] uppercase tracking-wide text-zinc-100/45">{name}</div>
          {cfg.obs_labels.slice(s, e).map((lab, k) => (
            <div key={lab + k} className="flex items-center gap-2 text-[10px] leading-4">
              <span className="w-32 shrink-0 truncate text-zinc-100/70">{lab}</span>
              <div className="relative h-1.5 flex-1 rounded bg-white/10"><div data-i={s + k} className="h-full" style={{ width: 0 }} /></div>
            </div>
          ))}
        </div>
      ))}
    </div>
  )
}
