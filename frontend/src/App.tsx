import { useCallback, useEffect, useState } from 'react'
import Scene from './scene/Scene'
import Controls from './components/Controls'
import Hud from './components/Hud'
import Charts from './components/Charts'
import NetworkViz from './components/NetworkViz'
import Episodes from './components/Episodes'
import Tuning from './components/Tuning'
import { getVehicleState } from './live'
import { useApp } from './store'
import { connect } from './ws'
import type { CameraMode, Tab } from './types'

type LeftTab = 'run' | 'stats' | 'view'

const CAMS: { id: CameraMode; label: string }[] = [
  { id: 'chase', label: 'Chase' },
  { id: 'side', label: 'Side' },
  { id: 'orbit', label: 'Orbit' },
  { id: 'analysis', label: 'Top' },
]
const LEFT: { id: LeftTab; label: string; key: string }[] = [
  { id: 'run', label: 'Run', key: 'Q' },
  { id: 'stats', label: 'Stats', key: 'W' },
  { id: 'view', label: 'View', key: 'E' },
]
const RIGHT: { id: Tab; label: string; key: string }[] = [
  { id: 'charts', label: 'Charts', key: '1' },
  { id: 'network', label: 'Network', key: '2' },
  { id: 'episodes', label: 'Episodes', key: '3' },
  { id: 'eval', label: 'Tuning', key: '4' },
]

function TabBar<T extends string>({ items, value, onPick }: { items: { id: T; label: string; key: string }[]; value: T; onPick: (id: T) => void }) {
  return (
    <div className="flex gap-1">
      {items.map((t) => (
        <button
          key={t.id}
          onClick={() => onPick(t.id)}
          title={`Shortcut: ${t.key}`}
          className={`flex-1 rounded px-2 py-1 text-xs font-medium ${value === t.id ? 'bg-zinc-200 text-black' : 'bg-white/10 hover:bg-white/20'}`}
        >
          {t.label} <span className="ml-0.5 text-[9px] opacity-55">{t.key}</span>
        </button>
      ))}
    </div>
  )
}

function Toasts() {
  const notice = useApp((s) => s.notice)
  const error = useApp((s) => s.error)
  const setData = useApp((s) => s.setData)
  useEffect(() => {
    if (!notice) return
    const id = window.setTimeout(() => setData({ notice: null }), 5000)
    return () => clearTimeout(id)
  }, [notice, setData])
  return (
    <div className="pointer-events-none absolute bottom-4 left-1/2 flex -translate-x-1/2 flex-col items-center gap-2">
      {notice && <div className="panel pointer-events-auto px-3 py-1.5 text-xs text-zinc-100">{notice}</div>}
      {error && (
        <div className="pointer-events-auto rounded-lg border border-red-400/50 bg-red-950/80 px-3 py-1.5 text-xs text-red-200">
          Backend error: {error} <button className="ml-2 underline" onClick={() => setData({ error: null })}>dismiss</button>
        </div>
      )}
    </div>
  )
}

function ViewPanel() {
  const { showTraction, showTrail, showGhosts, showDust, cameraMode, setData } = useApp()
  return (
    <div className="flex flex-col gap-2.5 text-xs">
      <div className="text-[11px] uppercase tracking-wider text-zinc-200/70">Camera</div>
      <div className="grid grid-cols-4 gap-1">
        {CAMS.map((c) => (
          <button key={c.id} onClick={() => setData({ cameraMode: c.id })}
            className={`rounded px-1 py-1 ${cameraMode === c.id ? 'bg-zinc-200 text-black' : 'bg-white/10 hover:bg-white/20'}`}>
            {c.label}
          </button>
        ))}
      </div>
      <label className="flex items-center gap-2"><input type="checkbox" checked={showTrail} onChange={(e) => setData({ showTrail: e.target.checked })} />Current-episode trail</label>
        <label className="flex items-center gap-2"><input type="checkbox" checked={showDust} onChange={(e) => setData({ showDust: e.target.checked })} />Sand spray from tyres</label>
      <label className="flex items-center gap-2"><input type="checkbox" checked={showGhosts} onChange={(e) => setData({ showGhosts: e.target.checked })} />Ghost paths (Episodes tab)</label>
      <label className="flex items-center gap-2"><input type="checkbox" checked={showTraction} onChange={(e) => setData({ showTraction: e.target.checked })} />Traction overlay (friction μ)</label>
      {showTraction && (
        <div className="text-[11px] leading-5">
          <span className="inline-block h-2 w-4 align-middle" style={{ background: '#730505' }} /> poor &nbsp;
          <span className="inline-block h-2 w-4 align-middle" style={{ background: '#ff8c0d' }} /> moderate &nbsp;
          <span className="inline-block h-2 w-4 align-middle" style={{ background: '#ffe619' }} /> good &nbsp;
          <span className="inline-block h-2 w-4 align-middle" style={{ background: '#26d933' }} /> excellent
        </div>
      )}
      <div className="text-[10px] leading-4 text-zinc-100/60">
        Reading the ground: dark, smooth, compact sand is firm (grippy). Pale, deeply rippled sand is soft (wheels dig in). This look is drawn from the same friction map the physics uses.
      </div>
      <div className="text-[10px] leading-4 text-zinc-100/50">
        Everything shown is streamed from the Python simulation and PPO trainer; the browser only renders. Press H to hide or show the panels.
      </div>
    </div>
  )
}

export default function App() {
  const terrain = useApp((s) => s.terrain)
  const loadError = useApp((s) => s.loadError)
  const tab = useApp((s) => s.tab)
  const setData = useApp((s) => s.setData)
  const [leftTab, setLeftTab] = useState<LeftTab>('run')
  const [hidden, setHidden] = useState(false)

  useEffect(() => {
    connect()
    ;(async () => {
      try {
        const [t, v, p] = await Promise.all([
          fetch('/api/terrain').then((r) => r.json()),
          fetch('/api/vehicle').then((r) => r.json()),
          fetch('/api/preview').then((r) => r.json()),
        ])
        setData({ terrain: t, vehicleCfg: v, vehicle: p, loadError: null })
      } catch {
        setData({ loadError: 'Cannot reach the Python backend on :8000. Start it first (see README).' })
      }
    })()
  }, [setData])

  // keyboard: Q/W/E = left tabs, 1-4 = right tabs, H = hide/show panels
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return
      const tag = (e.target as HTMLElement | null)?.tagName
      if (tag === 'TEXTAREA' || (tag === 'INPUT' && (e.target as HTMLInputElement).type !== 'range' && (e.target as HTMLInputElement).type !== 'checkbox')) return
      const k = e.key.toLowerCase()
      const l = LEFT.find((x) => x.key.toLowerCase() === k)
      const r = RIGHT.find((x) => x.key === k)
      if (k === 'h') setHidden((v) => !v)
      else if (l) { setHidden(false); setLeftTab(l.id) }
      else if (r) { setHidden(false); setData({ tab: r.id }) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [setData])

  const getState = useCallback(() => getVehicleState() ?? useApp.getState().vehicle, [])
  const status = useApp((s) => s.status)
  const conn = useApp((s) => s.conn)

  return (
    <div className="relative h-full w-full overflow-hidden">
      {terrain ? <Scene getState={getState} /> : (
        <div className="flex h-full items-center justify-center text-zinc-200/80">{loadError ?? 'Loading terrain from Python…'}</div>
      )}

      {hidden ? (
        <button onClick={() => setHidden(false)} className="panel pointer-events-auto absolute left-4 top-4 px-3 py-1.5 text-xs text-zinc-200">
          MOREeb · {conn === 'connected' ? status : conn} · show panels (H)
        </button>
      ) : (
        <>
          {/* left dock: one compact panel, tabbed */}
          <div className="panel pointer-events-auto absolute left-4 top-4 flex max-h-[calc(100%-2rem)] w-[270px] flex-col gap-2 px-3 py-2.5">
            <div className="flex items-baseline gap-2">
              <span className="text-base font-bold tracking-wide text-zinc-300">MOREeb</span>
              <span className="text-[10px] uppercase tracking-wide text-zinc-100/70">{conn === 'connected' ? status : conn}</span>
              <button onClick={() => setHidden(true)} title="Hide panels (H)" className="ml-auto rounded px-1.5 text-xs text-zinc-100/60 hover:bg-white/15">✕</button>
            </div>
            <TabBar items={LEFT} value={leftTab} onPick={setLeftTab} />
            <div className="min-h-0 flex-1 overflow-y-auto pr-0.5">
              {leftTab === 'run' && <Controls />}
              {leftTab === 'stats' && <Hud />}
              {leftTab === 'view' && <ViewPanel />}
            </div>
          </div>

          {/* right dock: one panel, tabbed */}
          <div className="panel pointer-events-auto absolute bottom-4 right-4 top-4 flex w-[400px] max-w-[42vw] flex-col px-3 py-2.5">
            <div className="mb-2"><TabBar items={RIGHT} value={tab} onPick={(id) => setData({ tab: id })} /></div>
            <div className="min-h-0 flex-1 overflow-y-auto pr-1">
              {tab === 'charts' && <Charts />}
              {tab === 'network' && <NetworkViz />}
              {tab === 'episodes' && <Episodes />}
              {tab === 'eval' && <Tuning />}
            </div>
          </div>
        </>
      )}

      <Toasts />
    </div>
  )
}
