import { useCallback, useEffect, useState } from 'react'
import Scene from './scene/Scene'
import Controls from './components/Controls'
import Hud from './components/Hud'
import Charts from './components/Charts'
import NetworkViz from './components/NetworkViz'
import Episodes from './components/Episodes'
import Tuning from './components/Tuning'
import { getVehicleState, live } from './live'
import { useApp } from './store'
import { connect, disconnect } from './ws'
import { DEMO_FORCED, startDemo, useDemo } from './demo'
import { detectBackend } from './backend'
import { Car } from 'lucide-react'
import DemoControls, { DemoBanner } from './components/DemoControls'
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

function Toasts({ mobile }: { mobile: boolean }) {
  const notice = useApp((s) => s.notice)
  const error = useApp((s) => s.error)
  const setData = useApp((s) => s.setData)
  useEffect(() => {
    if (!notice) return
    const id = window.setTimeout(() => setData({ notice: null }), 5000)
    return () => clearTimeout(id)
  }, [notice, setData])
  return (
    <div className={`pointer-events-none absolute left-1/2 flex w-[92vw] max-w-md -translate-x-1/2 flex-col items-center gap-2 ${mobile ? "top-14" : "bottom-4"}`}>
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
        {live.demo ? 'Everything shown is replayed from a recorded run of the Python simulation and PPO trainer; the browser only renders.' : 'Everything shown is streamed from the Python simulation and PPO trainer; the browser only renders.'} Press H to hide or show the panels.
      </div>
    </div>
  )
}

/** Phones and short landscape screens: the two floating docks would cover the whole scene, so use a bottom nav + sheet. */
function useMobile() {
  const q = '(max-width: 767px), (max-height: 500px) and (pointer: coarse)'
  const [m, setM] = useState(() => typeof window !== 'undefined' && window.matchMedia(q).matches)
  useEffect(() => {
    const mq = window.matchMedia(q)
    const on = () => setM(mq.matches)
    mq.addEventListener('change', on)
    on()
    return () => mq.removeEventListener('change', on)
  }, [])
  return m
}

type SheetId = LeftTab | Tab
const MOBILE_TABS: { id: SheetId; label: string }[] = [
  { id: 'run', label: 'Run' },
  { id: 'stats', label: 'Stats' },
  { id: 'view', label: 'View' },
  { id: 'charts', label: 'Charts' },
  { id: 'network', label: 'Network' },
  { id: 'episodes', label: 'Episodes' },
  { id: 'eval', label: 'Tuning' },
]
const NAV_H = 52

function MobileDock({ conn, status }: { conn: string; status: string }) {
  const [open, setOpen] = useState<SheetId | null>(null)
  const demoOn = useDemo((s) => s.active)
  const setData = useApp((s) => s.setData)
  const pick = (id: SheetId) => {
    if (open === id) return setOpen(null)
    setOpen(id)
    if (id === 'charts' || id === 'network' || id === 'episodes' || id === 'eval') setData({ tab: id })
  }
  const safeB = 'env(safe-area-inset-bottom, 0px)'
  return (
    <>
      <div className="panel pointer-events-none absolute left-2 px-2.5 py-1 text-[11px]" style={{ top: 'calc(env(safe-area-inset-top, 0px) + 8px)' }}>
        <span className="inline-flex items-center gap-1 font-bold tracking-wide text-zinc-300"><Car size={13} strokeWidth={2.2} className="text-[#e7c98a]" />Moreeb</span>
        <span className="ml-2 uppercase tracking-wide text-zinc-100/70">{conn === 'connected' ? status : conn}</span>
      </div>

      {open && (
        <div
          className="panel pointer-events-auto absolute inset-x-2 flex max-h-[55dvh] flex-col px-3 py-2.5 landscape:inset-x-auto landscape:right-2 landscape:top-2 landscape:max-h-none landscape:w-[min(58vw,430px)]"
          style={{ bottom: `calc(${safeB} + ${NAV_H + 8}px)` }}
        >
          <div className="mb-1.5 flex items-center">
            <span className="text-xs font-semibold uppercase tracking-wide text-zinc-200/80">{MOBILE_TABS.find((x) => x.id === open)?.label}</span>
            <button onClick={() => setOpen(null)} className="ml-auto h-8 w-8 rounded text-sm text-zinc-100/70 active:bg-white/15" aria-label="Close panel">✕</button>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto overflow-x-hidden overscroll-contain pr-0.5">
            {open === 'run' && (demoOn ? <DemoControls /> : <Controls />)}
            {open === 'stats' && <Hud />}
            {open === 'view' && <ViewPanel />}
            {open === 'charts' && <Charts />}
            {open === 'network' && <NetworkViz />}
            {open === 'episodes' && <Episodes />}
            {open === 'eval' && <Tuning />}
          </div>
        </div>
      )}

      <nav
        className="panel pointer-events-auto absolute inset-x-2 flex gap-1 overflow-x-auto px-1.5 py-1"
        style={{ bottom: `calc(${safeB} + 4px)`, height: NAV_H }}
      >
        {MOBILE_TABS.filter((t) => !(demoOn && t.id === 'eval')).map((t) => (
          <button
            key={t.id}
            onClick={() => pick(t.id)}
            className={`min-w-[64px] flex-1 shrink-0 rounded-md px-2 text-xs font-medium ${open === t.id ? 'bg-zinc-200 text-black' : 'bg-white/10 active:bg-white/25'}`}
          >
            {t.label}
          </button>
        ))}
      </nav>
    </>
  )
}
export default function App() {
  const terrain = useApp((s) => s.terrain)
  const loadError = useApp((s) => s.loadError)
  const tab = useApp((s) => s.tab)
  const setData = useApp((s) => s.setData)
  const [leftTab, setLeftTab] = useState<LeftTab>('run')
  const [hidden, setHidden] = useState(false)
  // 'checking' = looking for the Python backend; 'live' = it is there; 'demo' = recorded demo (no backend, `?demo`, or it went away)
  const [mode, setMode] = useState<'checking' | 'live' | 'demo'>(DEMO_FORCED ? 'demo' : 'checking')
  const mobile = useMobile()

  const toDemo = useCallback(async (fromLive = false) => {
    if (!fromLive) { disconnect(); setMode('demo') }
    const ok = await startDemo()
    if (ok) { if (fromLive) { disconnect(); setMode('demo') }; return }
    // When the backend is also what serves this page, its recording went away with it: keep retrying the live connection instead.
    if (!fromLive) setData({ loadError: 'Could not load the recorded demo (frontend/public/demo).' })
  }, [setData])

  // Look for the Python backend first; no backend (a static deployment such as Vercel) means the recorded demo.
  useEffect(() => {
    if (DEMO_FORCED) { void toDemo(); return }
    let alive = true // React StrictMode runs effects twice in dev: only the last run may act
    ;(async () => {
      if (!(await detectBackend())) { if (alive) await toDemo(); return }
      if (!alive) return
      setMode('live')
      connect()
      try {
        const [t, v, p] = await Promise.all([
          fetch('/api/terrain').then((r) => r.json()),
          fetch('/api/vehicle').then((r) => r.json()),
          fetch('/api/preview').then((r) => r.json()),
        ])
        if (alive) setData({ terrain: t, vehicleCfg: v, vehicle: p, loadError: null })
      } catch {
        if (alive) await toDemo() // it answered the probe but then went away
      }
    })()
    return () => { alive = false }
  }, [setData, toDemo])

  // keyboard: Q/W/E = left tabs, 1-4 = right tabs, H = hide/show panels
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return
      const tag = (e.target as HTMLElement | null)?.tagName
      if (tag === 'TEXTAREA' || (tag === 'INPUT' && (e.target as HTMLInputElement).type !== 'range' && (e.target as HTMLInputElement).type !== 'checkbox')) return
      const k = e.key.toLowerCase()
      const l = LEFT.find((x) => x.key.toLowerCase() === k)
      const r = (useDemo.getState().active ? RIGHT.filter((x) => x.id !== 'eval') : RIGHT).find((x) => x.key === k)
      if (k === 'h') setHidden((v) => !v)
      else if (l) { setHidden(false); setLeftTab(l.id) }
      else if (r) { setHidden(false); setData({ tab: r.id }) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [setData])

  const demoOn = useDemo((s) => s.active)
  const loadPct = useDemo((s) => s.loadPct)
  const rightTabs = demoOn ? RIGHT.filter((x) => x.id !== 'eval') : RIGHT
  const getState = useCallback(() => getVehicleState() ?? useApp.getState().vehicle, [])
  const status = useApp((s) => s.status)
  const conn = useApp((s) => s.conn)

  // The backend dropped and did not come back (stopped, crashed, network gone): after 10 s of that, switch to the recorded demo.
  const connected = conn === 'connected' // not `conn` itself: it flips between 'disconnected' and 'connecting' on every retry, which would keep resetting the timer
  useEffect(() => {
    if (mode !== 'live' || connected) return
    const id = window.setInterval(async () => { if (!(await detectBackend(2))) void toDemo(true) }, 10000)
    return () => window.clearInterval(id)
  }, [mode, connected, toDemo])

  return (
    <div className="relative h-full w-full overflow-hidden">
      {terrain ? <Scene getState={getState} /> : (
        <div className="flex h-full items-center justify-center text-zinc-200/80">{loadError ?? (mode === 'checking' ? 'Looking for the Python backend…' : mode === 'demo' ? `Loading the recording… ${loadPct}%` : 'Loading terrain from Python…')}</div>
      )}

      {mobile ? <MobileDock conn={conn} status={status} /> : hidden ? (
        <button onClick={() => setHidden(false)} className="panel pointer-events-auto absolute left-4 top-4 px-3 py-1.5 text-xs text-zinc-200">
          Moreeb · {conn === 'connected' ? status : conn} · show panels (H)
        </button>
      ) : (
        <>
          {/* left dock: one compact panel, tabbed */}
          <div className="panel pointer-events-auto absolute left-4 top-4 flex max-h-[calc(100%-2rem)] w-[270px] flex-col gap-2 px-3 py-2.5">
            <div className="flex items-baseline gap-2">
              <span className="inline-flex items-center gap-1.5 text-base font-bold tracking-wide text-zinc-300"><Car size={18} strokeWidth={2.2} className="text-[#e7c98a]" />Moreeb</span>
              <span className="text-[10px] uppercase tracking-wide text-zinc-100/70">{conn === 'connected' ? status : conn}</span>
              <button onClick={() => setHidden(true)} title="Hide panels (H)" className="ml-auto rounded px-1.5 text-xs text-zinc-100/60 hover:bg-white/15">✕</button>
            </div>
            <TabBar items={LEFT} value={leftTab} onPick={setLeftTab} />
            <div className="min-h-0 flex-1 overflow-y-auto pr-0.5">
              {leftTab === 'run' && (demoOn ? <DemoControls /> : <Controls />)}
              {leftTab === 'stats' && <Hud />}
              {leftTab === 'view' && <ViewPanel />}
            </div>
          </div>

          {/* right dock: one panel, tabbed */}
          <div className="panel pointer-events-auto absolute bottom-4 right-4 top-4 flex w-[400px] max-w-[42vw] flex-col px-3 py-2.5">
            <div className="mb-2"><TabBar items={rightTabs} value={tab} onPick={(id) => setData({ tab: id })} /></div>
            <div className="min-h-0 flex-1 overflow-y-auto pr-1">
              {tab === 'charts' && <Charts />}
              {tab === 'network' && <NetworkViz />}
              {tab === 'episodes' && <Episodes />}
              {tab === 'eval' && <Tuning />}
            </div>
          </div>
        </>
      )}

      <DemoBanner />
      <Toasts mobile={mobile} />
    </div>
  )
}
