import { useApp } from '../store'

const f = (v: number | null | undefined, d = 1, unit = '') => (v == null || !Number.isFinite(v) ? '—' : `${v.toFixed(d)}${unit}`)

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex justify-between gap-4">
      <span className="text-zinc-100/55">{k}</span>
      <span className="tabular-nums">{v}</span>
    </div>
  )
}

const STATUS_COLOR: Record<string, string> = {
  training: 'bg-emerald-400', paused: 'bg-zinc-300', evaluating: 'bg-sky-400', stopped: 'bg-zinc-400',
  idle: 'bg-zinc-500', completed: 'bg-violet-400', error: 'bg-red-500',
}

export default function Hud() {
  const s = useApp((x) => x.stats)
  const status = useApp((x) => x.status)
  const conn = useApp((x) => x.conn)
  const evalLabel = useApp((x) => x.evalLabel)
  const total = useApp((x) => x.terrain?.hmax ?? 0)
  const pct = s ? Math.min(100, (s.total_steps / Math.max(1, s.target_steps)) * 100) : 0
  const solvedPct = s && s.success_rate != null ? Math.min(100, (s.success_rate / 0.9) * 100) : 0
  const climb = s && total ? Math.min(100, Math.max(0, (s.elev / total) * 100)) : 0

  return (
    <div className="text-xs">
      <div className="mb-2 flex items-center gap-2">
        <span className={`h-2.5 w-2.5 rounded-full ${STATUS_COLOR[status] ?? 'bg-zinc-500'}`} />
        <span className="font-semibold uppercase tracking-wide">{status}{status === 'evaluating' && evalLabel ? ` · ${evalLabel}` : ''}</span>
        <span className="ml-auto text-[10px] text-zinc-100/50">{conn === 'connected' ? 'backend connected' : conn}</span>
      </div>
      {!s ? (
        <div className="text-zinc-100/60">Waiting for the Python backend…</div>
      ) : (
        <>
          <div className="mb-2">
            <div className="mb-0.5 flex justify-between text-[10px] text-zinc-100/55">
              <span>Learning progress (success rate &rarr; 90% = solved)</span>
              <span className="tabular-nums">{s.success_rate == null ? '0' : (s.success_rate * 100).toFixed(0)}%{status === 'completed' && solvedPct >= 100 ? ' · solved' : ''}</span>
            </div>
            <div className="h-2 overflow-hidden rounded bg-white/10"><div className="h-full bg-amber-400 transition-[width] duration-500" style={{ width: `${solvedPct}%` }} /></div>
          </div>
          <div className="mb-2">
            <div className="mb-0.5 flex justify-between text-[10px] text-zinc-100/55">
              <span>Training steps</span>
              <span className="tabular-nums">{s.total_steps.toLocaleString()} / {s.target_steps.toLocaleString()}</span>
            </div>
            <div className="h-1.5 overflow-hidden rounded bg-white/10"><div className="h-full bg-emerald-400" style={{ width: `${pct}%` }} /></div>
          </div>
          <div className="mb-2">
            <div className="mb-0.5 flex justify-between text-[10px] text-zinc-100/55">
              <span>Climb (this episode)</span>
              <span className="tabular-nums">{f(s.elev)} m · {f(s.dist, 0)} m to summit</span>
            </div>
            <div className="h-1.5 overflow-hidden rounded bg-white/10"><div className="h-full bg-zinc-300" style={{ width: `${climb}%` }} /></div>
          </div>
          <div className="grid grid-cols-2 gap-x-6 gap-y-0.5">
            <Row k="Episode" v={`${s.episode}`} />
            <Row k="Ep. reward" v={f(s.ep_reward)} />
            <Row k="Speed" v={f(s.speed * 3.6, 0, ' km/h')} />
            <Row k="Wheel slip" v={f(s.slip, 2)} />
            <Row k="Episodes" v={`${s.episodes}`} />
            <Row k="PPO updates" v={`${s.updates}`} />
            <Row k="Recent reward" v={f(s.recent_reward)} />
            <Row k="Recent max elev" v={f(s.recent_max_elev, 1, ' m')} />
            <Row k="Success (30 eps)" v={s.success_rate == null ? '—' : `${(s.success_rate * 100).toFixed(0)}%`} />
            <Row k="Best elevation" v={f(s.best_elev, 1, ' m')} />
            <Row k="Env steps/s" v={f(s.env_steps_per_sec, 0)} />
            <Row k="Realtime x" v={f(s.sim_realtime, 1)} />
          </div>
        </>
      )}
    </div>
  )
}
