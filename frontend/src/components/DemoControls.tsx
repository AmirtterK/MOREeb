import { useEffect, useState } from 'react'
import { live } from '../live'
import { fastestRun, jumpMilestone, seek, setPlaying, setSpeed, startTour, stopTour, useDemo, userPlayRun } from '../demo'

const Btn = ({ children, onClick, disabled, tone = 'default', active }: { children: React.ReactNode; onClick: () => void; disabled?: boolean; tone?: 'default' | 'go'; active?: boolean }) => (
  <button
    onClick={onClick}
    disabled={disabled}
    className={`rounded px-2.5 py-1 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-35 ${
      tone === 'go' ? 'bg-emerald-500 text-black hover:bg-emerald-400' : active ? 'bg-zinc-200 text-black' : 'bg-white/10 hover:bg-white/20'
    }`}
  >
    {children}
  </button>
)

const fmt = (n: number) => Math.round(n).toLocaleString()

export function DemoBanner() {
  const active = useDemo((s) => s.active)
  const caption = useDemo((s) => s.caption)
  if (!active) return null
  return (
    <div className="pointer-events-none absolute left-1/2 top-12 z-10 w-[min(560px,92vw)] -translate-x-1/2 md:top-4 md:w-[min(520px,36vw)]">
      <div className="panel px-3 py-2 text-center">
        <div className="mb-0.5 text-[10px] font-semibold uppercase tracking-widest text-amber-300">Recorded demo · no backend</div>
        <div className="text-xs leading-5 text-zinc-100/90">{caption}</div>
      </div>
    </div>
  )
}

export default function DemoControls() {
  const u = useDemo()
  const [, force] = useState(0)
  useEffect(() => {
    const id = window.setInterval(() => force((x) => x + 1), 200)
    return () => clearInterval(id)
  }, [])
  const r = live.replay
  const runTotal = r ? (r.frames.length - 1) * r.dt : 0
  const best = fastestRun()

  return (
    <div className="flex flex-col gap-3 text-xs">
      <div className="rounded-lg bg-sky-500/15 p-2 text-[11px] leading-4 text-zinc-100/85">
        A recording of one real PPO training run: {fmt(u.total)} steps, {fmt(u.totalEpisodes)} episodes, {fmt(u.totalUpdates)} updates, about {Math.round(u.trainSeconds / 60)} min of
        training. Charts and stats come from its logs, the truck replays recorded physics, and the Network tab runs the saved weights.
      </div>

      <Btn tone="go" onClick={() => (u.tour ? stopTour() : startTour())}>{u.tour ? 'Stop tour' : '▶ Guided tour (about 2 min)'}</Btn>

      <div>
        <div className="mb-1 text-[11px] uppercase tracking-wider text-zinc-200/70">Training timeline</div>
        <div className="flex flex-wrap items-center gap-1.5">
          <Btn onClick={() => setPlaying(!u.playing)}>{u.playing ? 'Pause' : u.steps >= u.total ? 'Replay' : 'Play'}</Btn>
          {[1, 2, 4, 8].map((s) => (
            <Btn key={s} active={u.speed === s} onClick={() => setSpeed(s)}>{s}x</Btn>
          ))}
        </div>
        <input type="range" className="mt-1.5 w-full" min={0} max={1} step={0.001} value={u.steps / Math.max(1, u.total)} onChange={(e) => seek(Number(e.target.value))} />
        <div className="flex justify-between text-[10px] tabular-nums text-zinc-100/55">
          <span>{fmt(u.steps)} / {fmt(u.total)} steps</span>
          <span>{Math.round((100 * u.steps) / Math.max(1, u.total))}%</span>
        </div>
        <div className="mt-1.5 flex flex-wrap gap-1">
          {u.milestones.map((m, i) => (
            <button key={m.label} onClick={() => jumpMilestone(i)} title={`${fmt(m.steps)} steps`}
              className={`rounded px-1.5 py-0.5 text-[10px] ${u.ms === i ? 'bg-zinc-200 text-black' : 'bg-white/10 hover:bg-white/20'}`}>
              {m.label === 'untrained' ? 'untrained' : m.label === 'final' ? 'final' : m.label.replace(' of training', '')}
            </button>
          ))}
        </div>
      </div>

      <div>
        <div className="mb-1 text-[11px] uppercase tracking-wider text-zinc-200/70">Watch the truck</div>
        <div className="mb-1 text-[11px] text-zinc-100/70">
          Snapshot: <span className="text-zinc-100">{u.milestones[u.ms]?.label ?? '—'}</span> (deterministic policy, no exploration noise). The truck follows the timeline: it drives the snapshot at that point.
        </div>
        <div className="flex flex-wrap gap-1.5">
          {[0, 1, 2].map((j) => (
            <Btn key={j} active={!!r && u.run === j && !!u.runInfo} onClick={() => userPlayRun(u.ms, j)}>Start x = {['0', '−8', '+8'][j]}</Btn>
          ))}
          <Btn disabled={!best} onClick={() => { if (best) userPlayRun(best[0], best[1]) }}>Fastest run</Btn>
        </div>
        {u.runInfo && <div className="mt-1.5 text-[11px] text-zinc-100/80">This run: the truck {u.runInfo}.</div>}
        {r && u.runInfo && (
          <div className="mt-1.5 rounded-lg bg-white/5 p-2">
            <div className="flex items-center gap-1.5">
              <button className="rounded bg-white/10 px-2 py-0.5 hover:bg-white/20" onClick={() => { r.playing = !r.playing; if (r.clock >= runTotal) r.clock = 0 }}>{r.playing ? 'Pause' : 'Play'}</button>
              {[0.25, 0.5, 1, 2].map((sp) => (
                <button key={sp} className={`rounded px-1.5 py-0.5 ${r.speed === sp ? 'bg-sky-400 text-black' : 'bg-white/10 hover:bg-white/20'}`} onClick={() => { r.speed = sp }}>{sp}x</button>
              ))}
            </div>
            <input type="range" className="mt-1.5 w-full" min={0} max={Math.max(0.01, runTotal)} step={0.01} value={r.clock}
              onChange={(e) => { r.clock = Number(e.target.value); r.playing = false }} />
          </div>
        )}
      </div>
      <div className="text-[10px] leading-4 text-zinc-100/50">
        Keys 1-3 switch the right tabs. In Episodes, the ▶ replays only the episodes the recording kept (the first few, every 25th, and each new fastest summit).
      </div>
    </div>
  )
}
