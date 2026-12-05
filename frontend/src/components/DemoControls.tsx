import { useState } from 'react'
import Controls from './Controls'
import { seekFrac, seekToEpisode, seekToNextSummit, useDemo } from '../demo'
import { useApp } from '../store'

export function DemoBanner() {
  const active = useDemo((s) => s.active)
  const caption = useDemo((s) => s.caption)
  const status = useApp((s) => s.status)
  if (!active || status === 'training') return null // once it is running it is just the live screen; the caption only frames the start and the end
  return (
    <div className="pointer-events-none absolute left-1/2 top-12 z-10 w-[min(560px,92vw)] -translate-x-1/2 md:top-4 md:w-[min(520px,36vw)]">
      <div className="panel px-3 py-2 text-center">
        <div className="mb-0.5 text-[10px] font-semibold uppercase tracking-widest text-amber-300">Recorded demo · no backend</div>
        <div className="text-xs leading-5 text-zinc-100/90">{caption}</div>
      </div>
    </div>
  )
}

/** The live Controls, plus a bar to jump around the recording (the one thing a recording can do that a live run cannot). */
export default function DemoControls() {
  const u = useDemo()
  const stats = useApp((s) => s.stats)
  const [dragging, setDragging] = useState<number | null>(null)
  const [epInput, setEpInput] = useState('')
  const frac = dragging ?? u.pos / Math.max(1, u.frames - 1)

  return (
    <div className="flex flex-col gap-3">
      <Controls />
      <div className="border-t border-white/10 pt-2.5 text-xs">
        <div className="mb-1 text-[11px] uppercase tracking-wider text-zinc-200/70">Recording</div>
        <input
          type="range" className="w-full" min={0} max={1} step={0.0005} value={frac}
          onChange={(e) => { const v = Number(e.target.value); setDragging(v); seekFrac(v) }}
          onPointerUp={() => setDragging(null)} onKeyUp={() => setDragging(null)}
        />
        <div className="flex justify-between text-[10px] tabular-nums text-zinc-100/55">
          <span>episode {stats?.episodes ?? 0} of {u.totalEpisodes}</span>
          <span>{Math.round(100 * frac)}%</span>
        </div>
        <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
          <button className="rounded bg-white/10 px-2 py-1 hover:bg-white/20" onClick={seekToNextSummit}>Jump to next summit</button>
          <form className="flex items-center gap-1" onSubmit={(e) => { e.preventDefault(); const n = Number(epInput); if (n >= 1) { const id = Math.min(n, u.totalEpisodes); setEpInput(String(id)); seekToEpisode(id) } }}>
            <input
              className="w-20 rounded bg-white/10 px-1.5 py-1 text-center tabular-nums outline-none focus:bg-white/15" inputMode="numeric" placeholder={`1-${u.totalEpisodes}`}
              maxLength={String(u.totalEpisodes).length} title={`Episode 1 to ${u.totalEpisodes}`}
              value={epInput}
              onChange={(e) => {
                const d = e.target.value.replace(/\D/g, '').replace(/^0+/, '')
                setEpInput(d && Number(d) > u.totalEpisodes ? String(u.totalEpisodes) : d) // cannot type past the last recorded episode
              }}
            />
            <button className="rounded bg-white/10 px-2 py-1 hover:bg-white/20" type="submit">Go to episode</button>
          </form>
        </div>
        <div className="mt-2 text-[10px] leading-4 text-zinc-100/50">
          {u.totalEpisodes} episodes in order, every control step recorded. It ends where training stopped: {u.stopReason || 'the end of the recording'}.
          Episodes tab ▶ replays any finished episode on its own.
        </div>
      </div>
    </div>
  )
}
