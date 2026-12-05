import { useEffect, useMemo, useState } from 'react'
import { live } from '../live'
import { useApp } from '../store'
import { playReplay, send, stopReplay } from '../ws'
import type { EpisodeRec } from '../types'

const REASON: Record<string, string> = {
  success: 'reached summit', stuck: 'stuck', flipped: 'flipped', flip: 'flipped', out_of_bounds: 'left track', timeout: 'time limit', time_limit: 'time limit', time: 'time limit',
}

function ReplayBar() {
  const ep = useApp((s) => s.replayEp)
  const note = useApp((s) => s.replayNote)
  const [, force] = useState(0)
  useEffect(() => {
    const id = window.setInterval(() => force((x) => x + 1), 200)
    return () => clearInterval(id)
  }, [])
  const r = live.replay
  if (!ep && !note) return null
  const total = r ? (r.frames.length - 1) * r.dt : 0
  return (
    <div className="mb-2 rounded-lg bg-sky-500/15 p-2 text-xs">
      {note && <div className="text-zinc-100/80">{note}</div>}
      {ep != null && !r && <div className="text-sky-200">Requesting replay of episode {ep} from Python…</div>}
      {ep != null && r && (
        <>
          <div className="mb-1 flex items-center gap-2">
            <span className="font-semibold text-sky-200">Replaying episode {r.ep}</span>
            <span className="text-[10px] text-zinc-100/55">recorded physics states, not re-simulated</span>
          </div>
          <div className="flex items-center gap-1.5">
            <button className="rounded bg-white/10 px-2 py-0.5 hover:bg-white/20" onClick={() => { r.playing = !r.playing; if (r.clock >= total) r.clock = 0 }}>{r.playing ? 'Pause' : 'Play'}</button>
            {[0.25, 0.5, 1, 2, 4, 8].map((sp) => (
              <button key={sp} className={`rounded px-1.5 py-0.5 ${r.speed === sp ? 'bg-sky-400 text-black' : 'bg-white/10 hover:bg-white/20'}`} onClick={() => { r.speed = sp }}>{sp}x</button>
            ))}
            <button className="ml-auto rounded bg-white/10 px-2 py-0.5 hover:bg-white/20" onClick={stopReplay}>{live.demo ? 'Back to training' : 'Back to live'}</button>
          </div>
          <input type="range" className="mt-1.5 w-full" min={0} max={Math.max(0.01, total)} step={0.01} value={r.clock}
            onChange={(e) => { r.clock = Number(e.target.value); r.playing = false }} />
        </>
      )}
    </div>
  )
}

export default function Episodes() {
  const episodes = useApp((s) => s.episodes)
  const paths = useApp((s) => s.paths)
  const showGhosts = useApp((s) => s.showGhosts)
  const setData = useApp((s) => s.setData)
  const selected = useApp((s) => s.selectedEp)
  const compareA = useApp((s) => s.compareA)
  const compareB = useApp((s) => s.compareB)
  const [sort, setSort] = useState<'recent' | 'best' | 'success'>('recent')
  const [all, setAll] = useState(false)
  const limit = all ? Infinity : 60

  const rows = useMemo(() => {
    const e = [...episodes]
    if (sort === 'recent') return e.slice(-limit).reverse()
    if (sort === 'best') return e.sort((a, b) => b.max_elev - a.max_elev || b.reward - a.reward).slice(0, limit)
    return e.filter((x) => x.success).sort((a, b) => a.time - b.time).slice(0, limit)
  }, [episodes, sort, limit])

  const ghostIds = useMemo(() => [compareA, compareB, selected].filter((x): x is number => x != null), [compareA, compareB, selected])

  useEffect(() => {
    const need = ghostIds.filter((i) => !paths[i])
    if (need.length) send({ cmd: 'get_paths', ids: need })
  }, [ghostIds, paths])

  const pick = (e: EpisodeRec) => {
    setData({ selectedEp: e.id, showGhosts: true })
  }
  const ab = (which: 'A' | 'B', id: number) => setData(which === 'A' ? { compareA: compareA === id ? null : id } : { compareB: compareB === id ? null : id })
  const A = episodes.find((e) => e.id === compareA)
  const B = episodes.find((e) => e.id === compareB)

  return (
    <div className="flex flex-col gap-2 pb-2 text-xs">
      <ReplayBar />
      <div className="flex items-center gap-1">
        {(['recent', 'best', 'success'] as const).map((s) => (
          <button key={s} onClick={() => setSort(s)} className={`rounded px-2 py-0.5 ${sort === s ? 'bg-zinc-200 text-black' : 'bg-white/10 hover:bg-white/20'}`}>
            {s === 'recent' ? 'Recent' : s === 'best' ? 'Highest climb' : 'Fastest summits'}
          </button>
        ))}
        <label className="ml-auto flex items-center gap-1 text-[11px]">
          <input type="checkbox" checked={showGhosts} onChange={(e) => setData({ showGhosts: e.target.checked })} /> ghost paths
        </label>
      </div>

      {A && B && (
        <div className="rounded-lg bg-white/5 p-2">
          <div className="mb-1 font-semibold text-zinc-200">Comparison</div>
          <table className="w-full text-[11px]">
            <thead><tr className="text-zinc-100/50"><th className="text-left"></th><th>Ep {A.id} <span className="text-cyan-300">●</span></th><th>Ep {B.id} <span className="text-fuchsia-300">●</span></th></tr></thead>
            <tbody className="tabular-nums">
              {([['Max elevation (m)', 'max_elev', 1], ['Reward', 'reward', 1], ['Time (s)', 'time', 1], ['Mean slip', 'mean_slip', 2], ['Spin fraction', 'spin_frac', 2], ['Back-slide', 'back_slide', 2], ['Mean throttle', 'mean_thr', 2]] as const).map(([lab, k, d]) => (
                <tr key={k}><td className="text-zinc-100/60">{lab}</td><td className="text-center">{(A[k] as number).toFixed(d)}</td><td className="text-center">{(B[k] as number).toFixed(d)}</td></tr>
              ))}
              <tr><td className="text-zinc-100/60">Outcome</td><td className="text-center">{REASON[A.reason] ?? A.reason}</td><td className="text-center">{REASON[B.reason] ?? B.reason}</td></tr>
            </tbody>
          </table>
        </div>
      )}

      <div className="overflow-hidden rounded-lg bg-white/5">
        <table className="w-full text-[11px] tabular-nums">
          <thead className="bg-white/5 text-zinc-100/55">
            <tr><th className="px-1.5 py-1 text-left">Ep</th><th>Max m</th><th>Reward</th><th>Time</th><th>Slip</th><th className="text-left pl-2">Outcome</th><th></th></tr>
          </thead>
          <tbody>
            {rows.map((e) => (
              <tr key={e.id} className={`border-t border-white/5 ${selected === e.id ? 'bg-white/10' : 'hover:bg-white/5'}`} onClick={() => pick(e)}>
                <td className="px-1.5 py-0.5">{e.id}{e.success && <span className="ml-1 text-emerald-300">★</span>}</td>
                <td className="text-center">{e.max_elev.toFixed(1)}</td>
                <td className="text-center">{e.reward.toFixed(0)}</td>
                <td className="text-center">{e.time.toFixed(1)}s</td>
                <td className="text-center">{e.mean_slip.toFixed(2)}</td>
                <td className="pl-2 text-zinc-100/70">{REASON[e.reason] ?? e.reason}</td>
                <td className="whitespace-nowrap pr-1 text-right">
                  <button title="Replay recorded states" className="rounded px-1 hover:bg-white/15" onClick={(ev) => { ev.stopPropagation(); playReplay(e.id) }}>▶</button>
                  <button title="Compare as A" className={`rounded px-1 ${compareA === e.id ? 'bg-cyan-400 text-black' : 'hover:bg-white/15'}`} onClick={(ev) => { ev.stopPropagation(); ab('A', e.id) }}>A</button>
                  <button title="Compare as B" className={`rounded px-1 ${compareB === e.id ? 'bg-fuchsia-400 text-black' : 'hover:bg-white/15'}`} onClick={(ev) => { ev.stopPropagation(); ab('B', e.id) }}>B</button>
                </td>
              </tr>
            ))}
            {rows.length === 0 && <tr><td colSpan={7} className="p-3 text-center text-zinc-100/45">No episodes finished yet.</td></tr>}
          </tbody>
        </table>
        {episodes.length > 60 && (
          <button className="w-full border-t border-white/5 py-1 text-[11px] text-zinc-100/70 hover:bg-white/10" onClick={() => setAll((v) => !v)}>
            {all ? 'Show fewer' : `Show all ${episodes.length} episodes`}
          </button>
        )}
      </div>
      <div className="px-1 text-[10px] leading-4 text-zinc-100/45">
        {live.demo
          ? 'Every episode of the recording keeps its full replay (recorded physics states, not re-simulated). Paths are the real trajectories; the selected episode is drawn as a ghost line on the dune.'
          : 'Only first, recent, best, successful and sampled episodes keep replay frames; others report that honestly. Paths are the real trajectories Python recorded (the selected episode is drawn as a ghost line on the dune).'}
      </div>
    </div>
  )
}
